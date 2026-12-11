import csv
import json
import os
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from subprocess import run

import numpy as np
import pytest
import soundfile

from ossetian_asr import evaluate


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "release" / "os"
    (root / "clips").mkdir(parents=True)
    header = "client_id\tpath\tsentence\n"
    (root / "dev.tsv").write_text(
        header + "one\tb.mp3\tÆз\none\ta.mp3\tдæ бон\n", encoding="utf-8"
    )
    (root / "train.tsv").write_text(header + "two\ta.mp3\tдæ бон\n", encoding="utf-8")
    (root / "test.tsv").write_text("deliberately unusable", encoding="utf-8")
    for name in ("a.mp3", "b.mp3"):
        soundfile.write(root / "clips" / name, np.zeros(16000), 16000, format="MP3")
    (root / "clips" / "broken.mp3").write_bytes(b"not audio")
    path = tmp_path / "corpus.tar.gz"
    with tarfile.open(path, "w:gz") as stream:
        stream.add(root.parent, arcname="release")
    return path, root


def test_audio_resampling_and_downmix():
    pytest.importorskip("scipy.signal")
    audio = BytesIO()
    stereo = np.tile([0.75, -0.75], (8000, 1))
    soundfile.write(audio, stereo, 8000, format="WAV")
    waveform, duration = evaluate.decode_audio(audio.getvalue())
    assert waveform.shape == (16000,)
    assert waveform.dtype == np.float32
    assert not waveform.any()
    assert duration == 1


def test_audio_uses_actual_frames_instead_of_mp3_metadata(monkeypatch):
    class Decoder:
        samplerate = 16000
        frames = 168432

        def __enter__(self):
            self.remaining = 168192
            return self

        def __exit__(self, *exc):
            pass

        def read(self, frames, **kwargs):
            size = min(frames, self.remaining)
            self.remaining -= size
            return np.zeros((size, 1), dtype=np.float32)

    monkeypatch.setattr(evaluate.soundfile, "SoundFile", lambda _: Decoder())
    waveform, duration = evaluate.decode_audio(b"synthetic MP3")
    assert waveform.shape == (168192,)
    assert duration == 168192 / 16000


@pytest.mark.parametrize("samples", [[], [np.nan], [np.inf]], ids=["empty", "nan", "inf"])
def test_audio_rejects_empty_or_nonfinite_samples(samples):
    audio = BytesIO()
    soundfile.write(audio, samples, 16000, format="WAV", subtype="FLOAT")
    with pytest.raises(ValueError, match="Empty decoded audio|Non-finite decoded audio"):
        evaluate.decode_audio(audio.getvalue())


def test_check_audio_reports_real_decode_without_model(archive, capsys, monkeypatch):
    def unexpected_model_load(*args):
        pytest.fail("Audio preflight must not load MMS")

    monkeypatch.setattr(evaluate, "MMSRecognizer", unexpected_model_load)
    evaluate.main(["--archive", str(archive[0]), "--check-audio"])
    info = json.loads(capsys.readouterr().out)
    assert info["clip_id"] == "b.mp3"
    assert info["mp3_bytes"] > 0
    assert info["samples"] == info["sample_rate"] == 16000
    assert info["has_nan"] is info["has_inf"] is False
    assert info["dtype"] == "float32"


def test_module_cli_checks_archive_from_another_directory(archive, tmp_path, monkeypatch):
    source = Path(evaluate.__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(source), prepend=os.pathsep)
    result = run(
        [sys.executable, "-m", "ossetian_asr.evaluate", "--archive", str(archive[0]),
         "--check-audio", "--device", "unused"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout)
    assert info["clip_id"] == "b.mp3"
    assert info["channels"] == 1
    assert info["samples"] == 16000
    assert info["duration_seconds"] == 1
    assert not (tmp_path / "results").exists()


def test_cli_both_writes_corpus_metrics_and_predictions(archive, tmp_path, monkeypatch):
    class FakeRecognizer:
        def __init__(self, device, revision):
            self.device = device
            self.revision = "resolved-sha"

        def transcribe(self, waveform):
            assert waveform.shape == (16000,)
            return "дӕ бон"

    monkeypatch.setattr(evaluate, "MMSRecognizer", FakeRecognizer)
    monkeypatch.setattr(evaluate, "version", lambda name: "test-version")
    output = tmp_path / "results"
    evaluate.main([
        "--archive", str(archive[0]), "--split", "both", "--device", "cpu",
        "--output-dir", str(output),
    ])
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train"]["wer"] == 0
    assert metrics["dev"]["records"] == 2
    assert metrics["dev"]["word_errors"] == 2
    assert metrics["dev"]["wer"] == 2 / 3
    assert metrics["dev"]["cer"] == metrics["dev"]["character_errors"] / 8
    with (output / "dev_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["clip_id"] for row in rows] == ["b.mp3", "a.mp3"]
    assert rows[0]["reference"] == "Æз"
    assert rows[0]["normalized_reference"] == "ӕз"
    assert rows[0]["duration_seconds"] == "1.0"
    assert (output / "train_predictions.csv").is_file()
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    assert config["adapter"] == "oss"
    assert config["revision"] == "resolved-sha"


def test_limit_selects_first_metadata_row(archive):
    results = evaluate.evaluate_splits(archive[0], ("dev",), 1, lambda _: "")
    assert [row["clip_id"] for row in results["dev"]] == ["b.mp3"]


@pytest.mark.parametrize(("filename", "error"), [
    ("broken.mp3", RuntimeError),
    ("missing.mp3", ValueError),
])
def test_audio_failure_identifies_clip(archive, filename, error):
    root = archive[1]
    (root / "dev.tsv").write_text(
        f"client_id\tpath\tsentence\none\t{filename}\tÆз\n", encoding="utf-8"
    )
    with pytest.raises(error, match=rf"dev row 1, clip '{filename}'"):
        evaluate.evaluate_splits(root, ("dev",), None, lambda _: "")


def test_test_split_rejected_before_loading_model():
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--archive", "unused.tar.gz", "--split", "test"])
    assert error.value.code == 2
