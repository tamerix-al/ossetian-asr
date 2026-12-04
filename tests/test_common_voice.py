import json
import os
import sys
import tarfile
from pathlib import Path, PurePosixPath
from subprocess import run

import pytest
import soundfile

from ossetian_asr.audit import audit_corpus
from ossetian_asr.common_voice import load_common_voice


@pytest.fixture
def corpus(tmp_path):
    source = tmp_path / "unpacked"
    root = source / "release" / "os"
    (root / "clips" / "nested").mkdir(parents=True)
    with soundfile.SoundFile(
        root / "clips" / "nested" / "a.mp3",
        mode="w",
        samplerate=16000,
        channels=1,
        format="MP3",
    ) as audio:
        audio.buffer_write(b"\0" * 32000, dtype="int16")
    (root / "clips" / "b.mp3").write_bytes(b"invalid audio")
    header = "client_id\tpath\tsentence\tlocale\n"
    repeated = "one\tnested/a.mp3\tÆз\tos\n"
    splits = {
        "train": repeated * 2 + "two\tmissing.mp3\t  \tos\n",
        "dev": repeated + "\t../a.mp3\t!\tos\n",
        "test": "three\tb.mp3\tБон\tos\n",
    }
    for split, rows in splits.items():
        (root / f"{split}.tsv").write_text(header + rows, encoding="utf-8-sig")
    archive_path = tmp_path / "corpus.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(root.parent, arcname="./release")
    return archive_path, source


def test_load_nested_archive_and_directory(corpus):
    archive, directory = corpus
    metadata, clips = load_common_voice(archive)
    assert (metadata, clips) == load_common_voice(directory)
    assert clips == {PurePosixPath("nested/a.mp3"), PurePosixPath("b.mp3")}
    assert [len(metadata[split]) for split in ("train", "dev", "test")] == [3, 2, 1]
    assert metadata["train"][0]["sentence"] == "Æз"


def test_audit(corpus):
    report = audit_corpus(corpus[0])
    train = report["splits"]["train"]
    assert train["rows"] == 3
    assert train["expected_rows"] == 414
    assert train["matches_expected_rows"] is False
    assert train["unique_speakers"] == 2
    assert train["missing_audio_rows"] == [3]
    assert train["empty_transcription_rows"] == [3]
    assert train["duplicate_rows"] == 1
    assert train["duplicate_audio_paths"] == {"nested/a.mp3": 2}
    assert report["splits"]["dev"]["invalid_path_rows"] == [2]
    assert report["splits"]["dev"]["missing_client_id_rows"] == [2]
    assert report["splits"]["dev"]["empty_transcription_rows"] == [2]
    assert report["unique_speakers"] == 3
    assert report["speaker_overlaps"] == {"train_dev": 1, "train_test": 0, "dev_test": 0}
    assert report["audio_path_overlaps"]["train_dev"] == ["nested/a.mp3"]


def test_audio_durations_and_speaker_distribution(corpus):
    archive, directory = corpus
    report = audit_corpus(archive)
    assert report == audit_corpus(directory)
    train, dev, test = (report["splits"][name] for name in ("train", "dev", "test"))
    assert train["recordings_by_client_id"] == {"one": 2, "two": 1}
    assert dev["recordings_by_client_id"] == {"one": 1}
    assert test["recordings_by_client_id"] == {"three": 1}
    assert train["audio_duration_minutes"] == pytest.approx(2 / 60)
    assert dev["audio_duration_minutes"] == pytest.approx(1 / 60)
    assert train["decoded_audio_rows"] == 2
    assert train["audio_decode_error_rows"] == []
    assert test["missing_audio_rows"] == []
    assert test["audio_decode_error_rows"] == [1]
    assert test["decoded_audio_rows"] == 0
    assert test["audio_duration_minutes"] == 0


def test_cli_writes_report_for_local_archive(corpus, tmp_path, monkeypatch):
    monkeypatch.setenv(
        "PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"), prepend=os.pathsep
    )
    result = run(
        [sys.executable, "-m", "ossetian_asr.audit", "--archive", str(corpus[0])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "train: 3/414 rows" in result.stdout
    assert "Speaker overlaps: train_dev=1" in result.stdout
    report = tmp_path / "results/e0/data_audit.json"
    assert json.loads(report.read_text(encoding="utf-8")) == audit_corpus(corpus[0])
