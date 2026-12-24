from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from ossetian_asr import cv_controls as controls
from ossetian_asr.d2_decode import beam_rows


def rows(predictions):
    return [dict(clip_id=str(i), client_id=speaker, reference=reference, prediction=prediction,
                 duration_seconds=1.)
            for i, (speaker, reference, prediction) in enumerate(zip(
                ["a", "a", "b"], ["a b c", "d", "e f"], predictions, strict=True))]


def test_paired_bootstrap_cluster_weighting_and_direction():
    good = rows(["a b c", "d", "e f"])
    bad = rows(["a b", "", "e"])
    report = controls.paired_bootstrap({"good": good, "bad": bad}, 1000, 7)
    assert report == controls.paired_bootstrap({"good": good, "bad": bad}, 1000, 7)
    wer = report["comparisons"][0]
    assert wer["delta"] == pytest.approx(3 / 6)
    # Speaker a: 2/4, speaker b: 1/2, every cluster resample has WER=.5.
    assert wer["ci_low"] == pytest.approx(.5)
    assert wer["ci_high"] == pytest.approx(.5)
    same = controls.paired_bootstrap({"a": good, "b": good}, 30)
    assert all(c["ci_low"] == c["ci_high"] == c["delta"] == 0 for c in same["comparisons"])


def test_pairing_rejects_mismatched_reference_or_order():
    original = rows(["a b c", "d", "e f"])
    changed = deepcopy(original)
    changed[0]["reference"] = "other"
    with pytest.raises(ValueError, match="Paired"):
        controls.paired_bootstrap({"a": original, "b": changed})
    with pytest.raises(ValueError, match="Paired"):
        controls.paired_bootstrap({"a": original, "b": original[::-1]})


def test_beam_only_passes_no_lm_or_scoring(monkeypatch):
    import sys

    captured = {}
    class Decoder:
        _alphabet = SimpleNamespace(is_bpe=False, labels=["", " ", "⁇", "a"])
        def decode_beams(self, frames, **kwargs):
            captured.update(kwargs)
            return [("a",)]
        def cleanup(self):
            pass
    def build(labels, **kwargs):
        assert kwargs == {}  # No LM, alpha, beta or unigram scoring passed.
        return Decoder()
    monkeypatch.setitem(sys.modules, "pyctcdecode", SimpleNamespace(build_ctcdecoder=build))
    tokenizer = SimpleNamespace(encoder={"|": 1}, word_delimiter_token="|", unk_token_id=2, unk_token="<unk>")
    cache = ([{"path": "a", "sentence": "a", "client_id": "s"}], [np.zeros((2, 4))], [1.],
             SimpleNamespace(tokenizer=tokenizer), None, {"tokens": ["blank", "|", "<unk>", "a"], "blank_id": 0})
    assert beam_rows(cache, controls.BEAM, None)[0]["prediction"] == "a"
    assert captured["beam_width"] == 50


def test_evaluate_refuses_existing_directory_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(controls, "prepare", lambda *a, **k: pytest.fail("must not load models"))
    with pytest.raises(FileExistsError):
        controls.evaluate(tmp_path, tmp_path)


def test_prepare_never_generates_e33_logits(tmp_path, monkeypatch):
    def saved_only(root, split, **kwargs):
        assert kwargs["generate"] is False
        assert kwargs["device"] == "cpu"
        raise FileNotFoundError("missing E3.3 cache")
    monkeypatch.setattr(controls, "e33_logits", saved_only)
    with pytest.raises(FileNotFoundError, match="E3.3"):
        controls.prepare(tmp_path, generate=True)


@pytest.mark.parametrize("baseline", [False, True])
def test_cache_hit_and_identity_tampering(tmp_path, monkeypatch, baseline):
    import hashlib
    import json
    import sys
    from contextlib import contextmanager
    from ossetian_asr import ctc_cache
    from ossetian_asr.oral_review import file_hash, write_json

    run = tmp_path / "run"
    adapter = run / "best_checkpoint/adapter.oss.safetensors"
    adapter.parent.mkdir(parents=True)
    adapter.write_bytes(b"published adapter" if baseline else b"trained adapter")
    revision = "a" * 40
    write_json(run / "run_config.json", {"revision": revision})
    archive = tmp_path / "cv.tar"
    archive.write_bytes(b"archive")
    tokenizer = SimpleNamespace(encoder={"blank": 0, "a": 1}, pad_token_id=0)
    processor = SimpleNamespace(tokenizer=tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: processor)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda *a, **k: str(adapter)))
    @contextmanager
    def corpus(*args):
        yield {"test": [{"path": "x", "sentence": "a", "client_id": "s"}]}, {}, None
    monkeypatch.setattr(ctc_cache, "open_common_voice", corpus)
    identity = {"format": 1, "model": "facebook/mms-1b-all", "revision": revision, "adapter": "oss",
                "checkpoint_sha256": file_hash(adapter), "archive_sha256": file_hash(archive),
                "clip_ids": ["x"], "tokens": ["blank", "a"], "blank_id": 0,
                "sample_rate": 16000, "dtype": "float32"}
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True)
    cache = tmp_path / (hashlib.sha256(encoded.encode()).hexdigest() + ".npz")
    def save(identity_string):
        np.savez(cache, identity=identity_string, durations=[1.], clip_000=np.zeros((2, 2), dtype=np.float32))
    save(encoded)
    # A cache hit must not construct MMSRecognizer or import its GPU dependencies.
    result = ctc_cache.read_logits(tmp_path, archive, run, "test", cache_only=True, baseline=baseline)
    assert result[-1] == identity
    save(encoded + " ")
    with pytest.raises(ValueError, match="identity"):
        ctc_cache.read_logits(tmp_path, archive, run, "test", cache_only=True, baseline=baseline)
    cache.unlink()
    with pytest.raises(FileNotFoundError, match="logits"):
        ctc_cache.read_logits(tmp_path, archive, run, "test", cache_only=True, baseline=baseline)


def test_seven_variant_pipeline_and_verified_mlflow_import(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from ossetian_asr.oral_review import file_hash, read_json, write_csv, write_json

    results = tmp_path / "results"
    archive = tmp_path / "data/1789491007526-cv-corpus-27.0-2026-09-11-os.tar.gz"
    archive.parent.mkdir()
    archive.write_bytes(b"cv")
    cache_path = tmp_path / "cache.npz"
    cache_path.write_bytes(b"validated cache")
    prediction = rows(["a b c", "d", "e f"])
    clean = results / "d3_clean"
    write_json(clean / "texts.json", {"archive_sha256": file_hash(archive)})
    selection = results / "e2_d2/selection.json"
    write_json(selection, {"dev": "frozen"})
    historical = clean / "test/d3_clean_5/test_predictions.csv"
    write_csv(historical, prediction, list(prediction[0]))
    identity = {"archive_sha256": file_hash(archive), "checkpoint_sha256": "adapter", "revision": "rev"}
    cache = (None, None, None, None, cache_path, identity)
    monkeypatch.setattr(controls, "prepare", lambda *a, **k: {"e0": cache, "e3.3": cache})
    monkeypatch.setattr(controls, "fixed_d2", lambda *a: {"lm": "cv_3", "width": 25, "alpha": .3, "beta": 1.})
    monkeypatch.setattr(controls, "lm_inputs", lambda *a: {})
    monkeypatch.setattr(controls, "lm_metadata", lambda *a: {})
    monkeypatch.setattr(controls, "version", lambda *a: "fixture")
    monkeypatch.setattr(controls, "greedy_rows", lambda *a: deepcopy(prediction))
    monkeypatch.setattr(controls, "beam_rows", lambda *a, **k: deepcopy(prediction))
    output = results / "cv_controls/test"
    controls.evaluate(tmp_path, output, repeats=10)
    assert len(list((output / "test").glob("*/metrics.json"))) == 7
    assert len(read_json(output / "bootstrap.json")["comparisons"]) == 42
    assert file_hash(historical) == file_hash(output / "test/e3.3_d3_clean/test_predictions.csv")
    imported, metrics = [], []
    class Client:
        def get_experiment_by_name(self, name):
            return SimpleNamespace(experiment_id="exp")
        def search_runs(self, *args):
            return [SimpleNamespace(info=SimpleNamespace(run_id="run"))] if imported else []
        def create_run(self, *args, **kwargs):
            return SimpleNamespace(info=SimpleNamespace(run_id="run"))
        def log_param(self, *args):
            pass
        def log_metric(self, *args):
            metrics.append(args)
        def log_artifacts(self, *args):
            imported.append(args)
        def set_terminated(self, *args, **kwargs):
            pass
    @contextmanager
    def tracking(*args):
        yield Client()
    monkeypatch.setattr(controls, "tracking_client", tracking)
    assert controls.log_results(tmp_path, output) == "run"
    assert controls.log_results(tmp_path, output) == "run"
    assert len(imported) == 1
    assert any("ci_low" in item[1] for item in metrics)
    (output / "summary.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        controls.log_results(tmp_path, output)


def test_missing_baseline_cache_is_generated_once_then_reused(tmp_path, monkeypatch):
    import sys
    from contextlib import contextmanager, nullcontext
    from io import BytesIO
    from ossetian_asr import ctc_cache, mms
    from ossetian_asr.oral_review import file_hash, write_json

    run = tmp_path / "e0"
    revision = "a" * 40
    write_json(run / "run_config.json", {"revision": revision})
    checkpoint = tmp_path / "adapter.oss.safetensors"
    checkpoint.write_bytes(b"published oss")
    archive = tmp_path / "cv.tar"
    archive.write_bytes(b"cv")
    created, inferred = [], []
    tokenizer = SimpleNamespace(encoder={"blank": 0, "a": 1}, pad_token_id=0)
    class Inputs(dict):
        def to(self, device):
            assert device == "cuda"
            return self
    class Processor:
        def __init__(self):
            self.tokenizer = tokenizer
        def __call__(self, waveform, **kwargs):
            return Inputs()
    processor = Processor()
    weight = SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: np.array([1.])))
    class Model:
        def _get_adapters(self):
            return {"weight": weight}
        def eval(self):
            pass
        def __call__(self, **kwargs):
            inferred.append(True)
            value = np.array([[0., 1.], [1., 0.]], dtype=np.float32)
            return SimpleNamespace(logits=[SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: value))])
    def recognizer(device, commit):
        created.append((device, commit))
        return SimpleNamespace(model=Model(), processor=processor, device=device)
    monkeypatch.setattr(mms, "MMSRecognizer", recognizer)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext, equal=np.array_equal))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=lambda _: {"weight": np.array([1.])}))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda *a, **k: str(checkpoint)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: processor)))
    @contextmanager
    def corpus(*args):
        yield {"test": [{"path": "x", "sentence": "a", "client_id": "s"}]}, {"x": "x"}, lambda _: BytesIO(b"audio")
    monkeypatch.setattr(ctc_cache, "open_common_voice", corpus)
    monkeypatch.setattr(ctc_cache, "clip_path", lambda x: x)
    monkeypatch.setattr(ctc_cache, "decode_audio", lambda _: (np.zeros(16000, dtype=np.float32), 1.))
    first = ctc_cache.read_logits(tmp_path / "cache", archive, run, "test", baseline=True, device="cuda")
    digest, modified = file_hash(first[-2]), first[-2].stat().st_mtime_ns
    second = ctc_cache.read_logits(tmp_path / "cache", archive, run, "test", baseline=True, device="cuda")
    assert created == [("cuda", revision)] and len(inferred) == 1
    assert first[-1] == second[-1]
    np.testing.assert_array_equal(first[1][0], second[1][0])
    assert file_hash(second[-2]) == digest and second[-2].stat().st_mtime_ns == modified


def test_automatic_cli_runs_all_stages(tmp_path, monkeypatch):
    import sys
    called = []
    monkeypatch.setattr(controls, "evaluate", lambda *a, **k: called.append(k))
    monkeypatch.setattr(controls, "log_results", lambda *a: called.append("mlflow"))
    monkeypatch.setattr(sys, "argv", ["controls", "run", "--root", str(tmp_path),
                                     "--output", str(tmp_path / "new")])
    controls.main()
    assert called == [{"generate": True, "device": "cuda"}, "mlflow"]


def test_subprocess_failure_preserves_both_streams(capsys):
    import subprocess
    import sys
    from ossetian_asr.colab_controls import stream_command
    with pytest.raises(subprocess.CalledProcessError) as error:
        stream_command([sys.executable, "-u", "-c",
                        "import sys; print('original stdout'); print('original stderr', file=sys.stderr); sys.exit(7)"])
    assert error.value.returncode == 7
    assert "original stdout" in error.value.output and "original stderr" in error.value.output
    output = capsys.readouterr().out
    assert "original stdout" in output and "original stderr" in output


def test_notebook_run_all_order_without_optional_cells(tmp_path, monkeypatch):
    import json
    import sys
    import venv
    import runpy
    import shutil
    from pathlib import Path
    from ossetian_asr import colab_controls
    from ossetian_asr.oral_review import write_json

    root = tmp_path / "drive"
    project = root / "project/src/ossetian_asr"
    shutil.copytree(Path("src/ossetian_asr"), project)
    write_json(root / "results/e3.3/run_config.json", {"versions": {"python": "3.13"}})
    calls = []
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(
        drive=SimpleNamespace(mount=lambda path: calls.append("mount"))))
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(display=lambda *a: None, Markdown=str))
    def create(path, **kwargs):
        assert kwargs == {"with_pip": False, "system_site_packages": False}
        calls.append("venv")
    monkeypatch.setattr(venv, "create", create)
    def install(*args, **kwargs):
        calls.append("install-and-smoke")
    def stream(command, **kwargs):
        if "--python" in command:
            calls.append("bootstrap-pip")
            return ""
        calls.append("run")
        assert command[command.index("ossetian_asr.cv_controls") + 1] == "run"
        output = Path(command[command.index("--output") + 1])
        output.mkdir(parents=True)
        (output / "summary.csv").write_text("variant,wer\ne0_greedy,0\n")
        write_json(output / "complete.json", {})
    monkeypatch.setattr(colab_controls, "install_environment", install)
    monkeypatch.setattr(colab_controls, "stream_command", stream)
    original_run_path = runpy.run_path
    def load_bootstrap(path):
        # Actually execute the copied helper, independently of the already
        # imported package in sys.modules, then mock only external operations.
        loaded = original_run_path(path)
        assert loaded["stream_command"].__code__.co_filename == str(path)
        loaded.update(stream_command=stream, install_environment=install)
        return loaded
    monkeypatch.setattr(runpy, "run_path", load_bootstrap)
    notebook = json.loads(Path("notebooks/cv_test_controls.ipynb").read_text(encoding="utf-8"))
    namespace = {}
    original_path = sys.path.copy()
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            source = source.replace("Path('/content/drive/MyDrive/ossetian_asr')", f"Path({str(root)!r})")
            source = source.replace("dir='/content'", f"dir={str(tmp_path)!r}")
            exec(compile(source, "notebook-cell", "exec"), namespace)
    finally:
        sys.path[:] = original_path
    assert calls == ["mount", "venv", "bootstrap-pip", "install-and-smoke", "run"]


def test_notebook_rejects_missing_or_stale_drive_sources(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    root = tmp_path / "drive"
    project = root / "project/src/ossetian_asr"
    project.mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=SimpleNamespace(mount=lambda *a: None)))
    notebook = json.loads(Path("notebooks/cv_test_controls.ipynb").read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][1]["source"])
    source = source.replace("Path('/content/drive/MyDrive/ossetian_asr')", f"Path({str(root)!r})")
    for contents in (None, "# outdated helper"):
        if contents:
            (project / "colab_controls.py").write_text(contents)
        with pytest.raises(RuntimeError, match="Drive source snapshot.*colab_controls.py"):
            exec(compile(source, "notebook-cell", "exec"), {})
