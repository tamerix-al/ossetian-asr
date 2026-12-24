"""Optional real decoder/SQLite integration; no model download or GPU required."""

from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace

import numpy as np
import pytest

from ossetian_asr import cv_controls as controls
from ossetian_asr.d2_decode import BEAM_OPTIONS
from ossetian_asr.oral_review import file_hash, read_csv, read_json, write_csv, write_json
from ossetian_asr.tracking import tracking_client


def test_real_kenlm_seven_evaluations_and_sqlite_tracking(tmp_path, monkeypatch):
    pytest.importorskip("kenlm")
    pytest.importorskip("pyctcdecode")
    pytest.importorskip("mlflow")
    results = tmp_path / "results"
    archive = tmp_path / "data/1789491007526-cv-corpus-27.0-2026-09-11-os.tar.gz"
    archive.parent.mkdir()
    archive.write_bytes(b"fixture archive")
    arpa = "\\data\\\nngram 1=3\nngram 2=2\n\n\\1-grams:\n-0.3\t<s>\t-0.1\n-0.3\ta\t-0.1\n-0.3\t</s>\n\n\\2-grams:\n-0.3\t<s> a\n-0.3\ta </s>\n\n\\end\\\n"
    models = {}
    for folder, name, text in (("d3_clean", "d3_clean_5", "d3_clean"), ("d2_lm", "cv_3", "cv")):
        directory = results / folder
        directory.mkdir(parents=True)
        model = directory / f"{name}.binary"
        model.write_text(arpa, encoding="utf-8")  # KenLM detects ARPA by content.
        corpus = directory / f"{text}.txt"
        corpus.write_text("a\n", encoding="utf-8")
        models[folder] = {name: {"sha256": file_hash(model), "text": text}}
        write_json(directory / "models.json", {"models": models[folder]})
        write_json(directory / "texts.json", {"archive_sha256": file_hash(archive),
                                               "texts": {text: {"sha256": file_hash(corpus)}}})
    fixed = {"lm": "cv_3", "width": 25, "alpha": .3, "beta": 1.}
    write_json(results / "e2_d2/selection.json", {"d2": fixed, "lm_models": models["d2_lm"], "beam_options": BEAM_OPTIONS})
    raw = [{"path": f"{i}.mp3", "sentence": "a", "client_id": f"speaker-{i}"} for i in range(2)]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(
        encoder={"blank": 0, "|": 1, "<unk>": 2, "a": 3}, word_delimiter_token="|", unk_token_id=2, unk_token="<unk>"),
        decode=lambda ids: "a")
    frames = np.array([[-10, -10, -10, 10], [10, -10, -10, -10]], dtype=np.float32)
    cache_path = tmp_path / "cache.npz"
    cache_path.write_bytes(b"fixture cache")
    identity = {"tokens": ["blank", "|", "<unk>", "a"], "blank_id": 0,
                "archive_sha256": file_hash(archive), "revision": "fixture", "checkpoint_sha256": "fixture"}
    cache = (raw, [frames, frames], [1., 1.], processor, cache_path, identity)
    monkeypatch.setattr(controls, "prepare", lambda *a, **k: {"e0": cache, "e3.3": cache})
    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return "unused-in-fixture"
    monkeypatch.setattr(controls, "version", installed)
    historical = [dict(clip_id=r["path"], reference="a", prediction="a") for r in raw]
    write_csv(results / "d3_clean/test/d3_clean_5/test_predictions.csv", historical, list(historical[0]))
    output = results / "cv_controls/integration"
    controls.evaluate(tmp_path, output, repeats=20)
    assert len(read_csv(output / "summary.csv")) == 7
    assert len(read_json(output / "bootstrap.json")["comparisons"]) == 42
    rid = controls.log_results(tmp_path, output)
    assert controls.log_results(tmp_path, output) == rid
    with tracking_client(results / "mlflow/tracking.db") as client:
        run = client.get_run(rid)
        assert run.info.status == "FINISHED"
        assert run.data.metrics["test.e0_greedy.wer"] == 0
        assert len(client.list_artifacts(rid, "test")) == 7
