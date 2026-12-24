import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from ossetian_asr import final_audio_lm as evaluation
from ossetian_asr.evaluate import write_results
from ossetian_asr.hub_inference import sha256
from ossetian_asr.oral_review import read_csv, read_json, write_json


def identity():
    return {"tokens": ["", "word", " "], "chunks": [{"record": 0}, {"record": 1}],
            "revision": "a" * 40, "checkpoint_sha256": "b" * 64}


def test_missing_cache_is_generated_once_and_reused_without_inference(tmp_path):
    calls = []
    def produce():
        calls.append(True)
        return [np.ones((2, 3), dtype=np.float32), np.zeros((3, 3), dtype=np.float32)]
    first, path = evaluation.cached_frames(tmp_path, identity(), produce)
    second, same_path = evaluation.cached_frames(tmp_path, identity(), produce)
    assert calls == [True]
    assert path == same_path
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    changed = deepcopy(identity())
    changed["revision"] = "c" * 40
    _, new_path = evaluation.cached_frames(tmp_path, changed, produce)
    assert new_path != path and len(calls) == 2
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        evaluation.cached_frames(tmp_path, identity(), produce)


@pytest.mark.parametrize("frames", [[np.ones((1, 3), dtype=np.float32)],
    [np.ones((1, 4), dtype=np.float32)] * 2,
    [np.full((1, 3), np.nan, dtype=np.float32)] * 2,
    [np.ones((1, 3), dtype=np.float64)] * 2])
def test_bad_cache_output_not_saved(tmp_path, frames):
    with pytest.raises(ValueError, match="Invalid CTC"):
        evaluation.cached_frames(tmp_path, identity(), lambda: frames)
    assert not list(tmp_path.glob("*.npz"))


def test_followup_replays_greedy_and_saves_four_variants(tmp_path, monkeypatch):
    previous = tmp_path / "prior/evaluation"
    prepared = previous.parent / "prepared"
    prepared.mkdir(parents=True)
    audio = prepared / "sample.wav"
    audio.write_bytes(b"fixture")
    manifest = prepared / "manifest.csv"
    manifest.write_text("clip_id,speaker_id,audio_path,reference,group,cohort,reference_status\n"
                        "a,s1,sample.wav,word word,me,seen_text,prompt_unverified\n"
                        "b,s2,sample.wav,word,common_voice,unseen_text,prompt_unverified\n")
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "release.json").write_text("{}")
    config = {"decoder": "greedy", "chunk_seconds": 20, "scope": "diagnostic prompt-based",
              "reference_manifest_sha256": sha256(manifest), "release_manifest_sha256": sha256(folder / "release.json"),
              "audio_sha256": {"a": sha256(audio), "b": sha256(audio)}}
    rows = evaluation.read_manifest(manifest)
    processor = SimpleNamespace(decode=lambda ids: "word")
    chunk_map = [{"record": 0, "start": 0, "samples": 320000},
                 {"record": 0, "start": 320000, "samples": 16000},
                 {"record": 1, "start": 0, "samples": 16000}]
    cache_file = tmp_path / "cache.npz"
    cache_file.write_bytes(b"fixture")
    cache = ([{"path": str(i), "client_id": "s1" if i < 2 else "s2", "sentence": "word"}
              for i in range(3)], [np.ones((2, 3), dtype=np.float32)] * 3,
             [20., 1., 1.], processor, cache_file, {"chunks": chunk_map})
    greedy = evaluation.join_chunks(cache, evaluation.greedy_rows(cache), rows)
    assert greedy[0]["prediction"] == "word word" and greedy[0]["duration_seconds"] == 21.
    for acoustic in ("e0", "e3.3"):
        write_results(previous / acoustic, {"new_test": greedy}, config)
    write_json(previous / "config.json", config)
    write_json(previous / "complete.json", {str(p.relative_to(previous)): sha256(p)
               for p in previous.rglob("*") if p.is_file()})
    lm_dir = tmp_path / "lm"
    write_json(lm_dir / "test/d3_clean_5/run_config.json", {
        "setting": evaluation.D3, "beam_options": evaluation.BEAM_OPTIONS,
        "kenlm_sha256": "lm", "lm_text_sha256": "text"})
    monkeypatch.setattr(evaluation, "release_folder", lambda *a: folder)
    monkeypatch.setattr(evaluation, "validate_release", lambda *a: {})
    monkeypatch.setattr(evaluation, "lm_inputs", lambda *a: {})
    monkeypatch.setattr(evaluation, "lm_metadata", lambda *a: {"kenlm_sha256": "lm", "lm_text_sha256": "text"})
    monkeypatch.setattr(evaluation, "version", lambda *a: "fixture")
    monkeypatch.setattr(evaluation, "acoustic_cache", lambda *a: cache)
    calls = []
    def beam(c, setting, directory, **kwargs):
        calls.append(setting.copy())
        return evaluation.greedy_rows(c)
    monkeypatch.setattr(evaluation, "beam_rows", beam)
    output = tmp_path / "out"
    evaluation.run("model", "revision", previous, output, tmp_path / "caches", lm_dir)
    assert calls == [evaluation.D3, evaluation.D3]
    summary = read_csv(output / "summary.csv")
    assert len(summary) == 4 and all(float(r["wer"]) == 0 for r in summary)
    assert len(read_csv(output / "by_group.csv")) == 16
    assert len(read_json(output / "bootstrap.json")["comparisons"]) == 12
    evaluation.verify_complete(output)
    # Changed replay must fail before publishing a completion marker.
    original_greedy = evaluation.greedy_rows
    monkeypatch.setattr(evaluation, "greedy_rows", lambda c: [{**r, "prediction": "changed"} for r in original_greedy(c)])
    with pytest.raises(ValueError, match="Greedy replay differs"):
        evaluation.run("model", "revision", previous, tmp_path / "failed", tmp_path / "caches", lm_dir)
    assert not (tmp_path / "failed/complete.json").exists()
