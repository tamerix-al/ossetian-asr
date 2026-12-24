import csv

import pytest

from ossetian_asr.new_audio_eval import read_manifest


def test_new_audio_manifest_relative_paths_and_manual_references(tmp_path):
    (tmp_path / "sample.wav").write_bytes(b"fixture")
    path = tmp_path / "manifest.csv"
    path.write_text("clip_id,speaker_id,audio_path,reference\na,speaker-1,sample.wav,manually checked text\n")
    rows = read_manifest(path)
    assert rows[0]["resolved_audio"] == tmp_path / "sample.wav"
    assert rows[0]["reference"] == "manually checked text"


@pytest.mark.parametrize("contents", [
    "clip_id,speaker_id,audio_path,reference\n",
    "clip_id,speaker_id,audio_path,reference\na,,x.wav,text\n",
    "clip_id,speaker_id,audio_path,reference\na,s,x.wav,\n",
    "clip_id,speaker_id,audio_path,reference\na,s,x.wav,text\na,s,x.wav,text\n",
])
def test_new_audio_manifest_rejects_empty_or_ambiguous_evaluation(tmp_path, contents):
    path = tmp_path / "manifest.csv"
    path.write_text(contents)
    with pytest.raises(ValueError):
        read_manifest(path)


def test_prompt_diagnostics_preserve_groups_and_do_not_claim_manual_holdout(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from ossetian_asr import new_audio_eval as evaluation
    model = tmp_path / "model"
    model.mkdir()
    (model / "release.json").write_text("{}")
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"fixture")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("clip_id,speaker_id,audio_path,reference,group,cohort,reference_status\n"
                        "a,s1,sample.wav,one word,me,seen_text,prompt_unverified\n"
                        "b,s2,sample.wav,one word,common_voice,unseen_text,prompt_unverified\n")
    calls = []
    class Recognizer:
        def transcribe_file(self, path, **kwargs):
            assert kwargs["chunk_seconds"] == 20
            return "one word"
    def load(*args, **kwargs):
        calls.append(kwargs["baseline"])
        return Recognizer()
    monkeypatch.setattr(evaluation, "release_folder", lambda *a: model)
    monkeypatch.setattr(evaluation, "load_model", load)
    import soundfile
    monkeypatch.setattr(soundfile, "info", lambda p: SimpleNamespace(duration=1.))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    output = tmp_path / "output"
    evaluation.run("public/model", manifest, output)
    config = json.loads((output / "config.json").read_text())
    assert "diagnostic prompt-based" in config["scope"]
    assert config["reference_statuses"] == {"prompt_unverified": 2}
    assert calls == [True, False]
    with (output / "by_group.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8  # two models x (two groups + two cohorts)
    assert (output / "complete.json").is_file()
