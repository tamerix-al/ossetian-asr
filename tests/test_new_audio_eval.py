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
