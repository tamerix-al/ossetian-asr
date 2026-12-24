import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from ossetian_asr import final_takeouts as preparation


def test_reversible_reference_encoding_and_loss_detection():
    original = "test\t" + "\u041c\u04d5\u0433\u0443\u044b\u0440\u044b" + "\tos"
    broken = original.encode("utf-8").decode("cp1251")
    restored, count, invalid = preparation.metadata_text(broken)
    assert restored == original and count == 1 and not invalid
    correct, count, invalid = preparation.metadata_text(original)
    assert correct == original and count == 0


def test_dedup_join_and_historical_audio_exclusion(tmp_path, monkeypatch):
    root = tmp_path / "root"
    me, cv = root / "data/final test me", root / "data/final test common voice"
    me.mkdir(parents=True)
    cv.mkdir(parents=True)
    first, second, missing = "a" * 64, "b" * 64, "c" * 64
    (me / "metadata.txt").write_text("original_sentence_id\tsentence\tlocale\n" + first + "\tprovided prompt\tos\n")
    for path, entries in ((me / "takeout_1_pt_0.zip", [(first, b"1")]),
                          (me / "takeout_2_pt_0.zip", [(first, b"1")]),
                          (cv / "takeout_3_pt_0.zip", [(second, b"2"), (missing, b"3")])):
        with ZipFile(path, "w") as z:
            for name, data in entries:
                z.writestr("clips/" + name + ".mp3", data)
    monkeypatch.setattr(preparation, "decode_audio", lambda data: (np.array([int(data)],dtype=np.float32),1.))
    monkeypatch.setattr(preparation.soundfile, "write", lambda path,*a,**k: Path(path).write_bytes(b"fixture"))
    monkeypatch.setattr(preparation, "history", lambda root: (
        {second: "historical prompt"}, {"provided prompt": {"train"}}, {},
        {preparation.pcm_hash(np.array([2.],dtype=np.float32)): {"test"}}))
    output = preparation.prepare(root, tmp_path / "output")
    audit = json.loads((output / "preparation.json").read_text())
    assert audit["raw_recordings"] == 4
    assert audit["scorable_unique_recordings"] == 2
    assert audit["novel_audio_recordings"] == 1
    assert len(audit["duplicates"]) == len(audit["excluded"]) == 1
    from ossetian_asr.new_audio_eval import read_manifest
    novel = read_manifest(output / "manifest.csv")
    assert len(novel) == 1 and novel[0]["reference_status"] == "prompt_unverified"
    assert novel[0]["historical_text_overlap"] == "train"
    all_rows = read_manifest(output / "manifest_all_diagnostic.csv")
    assert all_rows[1]["historical_audio_overlap"] == "test"
    assert all_rows[1]["reference_source"] == "historical_cv_sentence_id"


def test_takeout_rejects_archive_path_traversal(tmp_path, monkeypatch):
    root = tmp_path / "root"
    me, cv = root / "data/final test me", root / "data/final test common voice"
    me.mkdir(parents=True)
    cv.mkdir(parents=True)
    with ZipFile(me / "takeout_1.zip", "w") as z:
        z.writestr("../" + "a" * 64 + ".mp3", b"fixture")
    with pytest.raises(ValueError, match="Unsafe"):
        preparation.prepare(root, tmp_path / "output", skip_history=True)
