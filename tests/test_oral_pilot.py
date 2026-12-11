
import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("scipy.signal")

from ossetian_asr.normalization import normalize_text
from ossetian_asr import oral_pilot
from ossetian_asr.oral_pilot import Thresholds, groups, prepare_audio, quality, segment_rows


def unit(i, start, end, speaker="person", flags=()):
    return dict(unit_id=f"u{i}", text="Мæ мæ!", start=start, end=end,
                client_id=speaker, speaker_label=speaker, score=-0.5, flags=list(flags))


def test_conversion(tmp_path):
    source, output = tmp_path / "source.wav", tmp_path / "mono.wav"
    sf.write(source, np.full((8000, 2), 0.2), 8000)
    original = source.read_bytes()
    prepare_audio(source, output)
    data, rate = sf.read(output)
    assert rate == 16000
    assert data.shape == (16000,)
    assert data[8000] == pytest.approx(0.2, abs=1e-4)
    assert source.read_bytes() == original


def test_groups_respect_speakers_pauses_and_unaligned_units():
    units = [unit(1, 0, 1.7), unit(2, 1.8, 3.4), unit(3, 3.5, 4.5, "other"),
             unit(4, 6, 8, "other"), unit(5, None, None), unit(6, 8.1, 9.5, "other")]
    assert [[u["unit_id"] for u in g] for g in groups(units, Thresholds())] == [
        ["u1", "u2"], ["u3"], ["u4"], ["u5"], ["u6"],
    ]


@pytest.mark.parametrize(
    "dialect,location,link_type",
    [("digor", "Даргавс", "document_to_recording"),
     ("iron", "Цхинвал", "document_to_recording"),
     ("iron", "Даргавс", "review")],
)
def test_pilot_rejects_excluded_or_ambiguous_source(tmp_path, monkeypatch, dialect, location, link_type):
    row = dict(recording_id="rec", dialect=dialect, location=location, correspondence=link_type)
    tables = {"metadata.csv": [row], "recording_documents.csv": [
        dict(recording_id="rec", document_id="doc")
    ], "transcript_units.csv": []}
    monkeypatch.setattr(oral_pilot, "PILOT", ("rec",))
    monkeypatch.setattr(oral_pilot, "load_csv", lambda path: tables[path.name])
    with pytest.raises(ValueError, match="Unsafe or ambiguous"):
        list(oral_pilot.pilot_sources(tmp_path))


def test_quality_and_review_export(tmp_path):
    audio = np.full(160000, 0.1, dtype="float32")
    speech = [dict(start=0, end=16000), dict(start=48000, end=64000)]
    metrics = quality(audio, 0, 64000, speech)
    assert metrics["speech_ratio"] == 0.5
    assert metrics["max_pause"] == 2

    units = [unit(1, 0, 4), unit(2, None, None)]
    recording = {"recording_id": "record"}
    rows = list(segment_rows(recording, "doc", units, audio, speech, tmp_path, Thresholds(), {}))
    first, second = rows
    assert first["sentence"] == normalize_text(first["original_text"])
    assert first["review_status"] == "needs_review"
    assert "long_pause" in first["quality_flags"]
    assert sf.info(tmp_path / first["path"]).subtype == "PCM_16"
    assert second["review_status"] == "needs_review" and not second["path"]
    edits = {first["segment_id"]: {"status": "accepted", "text": "Æмæ!"}}
    updated = list(segment_rows(recording, "doc", units, audio, speech, tmp_path, Thresholds(), edits))
    assert updated[0]["sentence"] == normalize_text("Æмæ!")
    assert updated[0]["original_text"] == "Мæ мæ!"
    assert updated[0]["training_eligible"] == 1
    oral_pilot.write_csv(tmp_path / "train.csv", [updated[0]])
    (metadata, waveform, duration), = oral_pilot.load_training_segments(tmp_path)
    assert metadata["sentence"] == updated[0]["sentence"]
    assert waveform.shape == (64000,)
    assert duration == pytest.approx(4.0)


def test_vad_only_spans_are_exported_for_review(tmp_path):
    speech = [dict(start=0, end=16000), dict(start=48000, end=64000)]
    audio = np.zeros(64000, dtype=np.float32)
    row, = oral_pilot.untranscribed_speech(
        {"recording_id": "rec"}, "doc", [unit(1, 0, 1)], audio, speech, tmp_path, {}
    )
    assert row["start"] == 3 and row["end"] == 4
    assert row["review_status"] == "needs_review" and not row["sentence"]
    assert row["training_eligible"] == 0
    assert (tmp_path / row["path"]).is_file()


@pytest.mark.parametrize("language, eligible", [("Ossetian", 1), ("Mixed", 0), ("Russian", 0)])
def test_training_requires_accepted_ossetian(tmp_path, language, eligible):
    audio = np.zeros(16000, dtype=np.float32)
    recording = {"recording_id": "rec"}
    units = [unit(1, 0, 1)]
    speech = [dict(start=0, end=16000)]
    first, = segment_rows(recording, "doc", units, audio, speech, tmp_path, Thresholds(), {})
    edits = {first["segment_id"]: {"status": "accepted", "text": "Мæ!", "language": language}}
    row, = segment_rows(recording, "doc", units, audio, speech, tmp_path, Thresholds(), edits)
    assert row["language"] == language
    assert row["training_eligible"] == eligible


def test_ready_ctc_implementation():
    pytest.importorskip("ctc_segmentation")
    from ossetian_asr.oral_pilot import align_units

    class Tokenizer:
        encoder = {"<pad>": 0, "<unk>": 1, "|": 2, "а": 3, "б": 4}
        unk_token_id = 1
        pad_token_id = 0
        word_delimiter_token = "|"

    inputs = [dict(unit(1, None, None), text="аба", flags=""),
              dict(unit(2, None, None), text="баб", flags="")]
    probabilities = np.full((180, 5), -12.0, dtype=np.float32)
    probabilities[:, 0] = 0
    for frame, token in [(30, 3), (40, 4), (50, 3), (90, 4), (100, 3), (110, 4)]:
        probabilities[frame, :] = -12
        probabilities[frame, token] = 0
    first, second = align_units(inputs, probabilities, 320, Tokenizer())
    assert first["start"] == pytest.approx(0.6, abs=0.04)
    assert second["end"] == pytest.approx(2.22, abs=0.04)
    assert first["end"] <= second["start"]
