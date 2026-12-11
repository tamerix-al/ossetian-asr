"""Prepare, align and audit the three-recording oral corpus pilot."""

import argparse
import csv
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from math import gcd, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .mms import MMSRecognizer, SAMPLE_RATE
from .normalization import normalize_text

REVISION = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
PILOT = ("rec_c64f67d80ad5671fcc53", "rec_c51504493ec09111e376", "rec_31ef140c7e878af858f4")
LOG = logging.getLogger(__name__)
FIELDS = (
    "segment_id path sentence original_text client_id speaker_label recording_id document_id unit_ids "
    "start end duration ctc_score speech_ratio max_pause rms_dbfs clipping_ratio dc_offset "
    "quality_flags review_status language training_eligible"
).split()
LANGUAGES = ("Ossetian", "Mixed", "Russian")


def review_language(edit):
    language = edit.get("language", "Ossetian")
    if language not in LANGUAGES:
        raise ValueError(f"Unknown review language: {language}")
    return language


@dataclass(frozen=True)
class Thresholds:
    min_seconds: float = 3
    max_seconds: float = 20
    max_join_gap: float = 0.65
    max_pause: float = 1.2
    min_ctc_score: float = -3.0
    min_speech_ratio: float = 0.60
    min_rms_dbfs: float = -43
    max_clipping_ratio: float = 0.01
    max_dc_offset: float = 0.05

    def __post_init__(self):
        if (not all(isfinite(v) for v in asdict(self).values())
                or not 0 < self.min_seconds <= self.max_seconds
                or min(self.max_join_gap, self.max_pause, self.max_dc_offset) < 0
                or not 0 <= self.min_speech_ratio <= 1 or not 0 <= self.max_clipping_ratio <= 1):
            raise ValueError("Invalid quality thresholds")


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    write_atomic(path, lambda temp: temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def write_csv(path, rows):
    def save(temp):
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    write_atomic(path, save)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def source_path(root, relative):
    path = (root / relative).resolve()
    if not relative or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Invalid source path: {relative}")
    return path


def load_training_segments(output):
    """Yield the (metadata, waveform, duration) records used by MMS training."""
    from .evaluate import decode_audio

    for row in load_csv(output / "train.csv"):
        yield row, *decode_audio(source_path(output, row["path"]).read_bytes())


def pilot_sources(root):
    metadata = {row["recording_id"]: row for row in load_csv(root / "metadata.csv")}
    links = load_csv(root / "recording_documents.csv")
    units = load_csv(root / "transcript_units.csv")
    for recording_id in PILOT:
        row = metadata[recording_id]
        location = row["location"].strip().casefold()
        linked = [link["document_id"] for link in links if link["recording_id"] == recording_id]
        if (row["dialect"] != "iron" or location not in {"даргавс", "алагир", "гизель"}
                or row["correspondence"] != "document_to_recording" or len(linked) != 1
                or sum(link["document_id"] == linked[0] for link in links) != 1):
            raise ValueError(f"Unsafe or ambiguous source: {recording_id}")
        source_path(root, row["audio_path"])
        source_path(root, row["transcript_path"])
        phrases = sorted((unit for unit in units if unit["document_id"] == linked[0]),
                         key=lambda unit: int(unit["position"]))
        if (not phrases or any(unit["recording_id"] != recording_id for unit in phrases)
                or len({unit["position"] for unit in phrases}) != len(phrases)):
            raise ValueError(f"Invalid transcript units: {recording_id}")
        yield row, linked[0], phrases


def read_mono(source):
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {source}")
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    return audio


def prepare_audio(source, destination):
    audio = read_mono(source)
    # Float WAV preserves peaks for clipping checks before PCM16 segment export.
    write_atomic(destination, lambda temp: sf.write(
        temp, audio, SAMPLE_RATE, format="WAV", subtype="FLOAT"
    ))


def audio_key(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_speech(audio, vad):
    import torch
    from silero_vad import get_speech_timestamps

    return get_speech_timestamps(
        torch.from_numpy(audio), vad, sampling_rate=SAMPLE_RATE, threshold=0.5,
        min_speech_duration_ms=120, min_silence_duration_ms=200, speech_pad_ms=0,
    )


def emissions(audio, recognizer):
    import torch

    stride = recognizer.model.config.inputs_to_logits_ratio
    if SAMPLE_RATE % stride:
        raise ValueError(f"Unsupported MMS frame stride: {stride}")
    core, context = 20 * SAMPLE_RATE, 2 * SAMPLE_RATE
    parts = []
    for offset in range(0, len(audio), core):
        left = max(0, offset - context)
        right = min(len(audio), offset + core + context)
        data = recognizer.processor(audio[left:right], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {name: tensor.to(recognizer.device) for name, tensor in data.items()}
        with torch.inference_mode():
            logits = recognizer.model(**inputs).logits[0].log_softmax(dim=-1).cpu().numpy()
        first = (offset - left) // stride
        parts.append(logits[first:first + core // stride])
    return np.concatenate(parts), stride


def align_units(units, probabilities, stride, tokenizer):
    from ctc_segmentation import (
        CtcSegmentationParameters, ctc_segmentation, determine_utterance_segments, prepare_token_list,
    )
    from .finetune import prepare_labels

    aligned, tokens, indexes = [], [], []
    for unit in units:
        row = {**unit, "start": None, "end": None, "score": None}
        flags = set(filter(None, unit["flags"].split("|")))
        try:
            labels, coverage = prepare_labels(tokenizer, [(
                {"sentence": unit["text"], "path": unit["unit_id"]}, None, None
            )])
        except ValueError as error:
            if not str(error).startswith("Unusable CTC transcript"):
                raise
            flags.add("unusable_ctc_text")
        else:
            ids = labels[0]
            if coverage["unknown_characters"]:
                flags.add("unsupported_characters")
            tokens.append(np.array([i for i in ids if i != tokenizer.unk_token_id], dtype=np.int64))
            indexes.append(len(aligned))
        row["flags"] = sorted(flags)
        aligned.append(row)
    if not tokens:
        return aligned
    config = CtcSegmentationParameters()
    config.blank = tokenizer.pad_token_id
    config.char_list = [token for token, _ in sorted(tokenizer.encoder.items(), key=lambda item: item[1])]
    config.index_duration = stride / SAMPLE_RATE
    config.blank_transition_cost_zero = True
    targets, boundaries = prepare_token_list(config, tokens)
    if len(targets) >= len(probabilities):
        for row in aligned:
            row["flags"].append("insufficient_ctc_frames")
        return aligned
    try:
        timings, scores, _ = ctc_segmentation(config, probabilities, targets)
        spans = determine_utterance_segments(config, boundaries, scores, timings, tokens)
    except (ValueError, AssertionError, IndexError) as error:
        LOG.warning("CTC backtracking failed: %s", error)
        for row in aligned:
            row["flags"].append("ctc_backtracking_failed")
        return aligned
    previous_end = 0
    step = config.index_duration
    for i, (row_index, (_, _, score)) in enumerate(zip(indexes, spans, strict=True)):
        row = aligned[row_index]
        first, last = boundaries[i] + 1, boundaries[i + 1] - 1
        start = max(0.0, float(timings[first]))
        end = min(len(probabilities) * step, float(timings[last]) + step)
        if not (isfinite(score) and previous_end <= start < end):
            row["flags"].append("invalid_or_overlapping_ctc_boundaries")
            continue
        row.update(start=start, end=end, score=float(score))
        previous_end = end
    return aligned


def supported_characters(tokenizer):
    aliases = {}
    for token, index in tokenizer.encoder.items():
        if len(token) == 1 and len(normalized := normalize_text(token)) == 1:
            aliases.setdefault(normalized, set()).add(index)
    return sorted({" "} | {char for char in aliases
                           if char in tokenizer.encoder or len(aliases[char]) == 1})


def groups(units, config):
    current = []
    for unit in units:
        if unit["start"] is None:
            if current:
                yield current
            current = []
            yield [unit]
            continue
        if current:
            last = current[-1]
            speaker = unit["client_id"] or unit["speaker_label"]
            same = speaker and speaker == (last["client_id"] or last["speaker_label"])
            same = same and not (set(unit["flags"] + last["flags"]) & {"possible_speaker_label"})
            if (not same or unit["start"] - last["end"] > config.max_join_gap
                    or unit["end"] - current[0]["start"] > config.max_seconds
                    or current[-1]["end"] - current[0]["start"] >= config.min_seconds):
                yield current
                current = []
        current.append(unit)
    if current:
        yield current


def quality(audio, start, end, speech):
    chunk = audio[start:end]
    covered, largest, cursor = 0, 0, start
    for interval in speech:
        left, right = max(start, interval["start"]), min(end, interval["end"])
        if left < right:
            largest = max(largest, left - cursor)
            covered += right - max(cursor, left)
            cursor = max(cursor, right)
    return dict(
        speech_ratio=covered / len(chunk), max_pause=max(largest, end - cursor) / SAMPLE_RATE,
        rms_dbfs=20 * np.log10(max(float(np.sqrt(np.mean(chunk ** 2))), 1e-8)),
        clipping_ratio=float(np.mean(np.abs(chunk) >= 0.999)),
        dc_offset=abs(float(np.mean(chunk))),
    )


def untranscribed_speech(record, doc, units, audio, speech, output, edits):
    aligned_intervals = [
        (round(unit["start"] * SAMPLE_RATE), round(unit["end"] * SAMPLE_RATE))
        for unit in units if unit["start"] is not None
    ]
    margin = SAMPLE_RATE // 10
    for interval in speech:
        start, end = interval["start"], interval["end"]
        if end - start < SAMPLE_RATE or any(
            left < end + margin and right > start - margin for left, right in aligned_intervals
        ):
            continue
        sid = "seg_" + fingerprint([record["recording_id"], "vad_only", start, end])[:20]
        path = f"segments/{sid}.wav"
        destination = output / path
        if not destination.is_file():
            write_atomic(destination, lambda temp: sf.write(
                temp, audio[start:end], SAMPLE_RATE, format="WAV", subtype="PCM_16"
            ))
        edit = edits.get(sid, {})
        yield dict(
            segment_id=sid, path=path, sentence=normalize_text(edit.get("text", "")),
            original_text="", client_id="", recording_id=record["recording_id"], document_id=doc,
            start=start / SAMPLE_RATE, end=end / SAMPLE_RATE, duration=(end - start) / SAMPLE_RATE,
            quality_flags="untranscribed_vad_speech|speaker_id_unknown",
            review_status=edit.get("status", "needs_review"), language=review_language(edit),
            training_eligible=0,
            **quality(audio, start, end, speech),
        )


def segment_rows(record, doc, units, audio, speech, output, config, edits, alphabet=None):
    for group in groups(units, config):
        unit_ids = [unit["unit_id"] for unit in group]
        original = " ".join(unit["text"] for unit in group)
        start, end = group[0]["start"], group[-1]["end"]
        sid = "seg_" + fingerprint([record["recording_id"], unit_ids, start, end, original])[:20]
        clients = {unit["client_id"] for unit in group}
        labels = {unit["speaker_label"] for unit in group}
        row = dict(segment_id=sid, recording_id=record["recording_id"], document_id=doc,
                   unit_ids="|".join(unit_ids), original_text=original, sentence=normalize_text(original),
                   start=start, end=end, client_id=next(iter(clients)) if len(clients) == 1 else "",
                   speaker_label=next(iter(labels)) if len(labels) == 1 else "", path="")
        flags = {flag for unit in group for flag in unit["flags"]}
        if start is None:
            flags.add("unaligned")
        else:
            first, last = round(start * SAMPLE_RATE), min(len(audio), round(end * SAMPLE_RATE))
            if first >= last:
                flags.add("unaligned")
            else:
                duration = (last - first) / SAMPLE_RATE
                metrics = quality(audio, first, last, speech)
                score = min(unit["score"] for unit in group)
                row.update(metrics, start=first / SAMPLE_RATE, end=last / SAMPLE_RATE,
                           duration=duration, ctc_score=score)
                checks = {
                    "duration_outside_target": not config.min_seconds <= duration <= config.max_seconds,
                    "low_ctc_score": score < config.min_ctc_score,
                    "low_speech_ratio": metrics["speech_ratio"] < config.min_speech_ratio,
                    "long_pause": metrics["max_pause"] > config.max_pause,
                    "quiet_signal": metrics["rms_dbfs"] < config.min_rms_dbfs,
                    "clipped_signal": metrics["clipping_ratio"] > config.max_clipping_ratio,
                    "dc_offset": metrics["dc_offset"] > config.max_dc_offset,
                }
                flags.update(name for name, failed in checks.items() if failed)
                row["path"] = f"segments/{sid}.wav"
                dest = output / row["path"]
                if not dest.is_file():
                    write_atomic(dest, lambda temp: sf.write(
                        temp, audio[first:last], SAMPLE_RATE, format="WAV", subtype="PCM_16"
                    ))
        if not row["client_id"]:
            flags.add("speaker_id_unknown")
        edit = edits.get(sid, {})
        language = review_language(edit)
        sentence = normalize_text(edit.get("text", original))
        status = edit.get("status", "needs_review" if flags else "auto_ok")
        supported = alphabet is None or set(sentence).issubset(alphabet)
        if not supported:
            flags.add("unsupported_training_text")
        if not row["path"] or not sentence:
            status = "rejected" if status == "rejected" else "needs_review"
        row.update(sentence=sentence, review_status=status, language=language, quality_flags="|".join(sorted(flags)),
                   training_eligible=int(
                       status == "accepted" and language == "Ossetian" and supported
                       and bool(row["path"] and row["client_id"])
                   ))
        yield row


def run(root, output, stage, device, config, vocab_path=None):
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a separate output directory to preserve the corpus")
    recognizer, vad = None, None
    prepared, rows, summaries = [], [], {}
    edits_file = output / "review_edits.json"
    edits = json.loads(edits_file.read_text(encoding="utf-8")) if edits_file.is_file() else {}
    for record, doc, units in pilot_sources(root):
        source = source_path(root, record["audio_path"])
        key = audio_key(source)
        cache = output / "cache" / record["recording_id"] / key
        waveform = cache / "mono16k.wav"
        if not waveform.is_file() and stage != "export":
            prepare_audio(source, waveform)
        prepared.append(dict(recording_id=record["recording_id"], document_id=doc,
                             source_audio=record["audio_path"], source_sha256=key, units=len(units),
                             duration=float(record["duration"]), waveform=waveform.relative_to(output).as_posix()))
        if stage == "prepare":
            continue
        audio, rate = sf.read(waveform, dtype="float32")
        if rate != SAMPLE_RATE or audio.ndim != 1:
            raise ValueError(f"Unexpected cached waveform format: {waveform}")
        vad_path = cache / "silero-6.2.0.json"
        emissions_path = cache / f"mms-{REVISION}.npz"
        alignment_path = cache / f"alignment-v2-{fingerprint([REVISION, units])[:32]}.json"
        legacy_alignment = cache / f"alignment-v2-{REVISION}-{fingerprint(units)}.json"
        if not alignment_path.is_file() and legacy_alignment.is_file():
            alignment_path = legacy_alignment
        if stage == "realign-cached" and not alignment_path.is_file():
            from types import SimpleNamespace

            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["oss"]
            tokenizer = SimpleNamespace(encoder=vocab, pad_token_id=vocab["<pad>"],
                                        unk_token_id=vocab["<unk>"], word_delimiter_token="|")
            with np.load(emissions_path, allow_pickle=False) as data:
                if data["probabilities"].shape[1] != len(vocab):
                    raise ValueError(f"Unexpected MMS vocabulary size for {emissions_path}")
                alignment = align_units(units, data["probabilities"], int(data["stride"]), tokenizer)
            write_json(alignment_path, dict(units=alignment, alphabet=supported_characters(tokenizer)))
        if stage == "align":
            if not vad_path.is_file():
                if vad is None:
                    from silero_vad import load_silero_vad

                    vad = load_silero_vad()
                write_json(vad_path, detect_speech(audio, vad))
            if not alignment_path.is_file():
                if recognizer is None:
                    recognizer = MMSRecognizer(device=device, revision=REVISION)
                if not emissions_path.is_file():
                    probabilities, stride = emissions(audio, recognizer)
                    def save_emissions(temp):
                        with temp.open("wb") as handle:
                            np.savez_compressed(handle, probabilities=probabilities, stride=stride)
                    write_atomic(emissions_path, save_emissions)
                tokenizer = recognizer.processor.tokenizer
                with np.load(emissions_path) as data:
                    alignment = align_units(
                        units, data["probabilities"], int(data["stride"]), tokenizer
                    )
                write_json(alignment_path, dict(units=alignment, alphabet=supported_characters(tokenizer)))
        if not (vad_path.is_file() and alignment_path.is_file()):
            raise ValueError(f"Missing VAD/alignment cache for {record['recording_id']}. Run align first.")
        speech = json.loads(vad_path.read_text(encoding="utf-8"))
        aligned = json.loads(alignment_path.read_text(encoding="utf-8"))
        alignment = aligned["units"]
        segments = list(segment_rows(record, doc, alignment, audio, speech, output, config, edits,
                                     alphabet=set(aligned["alphabet"])))
        rows.extend(segments)
        unmatched = list(untranscribed_speech(record, doc, alignment, audio, speech, output, edits))
        rows.extend(unmatched)
        aligned_count = sum(unit["start"] is not None for unit in alignment)
        summaries[record["recording_id"]] = dict(
            units=len(units), aligned_units=aligned_count,
            segments_with_audio=sum(bool(row["path"]) for row in segments),
            untranscribed_vad_spans=len(unmatched),
            vad_speech_seconds=sum(span["end"] - span["start"] for span in speech) / SAMPLE_RATE,
        )
        LOG.info("%s: aligned %s/%s units", record["recording_id"],
                 aligned_count, len(units))
    write_json(output / "pilot_sources.json", prepared)
    if stage != "prepare":
        from collections import Counter

        target = [row for row in rows if row.get("unit_ids")
                  and config.min_seconds <= row.get("duration", 0) <= config.max_seconds]
        write_csv(output / "segments.csv", rows)
        write_csv(output / "train.csv", [row for row in rows if row["training_eligible"]])
        for language in ("Mixed", "Russian"):
            write_csv(output / f"{language.lower()}.csv",
                      [row for row in rows if row["language"] == language])
        language_stats = {}
        for language in LANGUAGES:
            selected = [row for row in rows if row["language"] == language]
            accepted = [row for row in selected if row["review_status"] == "accepted"]
            language_stats[language] = {
                "segments": len(selected),
                "duration_seconds": round(sum(row.get("duration", 0) for row in selected), 6),
                "accepted_segments": len(accepted),
                "accepted_duration_seconds": round(sum(row.get("duration", 0) for row in accepted), 6),
            }
        write_json(output / "stats.json", dict(
            languages=language_stats,
            recordings=summaries,
            statuses=Counter(row["review_status"] for row in rows),
            flags=Counter(flag for row in rows for flag in filter(None, row["quality_flags"].split("|"))),
            audio_seconds=sum(row.get("duration", 0) for row in rows if row.get("unit_ids")),
            segments_in_target_duration=len(target),
            audio_seconds_in_target_duration=sum(row["duration"] for row in target),
            train_segments=sum(row["training_eligible"] for row in rows),
            model_revision=REVISION, thresholds=asdict(config),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/oral_corpus"))
    parser.add_argument("--output", type=Path, default=Path("data/oral_asr_pilot"))
    parser.add_argument("--stage", choices=("prepare", "align", "export", "realign-cached"), default="align")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--vocab", type=Path, help="Local MMS vocab.json for realign-cached")
    args = parser.parse_args()
    if args.stage == "realign-cached" and args.vocab is None:
        parser.error("--stage realign-cached requires --vocab")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    values = json.loads(args.thresholds.read_text(encoding="utf-8")) if args.thresholds else {}
    run(args.corpus, args.output, args.stage, args.device, Thresholds(**values), args.vocab)


if __name__ == "__main__":
    main()
