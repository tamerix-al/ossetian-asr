"""Recover independently anchored passages from deferred oral recordings."""

import argparse
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .normalization import normalize_text
from .oral_full import SEGMENT_FIELDS
from .oral_pair_audit import ngrams
from .oral_pilot import REVISION, SAMPLE_RATE, Thresholds, align_units, read_mono, segment_rows
from .oral_review import (
    assign_groups, file_hash, fingerprint, load_release, merge_reviews, read_csv, read_json,
    unique_segments, write_csv, write_json,
)

ANCHOR = 10
BLOCKING = {
    "unaligned", "duration_outside_target", "low_ctc_score", "low_speech_ratio", "long_pause",
    "quiet_signal", "clipped_signal", "dc_offset", "unsupported_characters",
    "unsupported_training_text", "possible_russian", "possible_speaker_label", "uncertain_source_text",
}


def compact(text):
    return normalize_text(text).replace(" ", "").replace("æ", "ӕ")


def timed_text(frames, vocab):
    chars, times = [], []
    for token, occurrences in groupby(enumerate(frames.argmax(axis=1)), key=lambda entry: entry[1]):
        index, _ = next(occurrences)
        symbol = vocab[token]
        if len(symbol) == 1 and symbol != "|":
            label = compact(symbol)
            chars.extend(label)
            times.extend([index] * len(label))
        elif symbol == "<unk>":
            chars.append("#")
            times.append(index)
    return "".join(chars), times


def anchored_units(units, frames, stride, tokenizer, observed, times, threshold):
    step = stride / SAMPLE_RATE
    locations = defaultdict(list)
    for index in range(len(observed) - ANCHOR + 1):
        locations[observed[index:index + ANCHOR]].append(index)
    for unit in units:
        phrase = compact(unit["text"])
        if set(unit["flags"].split("|")) & BLOCKING:
            continue
        matches = []
        for offset in range(len(phrase) - ANCHOR + 1):
            hits = locations.get(phrase[offset:offset + ANCHOR], [])
            if len(hits) == 1:
                matches.append((offset, hits[0]))
        if len(matches) < 2:
            continue
        first, last = matches[0], matches[-1]
        # Require separate evidence near both ends and the same acoustic order.
        if (last[0] - first[0] < 4 or first[0] > 4 or len(phrase) - ANCHOR - last[0] > 4
                or any(right[1] <= left[1] for left, right in zip(matches, matches[1:]))):
            continue
        begin, end = times[first[1]], times[last[1] + ANCHOR - 1]
        if (end - begin) * step > threshold.max_seconds:
            continue
        margin = round(0.9 / step)
        offset = max(0, begin - margin)
        window = frames[offset:min(len(frames), end + margin + 1)]
        row = align_units([unit], window, stride, tokenizer)[0]
        if row["start"] is None or row["score"] < threshold.min_ctc_score:
            continue
        row["start"] += offset * step
        row["end"] += offset * step
        if row["start"] <= begin * step + 0.06 and row["end"] >= end * step - 0.06:
            yield row


def choose_disjoint(candidates):
    ordered = sorted(candidates, key=lambda row: (row["start"], row["end"], row["unit_id"]))
    accepted = []
    cluster = []
    end = -1
    for row in ordered:
        if row["start"] >= end and cluster:
            if len({compact(item["text"]) for item in cluster}) == 1:
                accepted.append(max(cluster, key=lambda item: item["score"]))
            cluster = []
        cluster.append(row)
        end = max(end, row["end"])
    if cluster and len({compact(item["text"]) for item in cluster}) == 1:
        accepted.append(max(cluster, key=lambda item: item["score"]))
    return accepted


def recover(corpus, base, revision, output, vocab, returned=None, replacement=None, infer_missing=False):
    release, original, _, pilot = load_release(base, revision)
    threshold = Thresholds()
    alphabet = read_json(release / "alphabet.json")
    tokenizer = SimpleNamespace(encoder=vocab, pad_token_id=vocab["<pad>"],
                                unk_token_id=vocab["<unk>"], word_delimiter_token="|")
    symbols = {index: token for token, index in vocab.items()}
    records = {r["recording_id"]: r for r in read_csv(corpus / "metadata.csv")}
    units = defaultdict(list)
    for unit in read_csv(corpus / "transcript_units.csv"):
        units[unit["document_id"]].append(unit)
    references = {key: ngrams(" ".join(row["text"] for row in value)) for key, value in units.items()}
    recovered, report = [], []
    audio_hashes = {row["audio_sha256"] for row in original.values() if row["audio_sha256"]}
    for problem in read_csv(release / "problem_recordings.csv"):
        rid, digest = problem["recording_id"], problem["source_sha256"]
        record = records[rid]
        info = {"recording_id": rid, "original_reason": problem["reason"], "raw_seconds": float(problem["seconds"]),
                "status": "deferred", "segments": 0, "seconds": 0}
        try:
            source = corpus / record["audio_path"] if record["audio_path"] else replacement
            if not source or not source.is_file():
                info["reason"] = "missing_source_audio"
                continue
            if not digest:
                digest = file_hash(source)
            cache = base / "cache" / rid / digest
            emission_name = f"mms-{REVISION}.npz"
            if not (cache / emission_name).is_file():
                cache = output / "cache" / rid / digest
            speech_path = cache / "silero-6.2.0.json"
            if infer_missing and not ((cache / emission_name).is_file() and speech_path.is_file()):
                from .oral_full import Corpus
                from .oral_pilot import detect_speech
                from silero_vad import load_silero_vad
                waveform = read_mono(source)
                if not (cache / emission_name).is_file():
                    engine = Corpus(corpus, output, base, vocab, "cuda", threshold)
                    engine.load_emissions(cache / emission_name, waveform)
                if not speech_path.is_file():
                    write_json(speech_path, detect_speech(waveform, load_silero_vad()))
            if not (cache / emission_name).is_file():
                info["reason"] = "missing_cached_emissions"
                continue
            with np.load(cache / emission_name, allow_pickle=False) as data:
                frames, stride = data["probabilities"], int(data["stride"])
            if frames.ndim != 2 or frames.shape[1] != len(vocab) or stride != 320 or not np.isfinite(frames).all():
                raise ValueError("Invalid cached MMS emissions")
            speech = read_json(speech_path)
            observed, times = timed_text(frames, symbols)
            grams = ngrams(observed)
            ranking = sorted(((len(grams & grams_ref), doc) for doc, grams_ref in references.items()), reverse=True)
            info["ranking"] = [{"document_id": doc, "matches": hits} for hits, doc in ranking[:5]]
            linked = set(filter(None, problem["catalogue_documents"].split("|")))
            documents = linked | {doc for hits, doc in ranking[:3] if hits >= 20}
            candidates = []
            for doc in sorted(documents):
                for unit in anchored_units(units[doc], frames, stride, tokenizer, observed, times, threshold):
                    if unit["recording_id"] != rid:
                        unit = {**unit, "client_id": "", "speaker_label": ""}
                    candidates.append(unit)
            usable = choose_disjoint(candidates)
            info["anchored_units"] = len(candidates)
            info["unambiguous_units"] = len(usable)
            if not usable:
                info["reason"] = "no_reliable_local_alignment"
                continue
            if file_hash(source) != digest:
                raise ValueError("Source audio differs from the cache fingerprint")
            audio = read_mono(source)
            if not np.isfinite(audio).all() or abs(len(frames) * stride - len(audio)) > 2 * stride:
                raise ValueError("Cache length differs from source audio")
            info["raw_seconds"] = len(audio) / SAMPLE_RATE
            fingerprints = fingerprint([digest, usable, alphabet])[:24]
            work = output / "recovery_records" / rid / fingerprints
            # Evaluate the same segment-level gates after grouping short neighbouring units.
            groups = []
            for unit in usable:
                if not groups or groups[-1][-1]["document_id"] != unit["document_id"]:
                    groups.append([])
                groups[-1].append(unit)
            for group in groups:
                for row in segment_rows(record, group[0]["document_id"], group, audio, speech,
                                        work, threshold, {}, set(alphabet)):
                    if not row["path"] or set(row["quality_flags"].split("|")) & BLOCKING:
                        continue
                    path = work / row["path"]
                    row.update(path=path.relative_to(output).as_posix(), source_sha256=digest,
                               audio_sha256=file_hash(path), review_status="needs_review",
                               training_eligible=0)
                    if row["segment_id"] in original or row["audio_sha256"] in audio_hashes:
                        continue
                    audio_hashes.add(row["audio_sha256"])
                    recovered.append({field: "" if row.get(field) is None else str(row[field])
                                      for field in SEGMENT_FIELDS})
                    info["segments"] += 1
                    info["seconds"] += row["duration"]
            info["status"] = "recovered" if info["segments"] else "deferred"
            info["reason"] = "local_anchors_and_quality_pass" if info["segments"] else "segment_quality_gates"
        except (OSError, ValueError, RuntimeError) as error:
            info["reason"] = f"{type(error).__name__}: {error}"
        finally:
            report.append(info)
            write_json(output / "recovery_audit.json", report)
            print(rid, info["reason"], info["segments"], round(info["seconds"], 2), flush=True)
    if not recovered:
        return None
    return publish(release, base, revision, output, original, pilot, recovered, report, alphabet, returned)


def publish(parent, base, revision, output, original, pilot, recovered, report, alphabet, returned):
    old_edits = parent / "merged_reviews.json"
    if returned is not None:
        pilot = {**pilot, **{k: v for k, v in merge_reviews(base, revision, returned).items()
                             if k in {"decisions", "conflicts"}}}
    elif old_edits.is_file():
        merged = read_json(old_edits)
        if merged["manifest_sha256"] != revision:
            raise ValueError("Parent review version mismatch")
        pilot = {**pilot, "decisions": merged["decisions"], "conflicts": merged["conflicts"]}
    rows = [*original.values(), *recovered]
    unique_segments(rows)
    groups = assign_groups(rows, pilot["decisions"])
    temp = output / "recovery_publication"
    write_csv(temp / "segments.csv", rows, SEGMENT_FIELDS)
    write_json(temp / "groups.json", groups)
    write_json(temp / "pilot_reviews.json", pilot)
    write_json(temp / "alphabet.json", alphabet)
    write_json(temp / "recovery_audit.json", report)
    summary = {"base_segments": len(original), "segments": len(rows),
               "added_segments": len(recovered),
               "added_seconds": round(sum(float(row["duration"]) for row in recovered), 6)}
    write_json(temp / "summary.json", summary)
    names = ("segments.csv", "groups.json", "pilot_reviews.json", "alphabet.json",
             "recovery_audit.json", "summary.json")
    manifest = {"schema": 1, "model_revision": REVISION, "parent_manifest_sha256": revision,
                "files": {name: file_hash(temp / name) for name in names}}
    child = fingerprint(manifest)
    target = output / "releases" / child
    target.mkdir(parents=True, exist_ok=True)
    from .oral_review import write_atomic
    for name in names:
        payload = (temp / name).read_bytes()
        write_atomic(target / name, lambda path: path.write_bytes(payload))
    write_json(target / "dataset.json", manifest)
    write_json(output / "latest.json", {"manifest_sha256": child, **summary})
    return child


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus", "base", "output", "vocab"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--returned", type=Path)
    parser.add_argument("--replacement", type=Path)
    parser.add_argument("--infer-missing", action="store_true")
    args = parser.parse_args()
    print(recover(args.corpus, args.base, args.revision, args.output, read_json(args.vocab)["oss"],
                  args.returned, args.replacement, args.infer_missing))


if __name__ == "__main__":
    main()
