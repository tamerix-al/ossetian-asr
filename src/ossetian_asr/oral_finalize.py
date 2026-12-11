"""Finalize a reviewed oral release using the existing versioned review pipeline."""

import argparse
import wave
from collections import Counter, defaultdict
from pathlib import Path

from .common_voice import load_common_voice
from .normalization import normalize_text
from .oral_review import (
    export_reviews, file_hash, load_release, merge_reviews, read_csv, read_json,
    write_csv, write_json,
)
from .oral_usage import USAGE_RIGHTS


def summarize(rows):
    return {"segments": len(rows), "seconds": round(sum(float(r["duration"]) for r in rows), 3)}


def finalize(root, returned, archive, output, *, revision=None, paths=None, personal=None):
    revision = revision or read_json(root / "latest.json")["manifest_sha256"]
    _, rows, groups, _ = load_release(root, revision)
    paths = sorted(returned.glob("reviewer-*.json") if paths is None else paths)
    merged = merge_reviews(root, revision, returned, review_paths=paths)
    submissions = merged["submissions"]
    identities = [item["identity"] for item in submissions.values()]
    if sorted((i["manifest_sha256"], i["group_number"]) for i in identities) != [
        (revision, group["number"]) for group in groups
    ]:
        raise ValueError("Expected one submission per group of the latest release")
    by_group = {item["identity"]["group_number"]: item["decisions"] for item in submissions.values()}
    coverage = []
    for group in groups:
        decisions = by_group[group["number"]]
        missing = sorted(set(group["segment_ids"]) - decisions.keys())
        coverage.append({"group": group["number"], "assigned": len(group["segment_ids"]),
                         "returned": len(decisions), "missing": missing})
    if personal is not None:
        from .oral_review import check_decision

        payload = read_json(personal)
        edits = payload["decisions"]
        if payload["manifest_sha256"] != revision or set(edits) - rows.keys():
            raise ValueError("Personal review does not match the oral release")
        applied = {}
        for sid, edit in edits.items():
            if edit.get("confirmed") is not True:
                continue
            decision = check_decision(edit, rows[sid])
            reason = edit.get("reason", "").strip()
            if decision["status"] == "needs_review" or (decision["status"] == "rejected" and not reason):
                raise ValueError(f"Invalid confirmed personal decision: {sid}")
            applied[sid] = {**decision, "reason": reason}
            merged["decisions"][sid] = decision
            merged["conflicts"].pop(sid, None)
        merged["personal"] = {"sha256": file_hash(personal), "applied": applied}
    output.mkdir(parents=True, exist_ok=True)
    review_export = output / "review_export"
    stats = export_reviews(root, revision, merged=merged, output=review_export, audio_workers=12)
    candidates = read_csv(review_export / "train.csv")
    cv, _ = load_common_voice(archive)
    heldout = [row for split in ("dev", "test") for row in cv[split]]
    heldout_text = {normalize_text(row["sentence"]) for row in heldout}
    heldout_ids = {row["client_id"] for row in heldout}
    train_ids = {row["client_id"] for row in cv["train"]}
    eligible, exclusions = [], []
    audio_seen, units_seen = set(), set()
    time_seen = defaultdict(list)
    for row in sorted(candidates, key=lambda r: (r["source_sha256"], float(r["start"]), r["segment_id"])):
        sid = row["segment_id"]
        with wave.open(str(root / row["path"])) as wav:
            seconds = wav.getnframes() / wav.getframerate()
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
                raise ValueError(f"{sid}: expected mono 16 kHz PCM16")
        start, end = float(row["start"]), float(row["end"])
        if not (0 <= start < end and 0 < seconds
                and abs(seconds - float(row["duration"])) <= .02
                and abs(seconds - (end - start)) <= .02):
            raise ValueError(f"{sid}: inconsistent audio duration")
        units = set(filter(None, row["unit_ids"].split("|")))
        intervals = time_seen[row["source_sha256"]]
        flags = []
        if row["audio_sha256"] in audio_seen:
            flags.append("duplicate_audio")
        if units & units_seen:
            flags.append("duplicate_transcript_units")
        if any(min(end, right) - max(start, left) > .02 for left, right in intervals):
            flags.append("overlapping_source_audio")
        if row["sentence"] in heldout_text:
            flags.append("cv_heldout_text")
        if row["client_id"] in heldout_ids:
            flags.append("cv_heldout_speaker_id")
        if flags:
            exclusions.append({"segment_id": sid, "reasons": flags})
            continue
        eligible.append(row)
        audio_seen.add(row["audio_sha256"])
        units_seen.update(units)
        intervals.append((start, end))

    if not eligible:
        raise ValueError("No eligible oral data")
    speakers = defaultdict(list)
    for row in eligible:
        speakers[row["client_id"]].append(row)
    speaker_labels = {key: sorted({row["speaker_label"] for row in items})
                      for key, items in speakers.items()}
    ids_by_label = defaultdict(set)
    for key, labels in speaker_labels.items():
        for label in labels:
            ids_by_label[normalize_text(label)].add(key)
    train_path = output / "train.csv"
    write_csv(train_path, eligible, list(eligible[0]))
    write_json(output / "merged_reviews.json", merged)
    stats.update({
        "manifest_sha256": revision, "train_sha256": file_hash(train_path),
        "archive_sha256": file_hash(archive),
        "reviews_sha256": {path.name: file_hash(path) for path in paths},
        "release_segments": len(rows), "groups": coverage, "conflicts": sorted(merged["conflicts"]),
        "status_counts": dict(Counter(merged["decisions"].get(sid, {}).get("status", "undecided")
                                      for sid in rows)),
        "train": summarize(eligible), "exclusions": exclusions,
        "train_recordings": len({row["recording_id"] for row in eligible}),
        "train_duplicate_audio": len(eligible) - len(audio_seen),
        "split_sizes": {key: len(value) for key, value in cv.items()},
        "combined_train_segments": len(eligible) + len(cv["train"]),
        "speakers": {key: summarize(items) for key, items in sorted(speakers.items())},
        "speaker_labels_by_id": speaker_labels,
        "speaker_labels_with_multiple_ids": {key: sorted(ids) for key, ids in ids_by_label.items()
                                             if len(ids) > 1},
        "quality_exclusion_flags": dict(Counter(
            flag for row in read_csv(review_export / "ossetian_excluded.csv")
            for flag in row["quality_flags"].split("|")
            if flag in {"speaker_id_unknown", "unsupported_training_text"}
        )),
        "cv_train_matching_speaker_ids": sorted(train_ids & speakers.keys()),
        "speaker_check_scope": "Exact IDs only; oral and Common Voice use different namespaces.",
        "repeated_train_transcriptions": sum(count - 1 for count in
                                             Counter(r["sentence"] for r in eligible).values()),
        "edited_train_transcripts": sum(normalize_text(r["original_text"]) != r["sentence"] for r in eligible),
        "train_quality_flags": dict(Counter(flag for r in eligible for flag in
                                            filter(None, r["quality_flags"].split("|")))),
    })
    write_json(output / "stats.json", stats)
    write_json(output / "dataset.json", {
        "oral_release_sha256": revision, "train_sha256": stats["train_sha256"],
        "archive_sha256": stats["archive_sha256"], "usage_rights": USAGE_RIGHTS,
        "oral_train": stats["train"], "combined_train_segments": stats["combined_train_segments"],
    })
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oral-root", "reviews", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    stats = finalize(args.oral_root, args.reviews, args.archive, args.output)
    print(stats["train"], "combined_train_segments:", stats["combined_train_segments"])


if __name__ == "__main__":
    main()
