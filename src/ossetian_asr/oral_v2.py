"""Freeze Oral v2 against the actual E2 sources and publish its audit."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

from .oral_finalize import finalize, summarize
from .oral_review import file_hash, read_csv, read_json, unique_segments, write_json


def build(oral, reviews, personal, archive, e2, output):
    if output.exists():
        raise FileExistsError(output)
    reference = read_json(e2 / "stats.json")
    revision = reference["manifest_sha256"]
    paths = [reviews / name for name in sorted(reference["reviews_sha256"])]
    if len(paths) != 4 or any(file_hash(p) != reference["reviews_sha256"][p.name] for p in paths):
        raise ValueError("The four team reviews differ from E2")
    old_path = e2 / "train.csv"
    if file_hash(old_path) != reference["train_sha256"] or file_hash(archive) != reference["archive_sha256"]:
        raise ValueError("E2 Train or Common Voice differs from the audited dataset")
    personal_hash = file_hash(personal)
    old = unique_segments(read_csv(old_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f'.oral-v2-{uuid4().hex}'
    try:
        stats = finalize(oral, reviews, archive, stage, revision=revision, paths=paths, personal=personal)
        new = unique_segments(read_csv(stage / "train.csv"))
        old_reviews = read_json(e2 / "merged_reviews.json")["decisions"]
        merged = read_json(stage / "merged_reviews.json")
        if file_hash(personal) != personal_hash or merged["personal"]["sha256"] != personal_hash:
            raise ValueError("Personal review changed during finalization")
        edits = merged["personal"]["applied"]
        shared = old.keys() & new.keys()
        transition = Counter(f"{old_reviews.get(sid, {}).get('status', 'undecided')} -> {edit['status']}"
                             for sid, edit in edits.items())
        delta = {
            "e2_train_sha256": reference["train_sha256"], "personal_sha256": personal_hash,
            "confirmed_personal_decisions": len(edits), "personal_status_transitions": dict(transition),
            "e2_oral_train": summarize(old.values()), "oral_v2_train": summarize(new.values()),
            "added_segment_ids": sorted(new.keys() - old.keys()),
            "removed_segment_ids": sorted(old.keys() - new.keys()),
            "changed_transcript_ids": sorted(sid for sid in shared if old[sid]["sentence"] != new[sid]["sentence"]),
            "combined_train_segments": stats["combined_train_segments"],
            "e2_status_counts": reference["status_counts"], "oral_v2_status_counts": stats["status_counts"],
        }
        write_json(stage / "delta_e2.json", delta)
        metadata = read_json(stage / "dataset.json")
        write_json(stage / "dataset.json", {**metadata, "personal_sha256": personal_hash})
        stage.rename(output)
    finally:
        if stage.is_dir():
            rmtree(stage)
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oral", "reviews", "personal", "archive", "e2", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(build(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
