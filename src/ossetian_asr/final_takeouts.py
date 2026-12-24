"""Prepare private diagnostic tests from Common Voice sentence-ID takeouts."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import soundfile

from .common_voice import open_common_voice
from .evaluate import decode_audio
from .hub_inference import sha256
from .normalization import normalize_text
from .oral_review import write_csv, write_json

ARCHIVE = "1789491007526-cv-corpus-27.0-2026-09-11-os.tar.gz"
CV_SHA = "f9865f11563d7f469610c8cb52aab4bc726ebb860a614dcf7a384f19685a5186"


def metadata_text(text):
    """Only reverse provably reversible UTF-8/CP1251 mojibake; never infer words."""
    lines, repaired, invalid = [], 0, []
    for index, line in enumerate(text.splitlines(), 1):
        if any(marker in line for marker in ("Р°", "Рµ", "РЈ", "С‹", "У•")):
            try:
                candidate = line.encode("cp1251").decode("utf-8")
                if candidate.encode("utf-8").decode("cp1251") != line:
                    raise ValueError("Not reversible")
                line = candidate
                repaired += 1
            except (UnicodeError, ValueError):
                invalid.append(index)
                continue
        lines.append(line)
    return "\n".join(lines), repaired, invalid


def pcm_hash(waveform):
    return hashlib.sha256(np.asarray(waveform, dtype="<f4").tobytes()).hexdigest()


def history(root):
    archive = root / "data" / ARCHIVE
    if sha256(archive) != CV_SHA:
        raise ValueError("Historical CV archive differs from the frozen experiment")
    prompts, text_splits, raw_splits, pcm_splits = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    with open_common_voice(archive) as (splits, clips, open_file):
        clip_splits = defaultdict(set)
        for split, rows in splits.items():
            for row in rows:
                text_splits[normalize_text(row["sentence"])].add(split)
                clip_splits[row["path"]].add(split)
                identifier = row.get("sentence_id")
                if identifier:
                    if identifier in prompts and normalize_text(prompts[identifier]) != normalize_text(row["sentence"]):
                        raise ValueError("Conflicting historical sentence IDs")
                    prompts[identifier] = row["sentence"]
        # Preserve physical archive order; no repeated gzip rewinds per clip.
        checked = 0
        for name, path in clips.items():
            membership = clip_splits.get(str(name))
            if not membership:
                continue
            with open_file(path) as handle:
                data = handle.read()
            waveform, _ = decode_audio(data)
            raw_splits[hashlib.sha256(data).hexdigest()].update(membership)
            pcm_splits[pcm_hash(waveform)].update(membership)
            checked += 1
            if checked % 200 == 0:
                print("Historical audio checked:", checked, flush=True)
    oral = root / "results/oral_v2/train.csv"
    if oral.is_file():
        with oral.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                text_splits[normalize_text(row["sentence"])].add("oral_train")
    return prompts, text_splits, raw_splits, pcm_splits


def prepare(root, output, *, skip_history=False):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new preparation directory")
    inputs = [("me", root / "data/final test me"),
              ("common_voice", root / "data/final test common voice")]
    refs, ref_sources, audit, exclusions, duplicates = {}, {}, [], [], []
    for group, directory in inputs:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob("*.txt")):
            text = path.read_text(encoding="utf-8-sig")
            text, repaired, invalid = metadata_text(text)
            reader = csv.DictReader(io.StringIO(text), delimiter="\t")
            valid = {"original_sentence_id", "sentence"} <= set(reader.fieldnames or [])
            audit.append({"group": group, "file": path.name, "sha256": sha256(path),
                          "valid_reference_table": valid, "encoding_lines_repaired": repaired,
                          "encoding_invalid_lines": invalid})
            if not valid:
                continue
            for row in reader:
                identifier, sentence = row["original_sentence_id"], row["sentence"]
                if identifier in refs and normalize_text(refs[identifier]) != normalize_text(sentence):
                    raise ValueError(f"Conflicting provided references: {identifier}")
                refs[identifier] = sentence
                ref_sources[identifier] = "provided_prompt"
    historical, text_splits, raw_splits, pcm_splits = ({}, {}, {}, {}) if skip_history else history(root)
    for identifier, sentence in historical.items():
        if identifier not in refs:
            refs[identifier] = sentence
            ref_sources[identifier] = "historical_cv_sentence_id"
    output.mkdir(parents=True, exist_ok=False)
    rows, seen = [], {}
    raw_count = 0
    for group, directory in inputs:
        for path in sorted(directory.glob("*.zip")):
            print("Preparing takeout:", group, path.name, flush=True)
            archive_hash = sha256(path)
            match = re.search(r"takeout_(\d+)", path.name)
            if not match:
                raise ValueError(f"Cannot identify takeout: {path.name}")
            takeout = match[1]
            speaker = "me_01" if group == "me" else "cv_" + takeout
            with ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.is_dir() or not entry.filename.lower().endswith(".mp3"):
                        continue
                    raw_count += 1
                    member = PurePosixPath(entry.filename)
                    identifier = member.stem
                    if (member.is_absolute() or ".." in member.parts or "\\" in entry.filename
                            or not re.fullmatch(r"[0-9a-f]{64}", identifier) or entry.file_size > 50_000_000):
                        raise ValueError("Unsafe or unrecognized takeout member")
                    data = archive.read(entry)
                    waveform, duration = decode_audio(data)
                    digest, pcm = hashlib.sha256(data).hexdigest(), pcm_hash(waveform)
                    key = pcm
                    info = {"group": group, "takeout": takeout, "sentence_id": identifier,
                            "speaker_id": speaker, "duration_seconds": duration, "audio_sha256": digest,
                            "pcm_sha256": pcm}
                    if key in seen:
                        duplicates.append({**info, "same_as": seen[key]})
                        continue
                    clip = group + "_" + takeout + "_" + identifier[:16]
                    seen[key] = clip
                    if identifier not in refs or not normalize_text(refs[identifier]):
                        exclusions.append({**info, "reason": "missing_reference"})
                        continue
                    reference = refs[identifier]
                    audio_overlap = set(raw_splits.get(digest, ())) | set(pcm_splits.get(pcm, ()))
                    text_overlap = set(text_splits.get(normalize_text(reference), ()))
                    audio_path = output / "audio" / (clip + ".wav")
                    audio_path.parent.mkdir(exist_ok=True)
                    soundfile.write(audio_path, waveform, 16000, subtype="FLOAT")
                    row = {"clip_id": clip, "speaker_id": speaker, "audio_path": "audio/" + audio_path.name,
                           "reference": reference, "group": group, "reference_status": "prompt_unverified",
                           "reference_source": ref_sources[identifier], "sentence_id": identifier,
                           "source_archive_sha256": archive_hash, "source_audio_sha256": digest, "pcm_sha256": pcm,
                           "historical_audio_overlap": "|".join(sorted(audio_overlap)),
                           "historical_text_overlap": "not_checked" if skip_history else "|".join(sorted(text_overlap)),
                           "cohort": "not_checked" if skip_history else "seen_text" if text_overlap else "unseen_text",
                           "duration_seconds": duration}
                    rows.append(row)
    if not rows:
        raise ValueError("No recordings with usable references")
    # Existing historical audio may be useful for diagnostics, but never counted as new audio.
    novel = [r for r in rows if not r["historical_audio_overlap"]]
    write_csv(output / "manifest_all_diagnostic.csv", rows, list(rows[0]))
    if novel:
        write_csv(output / "manifest.csv", novel, list(novel[0]))
    write_csv(output / "review.csv", rows, list(rows[0]))
    write_json(output / "preparation.json", {"scope": "diagnostic prompt-based; references not audio-verified",
        "historical_check": "not_run" if skip_history else "CV raw+mono16k PCM and exact normalized CV/Oral text",
        "raw_recordings": raw_count, "scorable_unique_recordings": len(rows), "novel_audio_recordings": len(novel),
        "groups": dict(Counter(r["group"] for r in rows)),
        "speakers": dict(Counter(r["speaker_id"] for r in rows)),
        "minutes": sum(float(r["duration_seconds"]) for r in rows) / 60,
        "metadata_audit": audit, "duplicates": duplicates, "excluded": exclusions,
        "historical_audio_matches": [r["clip_id"] for r in rows if r["historical_audio_overlap"]]})
    print(json.dumps({"output": str(output), "raw": raw_count, "scorable_unique": len(rows),
                      "novel_audio": len(novel), "duplicates": len(duplicates), "missing_references": len(exclusions),
                      "history_checked": not skip_history}, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-history", action="store_true", help="Preparation only; no independence claims")
    args = parser.parse_args()
    prepare(args.root, args.output, skip_history=args.skip_history)


if __name__ == "__main__":
    main()
