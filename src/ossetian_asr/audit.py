import argparse
import csv
import json
import tarfile
from collections import Counter
from io import BytesIO
from itertools import combinations
from pathlib import Path, PurePosixPath

import soundfile

from .common_voice import open_common_voice
from .normalization import normalize_text

EXPECTED_ROWS = {"train": 414, "dev": 252, "test": 219}
REPORT_PATH = Path("results/e0/data_audit.json")


def _clip_path(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if (
        not path.parts or path.is_absolute() or ".." in path.parts
        or "\\" in name or ":" in name or "\x00" in name
    ):
        return None
    return path


def _decoded_seconds(data: bytes) -> float | None:
    try:
        with soundfile.SoundFile(BytesIO(data)) as audio:
            frames = sum(len(block) for block in audio.blocks(blocksize=8192, dtype="float32"))
            if frames and frames == audio.frames:
                return frames / audio.samplerate
    except soundfile.SoundFileError:
        pass
    return None


def audit_corpus(source: str | Path) -> dict:
    with open_common_voice(source) as (splits, clips, open_file):
        referenced = {_clip_path(row["path"]) for rows in splits.values() for row in rows}
        durations = {}
        for path, file_path in clips.items():
            if path in referenced:
                with open_file(file_path) as stream:
                    durations[path] = _decoded_seconds(stream.read())

    stats = {}
    speakers = {}
    paths_by_split = {}
    for split, rows in splits.items():
        paths = Counter()
        speaker_counts = Counter()
        audio_seconds = 0.0
        decoded_audio_rows = 0
        audio_decode_error_rows = []
        missing_audio_rows = []
        invalid_path_rows = []
        empty_transcription_rows = []
        missing_client_id_rows = []
        for row_number, row in enumerate(rows, start=1):
            path = _clip_path(row["path"])
            if path is None:
                invalid_path_rows.append(row_number)
            else:
                paths[path.as_posix()] += 1
                if path not in durations:
                    missing_audio_rows.append(row_number)
                elif durations[path] is None:
                    audio_decode_error_rows.append(row_number)
                else:
                    decoded_audio_rows += 1
                    audio_seconds += durations[path]
            if not normalize_text(row["sentence"]):
                empty_transcription_rows.append(row_number)
            client_id = row["client_id"].strip()
            if client_id:
                speaker_counts[client_id] += 1
            else:
                missing_client_id_rows.append(row_number)

        paths_by_split[split] = set(paths)
        speakers[split] = set(speaker_counts)
        expected = EXPECTED_ROWS[split]
        stats[split] = {
            "rows": len(rows),
            "expected_rows": expected,
            "matches_expected_rows": len(rows) == expected,
            "unique_speakers": len(speakers[split]),
            "recordings_by_client_id": dict(sorted(speaker_counts.items())),
            "audio_duration_minutes": audio_seconds / 60,
            "decoded_audio_rows": decoded_audio_rows,
            "audio_decode_error_rows": audio_decode_error_rows,
            "missing_client_id_rows": missing_client_id_rows,
            "missing_audio_rows": missing_audio_rows,
            "invalid_path_rows": invalid_path_rows,
            "empty_transcription_rows": empty_transcription_rows,
            "duplicate_audio_paths": {path: count for path, count in sorted(paths.items()) if count > 1},
            "duplicate_rows": len(rows) - len({tuple(row.items()) for row in rows}),
        }

    return {
        "splits": stats,
        "unique_speakers": len(set.union(*speakers.values())),
        "speaker_overlaps": {
            f"{left}_{right}": len(speakers[left] & speakers[right])
            for left, right in combinations(splits, 2)
        },
        "audio_path_overlaps": {
            f"{left}_{right}": sorted(paths_by_split[left] & paths_by_split[right])
            for left, right in combinations(splits, 2)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit local Common Voice Ossetian splits")
    parser.add_argument("--archive", required=True, type=Path, help="Local .tar.gz or corpus folder")
    args = parser.parse_args()
    try:
        report = audit_corpus(args.archive)
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, EOFError, ValueError, tarfile.TarError, csv.Error) as error:
        parser.exit(1, f"Audit failed: {error}\n")

    for split, stats in report["splits"].items():
        print(
            f"{split}: {stats['rows']}/{stats['expected_rows']} rows, "
            f"{stats['unique_speakers']} speakers, "
            f"{stats['audio_duration_minutes']:.2f} min decoded, "
            f"{len(stats['audio_decode_error_rows'])} decode errors, "
            f"{len(stats['missing_audio_rows'])} missing clips, "
            f"{len(stats['invalid_path_rows'])} invalid paths, "
            f"{len(stats['empty_transcription_rows'])} empty transcripts, "
            f"{len(stats['duplicate_audio_paths'])} duplicate paths, "
            f"{stats['duplicate_rows']} duplicate rows"
        )
    overlaps = ", ".join(f"{pair}={count}" for pair, count in report["speaker_overlaps"].items())
    print(f"Unique speakers: {report['unique_speakers']}. Speaker overlaps: {overlaps}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
