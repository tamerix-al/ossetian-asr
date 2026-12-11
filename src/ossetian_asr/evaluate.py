import argparse
import csv
import json
from importlib.metadata import version
from io import BytesIO
from math import gcd, isfinite
from pathlib import Path
from platform import python_version

import numpy as np
import soundfile

from .common_voice import clip_path, open_common_voice
from .metrics import corpus_error_counts, corpus_error_rates, phrase_error_rates
from .mms import ADAPTER, MODEL_ID, SAMPLE_RATE, MMSRecognizer
from .normalization import normalize_text

EVALUATION_SPLITS = ("dev", "train")


def decode_audio(data: bytes):
    with soundfile.SoundFile(BytesIO(data)) as audio:
        rate = audio.samplerate
        # MP3 metadata can describe more frames than the decoder returns.
        # Count actual reads and preserve any errors raised by libsndfile.
        chunks = []
        while len(samples := audio.read(8192, dtype="float32", always_2d=True)):
            if not np.isfinite(samples).all():
                raise ValueError("Non-finite decoded audio")
            chunks.append(samples.mean(axis=1))
    if not chunks or rate <= 0:
        raise ValueError("Empty decoded audio or invalid sample rate")
    waveform = np.concatenate(chunks)
    decoded_frames = len(waveform)
    duration = decoded_frames / rate
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = gcd(rate, SAMPLE_RATE)
        waveform = resample_poly(waveform, SAMPLE_RATE // divisor, rate // divisor)
    expected_samples = (decoded_frames * SAMPLE_RATE + rate - 1) // rate
    if waveform.shape != (expected_samples,):
        raise ValueError(f"Expected {expected_samples} mono samples at {SAMPLE_RATE} Hz, got {waveform.shape}")
    if waveform.dtype != np.float32 or not np.isfinite(waveform).all():
        raise ValueError("Invalid mono float32 waveform after audio preprocessing")
    return waveform, duration


def check_first_dev_clip(archive: Path) -> dict:
    """Run the same decoding as inference on the first Dev recording."""
    with open_common_voice(archive, ("dev",)) as (metadata, clips, open_file):
        if not metadata["dev"]:
            raise ValueError("Dev contains no recordings")
        name = metadata["dev"][0]["path"]
        path = clip_path(name)
        if path not in clips:
            raise ValueError(f"dev row 1, clip {name!r}: missing or invalid audio path")
        try:
            with open_file(clips[path]) as stream:
                data = stream.read()
            waveform, duration = decode_audio(data)
        except (OSError, EOFError, ValueError, RuntimeError) as error:
            raise RuntimeError(f"dev row 1, clip {name!r}: {error}") from error
    return {
        "clip_id": name,
        "mp3_bytes": len(data),
        "duration_seconds": duration,
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "samples": len(waveform),
        "dtype": str(waveform.dtype),
        "has_nan": bool(np.isnan(waveform).any()),
        "has_inf": bool(np.isinf(waveform).any()),
        "libsndfile": soundfile.__libsndfile_version__,
    }


def evaluate_splits(archive, splits, limit, transcribe):
    predictions = {}
    with open_common_voice(archive, splits) as (metadata, clips, open_file):
        clip_order = {path: index for index, path in enumerate(clips)}
        for split, rows in metadata.items():
            selected = rows[:limit]
            if not selected:
                raise ValueError(f"{split} has no selected records")
            jobs = []
            for index, row in enumerate(selected, start=1):
                path = clip_path(row["path"])
                if path not in clips:
                    raise ValueError(f"{split} row {index}, clip {row['path']!r}: missing or invalid audio path")
                jobs.append((clip_order[path], index, path, row))

            results = {}
            # Archive order avoids a gzip rewind for each clip.
            for _, index, path, row in sorted(jobs):
                try:
                    with open_file(clips[path]) as stream:
                        waveform, duration = decode_audio(stream.read())
                    hypothesis = transcribe(waveform)
                except (OSError, EOFError, ValueError, RuntimeError) as error:
                    raise RuntimeError(f"{split} row {index}, clip {row['path']!r}: {error}") from error
                results[index] = prediction_row(index, row, duration, hypothesis)
            predictions[split] = [results[index] for index in range(1, len(selected) + 1)]
    return predictions


def prediction_row(index, row, duration, hypothesis):
    reference = row["sentence"]
    rates = phrase_error_rates(reference, hypothesis)
    return {
        "row": index,
        "clip_id": row["path"],
        "client_id": row["client_id"],
        "duration_seconds": duration,
        "reference": reference,
        "prediction": hypothesis,
        "normalized_reference": normalize_text(reference),
        "normalized_prediction": normalize_text(hypothesis),
        "wer": rates.wer,
        "cer": rates.cer,
    }


def write_results(output_dir: Path, predictions, config):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for split, rows in predictions.items():
        references = [row["reference"] for row in rows]
        hypotheses = [row["prediction"] for row in rows]
        rates = corpus_error_rates(references, hypotheses)
        word_errors, words, char_errors, chars = corpus_error_counts(references, hypotheses)
        metrics[split] = {
            "records": len(rows),
            "duration_seconds": sum(row["duration_seconds"] for row in rows),
            "word_errors": word_errors,
            "reference_words": words,
            "character_errors": char_errors,
            "reference_characters": chars,
            "wer": rates.wer if isfinite(rates.wer) else "inf",
            "cer": rates.cer if isfinite(rates.cer) else "inf",
        }
        with (output_dir / f"{split}_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for filename, payload in (("metrics.json", metrics), ("run_config.json", config)):
        (output_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the MMS Ossetian baseline")
    parser.add_argument("--archive", required=True, type=Path, help="Local .tar.gz or corpus folder")
    parser.add_argument("--split", choices=(*EVALUATION_SPLITS, "both"), default="dev")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N TSV records per split")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--revision", default="main", help="Hugging Face model revision")
    parser.add_argument("--output-dir", type=Path, default=Path("results/e0"))
    parser.add_argument("--check-audio", action="store_true", help="Decode the first Dev clip without MMS")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.check_audio:
        print(json.dumps(check_first_dev_clip(args.archive), ensure_ascii=False, indent=2))
        return
    splits = EVALUATION_SPLITS if args.split == "both" else (args.split,)
    if not args.archive.exists():
        raise FileNotFoundError(args.archive)
    recognizer = MMSRecognizer(args.device, args.revision)
    predictions = evaluate_splits(args.archive, splits, args.limit, recognizer.transcribe)
    config = {
        "model": MODEL_ID,
        "requested_revision": args.revision,
        "revision": recognizer.revision,
        "adapter": ADAPTER,
        "archive": str(args.archive.resolve()),
        "splits": list(splits),
        "limit": args.limit,
        "device": str(recognizer.device),
        "dtype": "float32",
        "sampling_rate": SAMPLE_RATE,
        "output_dir": str(args.output_dir.resolve()),
        "versions": {
            "python": python_version(),
            "libsndfile": soundfile.__libsndfile_version__,
            **{name: version(name) for name in (
                "torch", "transformers", "huggingface-hub", "safetensors",
                "numpy", "soundfile", "scipy",
            )},
        },
    }
    metrics = write_results(args.output_dir, predictions, config)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
