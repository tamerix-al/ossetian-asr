"""Resume full-corpus MMS, VAD and CTC processing without changing source files."""

import argparse
import logging
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from .mms import MMSRecognizer, SAMPLE_RATE
from .oral_pair_audit import decode_cache, ngrams
from .oral_pilot import (
    FIELDS, PILOT, REVISION, Thresholds, align_units, audio_key, detect_speech, emissions,
    read_mono, segment_rows, source_path, supported_characters, untranscribed_speech,
)
from .oral_review import (
    assign_groups, file_hash, fingerprint, import_pilot, read_csv, read_json, unique_segments,
    write_atomic, write_csv, write_json,
)

LOG = logging.getLogger(__name__)
SEGMENT_FIELDS = [*FIELDS, "audio_sha256", "source_sha256"]
ISSUE_FIELDS = ("recording_id", "seconds", "status", "reason", "catalogue_documents",
                "best_document", "best_matches", "runner_up_matches", "observed_ngrams",
                "units", "aligned_units", "source_audio", "source_sha256", "vad_seconds")


class Corpus:
    def __init__(self, path, output, pilot, vocab, device, thresholds):
        self.path, self.output, self.pilot = path, output, pilot
        self.device, self.thresholds = device, thresholds
        self.tokenizer = SimpleNamespace(encoder=vocab, pad_token_id=vocab["<pad>"],
                                         unk_token_id=vocab["<unk>"], word_delimiter_token="|")
        self.vocabulary = {index: token for token, index in vocab.items()}
        if sorted(self.vocabulary) != list(range(len(vocab))):
            raise ValueError("Non-contiguous MMS vocabulary")
        self.model = self.vad = None
        self.records = read_csv(path / "metadata.csv")
        self.links, self.units = defaultdict(list), defaultdict(list)
        for link in read_csv(path / "recording_documents.csv"):
            self.links[link["recording_id"]].append(link["document_id"])
        self.document_usage = Counter(doc for docs in self.links.values() for doc in docs)
        for unit in read_csv(path / "transcript_units.csv"):
            self.units[unit["document_id"]].append(unit)
        for units in self.units.values():
            units.sort(key=lambda unit: int(unit["position"]))
        self.references = {
            doc: ngrams(" ".join(unit["text"] for unit in units)) for doc, units in self.units.items()
        }

    def cached(self, cache, legacy, name):
        path = cache / name
        if path.is_file() or not (legacy / name).is_file():
            return path
        return legacy / name

    def load_emissions(self, path, audio):
        if not path.exists():
            if self.model is None:
                self.model = MMSRecognizer(device=self.device, revision=REVISION)
                if self.model.processor.tokenizer.encoder != self.tokenizer.encoder:
                    raise ValueError("MMS vocab does not match the cache alphabet")
            frames, stride = emissions(audio, self.model)

            def save(temp):
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, probabilities=frames, stride=stride)

            write_atomic(path, save)
        with np.load(path, allow_pickle=False) as data:
            frames, stride = data["probabilities"], int(data["stride"])
        if (frames.ndim != 2 or frames.shape[1] != len(self.vocabulary) or not len(frames)
                or not np.isfinite(frames).all() or stride != 320
                or abs(len(frames) * stride - len(audio)) > 2 * stride):
            raise ValueError("Invalid cached MMS emissions")
        return frames, stride

    def audit_pair(self, emissions_path, linked):
        observed = ngrams(decode_cache(emissions_path, self.vocabulary))
        ranked = sorted(((len(text & observed), doc) for doc, text in self.references.items()),
                        key=lambda candidate: (-candidate[0], candidate[1]))
        if not ranked:
            return {}, "no_reference_text"
        count, best = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else 0
        audit = dict(best_document=best, best_matches=count, runner_up_matches=runner_up,
                     observed_ngrams=len(observed))
        if count < 20 or count < 2 * runner_up:
            return audit, "inconclusive_audio_text_match"
        if best not in linked:
            return audit, "alternative_document_candidate"
        return audit, ""

    def process(self, record, source, digest, *, cached_only):
        rid = record["recording_id"]
        linked = self.links[rid]
        info = dict(recording_id=rid, seconds=float(record["duration"] or 0),
                    catalogue_documents="|".join(linked), source_audio=record["audio_path"],
                    source_sha256=digest)

        def problem(reason, status="deferred"):
            return dict(info, status=status, reason=reason), []

        cache = self.output / "cache" / rid / digest
        legacy = self.pilot / "cache" / rid / digest
        frames_path = self.cached(cache, legacy, f"mms-{REVISION}.npz")
        if cached_only and not frames_path.is_file():
            return problem("no_cached_mms", "pending")
        waveform = self.cached(cache, legacy, "mono16k.wav")
        if waveform.is_file():
            audio, rate = sf.read(waveform, dtype="float32")
        else:
            audio, rate = read_mono(source), SAMPLE_RATE
        if rate != SAMPLE_RATE or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Invalid cached mono WAV")
        if not np.isclose(len(audio) / rate, info["seconds"], atol=0.1, rtol=0):
            raise ValueError("Audio length differs from catalogue")
        frames, stride = self.load_emissions(frames_path, audio)
        speech_path = self.cached(cache, legacy, "silero-6.2.0.json")
        if not speech_path.is_file():
            if cached_only:
                return problem("no_cached_vad", "pending")
            import torch

            threads = torch.get_num_threads()
            try:
                if self.vad is None:
                    from silero_vad import load_silero_vad

                    self.vad = load_silero_vad()
                torch.set_num_threads(1)
                write_json(speech_path, detect_speech(audio, self.vad))
            finally:
                torch.set_num_threads(threads)
        speech = read_json(speech_path)
        previous_end = 0
        for interval in speech:
            if not previous_end <= interval["start"] < interval["end"] <= len(audio):
                raise ValueError("Invalid cached VAD intervals")
            previous_end = interval["end"]
        info["vad_seconds"] = sum(span["end"] - span["start"] for span in speech) / rate
        audit, reason = self.audit_pair(frames_path, linked)
        info.update(audit)
        if (len(linked) != 1 or record["correspondence"] != "document_to_recording"
                or self.document_usage[linked[0]] != 1):
            return problem("ambiguous_catalogue_pair")
        doc = linked[0]
        units = self.units.get(doc, [])
        if not units or any(unit["recording_id"] != rid for unit in units):
            return problem("missing_or_unassigned_transcript_units")
        if len({unit["position"] for unit in units}) != len(units):
            return problem("duplicate_transcript_positions")
        if reason and (rid not in PILOT or reason == "alternative_document_candidate"):
            return problem(reason)
        if reason:
            info["reason"] = f"pilot_pair_manually_reviewed|{reason}"
        alignment_name = f"alignment-v2-{fingerprint([REVISION, units])[:32]}.json"
        alignment_path = self.cached(cache, legacy, alignment_name)
        old_name = f"alignment-v2-{REVISION}-{fingerprint(units)}.json"
        if not alignment_path.is_file() and (legacy / old_name).is_file():
            alignment_path = legacy / old_name
        if not alignment_path.is_file():
            alignment = align_units(units, frames, stride, self.tokenizer)
            write_json(alignment_path, {"units": alignment})
        alignment = read_json(alignment_path)["units"]
        if [unit["unit_id"] for unit in alignment] != [unit["unit_id"] for unit in units]:
            raise ValueError("Alignment cache belongs to another transcript")
        info.update(units=len(units), aligned_units=sum(unit["start"] is not None for unit in alignment))
        if not info["aligned_units"]:
            return problem("ctc_produced_no_boundaries")
        acceptable = sum(unit["score"] is not None and unit["score"] >= self.thresholds.min_ctc_score
                         for unit in alignment)
        if rid not in PILOT and acceptable * 2 < len(units):
            return problem("low_ctc_support_for_recording")
        work_id = fingerprint([2, digest, REVISION, units, asdict(self.thresholds)])[:32]
        work = self.output / "records" / rid / work_id
        receipt = work / "result.json"
        if receipt.is_file():
            result = read_json(receipt)
            if all(not row["path"] or (self.output / row["path"]).is_file() for row in result["segments"]):
                return dict(info, status="processed"), result["segments"]
        alphabet = set(supported_characters(self.tokenizer))
        rows = list(segment_rows(record, doc, alignment, audio, speech, work, self.thresholds, {}, alphabet))
        rows.extend(untranscribed_speech(record, doc, alignment, audio, speech, work, {}))
        for row in rows:
            row["source_sha256"] = digest
            row["audio_sha256"] = ""
            if row["path"]:
                path = work / row["path"]
                row["audio_sha256"] = file_hash(path)
                row["path"] = path.relative_to(self.output).as_posix()
        # Match the CSV representation used in the pilot before migrating decisions.
        rows = [{field: "" if row.get(field) is None else str(row[field])
                 for field in SEGMENT_FIELDS} for row in rows]
        write_json(receipt, {"segments": rows})
        return dict(info, status="processed"), rows


def publish(output, pilot, returned, rows, audit, alphabet):
    unique_segments(rows)
    imported = import_pilot(pilot, returned, rows)
    groups = assign_groups(rows, imported["decisions"])
    snapshot = selection_summary(audit)
    snapshot.update(pilot_decisions=len(imported["decisions"]), pilot_conflicts=len(imported["conflicts"]),
                    pilot_unmigrated=len(imported["unmigrated"]), segments=len(rows),
                    review_audio_seconds=round(sum(float(row["duration"] or 0) for row in rows), 6))
    staging = output / "publication"
    write_csv(staging / "segments.csv", rows, SEGMENT_FIELDS)
    write_csv(staging / "recording_audit.csv", audit, ISSUE_FIELDS)
    write_csv(staging / "problem_recordings.csv",
              [row for row in audit if row["status"] != "processed"], ISSUE_FIELDS)
    write_json(staging / "groups.json", groups)
    write_json(staging / "pilot_reviews.json", imported)
    write_json(staging / "alphabet.json", alphabet)
    write_json(staging / "summary.json", snapshot)
    names = ("segments.csv", "recording_audit.csv", "problem_recordings.csv", "groups.json",
             "pilot_reviews.json", "alphabet.json", "summary.json")
    manifest = {"schema": 1, "model_revision": REVISION,
                "files": {name: file_hash(staging / name) for name in names}}
    revision = fingerprint(manifest)
    release = output / "releases" / revision
    for name in names:
        content = (staging / name).read_bytes()
        target = release / name
        if target.is_file():
            if file_hash(target) != manifest["files"][name]:
                raise ValueError(f"Existing release was modified: {target}")
        else:
            write_atomic(target, lambda temp: temp.write_bytes(content))
    write_json(release / "dataset.json", manifest)
    write_json(output / "latest.json", {"manifest_sha256": revision, **snapshot})
    LOG.info("Published %s: %s", revision, snapshot)
    return revision


def selection_summary(audit):
    statuses = ("processed", "deferred", "error", "pending", "duplicate")
    return {status: {"recordings": sum(row["status"] == status for row in audit),
                     "seconds": round(sum(row["seconds"] for row in audit if row["status"] == status), 6)}
            for status in statuses}


def run(path, output, pilot, returned, vocabulary, device, *, cached_only=False, limit=None):
    if output.resolve().is_relative_to(path.resolve()) or output.resolve().is_relative_to(pilot.resolve()):
        raise ValueError("Use an output directory separate from the source corpus and pilot")
    values = pilot / "thresholds.json"
    thresholds = Thresholds(**read_json(values)) if values.is_file() else Thresholds()
    full = Corpus(path, output, pilot, vocabulary, device, thresholds)
    audit, rows, seen = [], [], set()
    uncached = 0
    records = sorted(full.records, key=lambda row: (
        row["recording_id"] not in PILOT, float(row["duration"] or 0), row["recording_id"]
    ))
    for record in records:
        rid = record["recording_id"]
        entry = {"recording_id": rid, "seconds": float(record["duration"] or 0),
                 "catalogue_documents": "|".join(full.links[rid]), "source_audio": record["audio_path"]}
        try:
            if not record["audio_path"]:
                result, segments = dict(entry, status="deferred", reason="no_audio"), []
            elif record["dialect"] != "iron":
                result, segments = dict(entry, status="deferred", reason="outside_iron_scope"), []
            else:
                source = source_path(path, record["audio_path"])
                digest = audio_key(source)
                entry["source_sha256"] = digest
                cache_name = f"mms-{REVISION}.npz"
                cached = any((directory / "cache" / rid / digest / cache_name).is_file()
                             for directory in (output, pilot))
                if digest in seen:
                    result, segments = dict(entry, status="duplicate", reason="identical_audio_bytes"), []
                else:
                    seen.add(digest)
                    job_cached_only = cached_only or (limit is not None and uncached >= limit)
                    if not cached and not job_cached_only:
                        uncached += 1
                    result, segments = full.process(record, source, digest, cached_only=job_cached_only)
        except Exception as error:
            LOG.exception("Recording failed: %s", rid)
            result, segments = dict(entry, status="error", reason=f"{type(error).__name__}: {error}"), []
        audit.append(result)
        rows.extend(segments)
        write_csv(output / "processing_progress.csv", audit, ISSUE_FIELDS)
        LOG.info("%s: %s %s", rid, result["status"], result.get("reason", ""))
    if not rows:
        raise RuntimeError("No aligned segments are available. See processing_progress.csv.")
    return publish(output, pilot, returned, rows, audit, supported_characters(full.tokenizer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("corpus", "output", "pilot", "pilot-reviews", "vocab"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--limit", type=int, help="Maximum number of uncached recordings in this run")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.pilot_reviews.is_dir():
        parser.error("--pilot-reviews must be an existing directory")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.corpus, args.output, args.pilot, args.pilot_reviews, read_json(args.vocab)["oss"],
        args.device, cached_only=args.cached_only, limit=args.limit)


if __name__ == "__main__":
    main()
