"""Audit, clean and evaluate D3 without changing the existing experiment."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from ..common_voice import load_common_voice
from ..d2_decode import BEAM_OPTIONS, beam_rows, lm_inputs, save_variant
from ..finetune import ADAPTER_FILE
from ..metrics import corpus_error_counts
from ..normalization import normalize_text
from ..oral_review import file_hash, fingerprint, read_csv, read_json, write_atomic, write_csv, write_json
from ..tracking import tracking_client

BASE = "d3_5"
CLEAN = "d3_clean_5"
SETTING = {"width": 50, "alpha": .6, "beta": 1.}
SHORT_COMMON = {"дӕ бон хорз", "кӕм ис кӕм"}
SPLITS = ("dev", "test")


def source_paths(root):
    results = root / "results"
    archive = root / "data/1789491007526-cv-corpus-27.0-2026-09-11-os.tar.gz"
    return results, archive


def new_automaton(entries):
    import ahocorasick

    tree = ahocorasick.Automaton()
    for key, value in entries.items():
        tree.add_word(key, value)
    if entries:
        tree.make_automaton()
    return tree


class Scanner:
    def __init__(self, references):
        self.exact = new_automaton({f" {text} ": text for text in references})
        self.max_ref = max(map(len, references))
        self.fragments = defaultdict(set)
        anchors = defaultdict(list)
        for text in references:
            terms = text.split()
            for start in range(len(terms)):
                for end in range(start + 5, len(terms) + 1):
                    if end - start < len(terms):
                        self.fragments[" ".join(terms[start:end])].add(text)
            n = len(text)
            if n < 10 or len(terms) < 3 or text in SHORT_COMMON:
                continue
            nested = n >= 24 and len(terms) >= 4
            size, parts = (7 if n >= 24 else 4 if n < 18 else 6), n // 9 + 1
            size = min(size, n // parts)
            # At most floor(n/9) edits can qualify. One of these disjoint
            # anchors must survive exactly, even when the candidate is longer.
            for i in range(parts):
                offset = i * n // parts
                anchor = text[offset:offset + size]
                anchors[anchor].append((text, offset, len(anchor), nested))
        self.approx = new_automaton(anchors)

    def near(self, line):
        from rapidfuzz.distance import Levenshtein

        n = len(line)
        full_seen, tried, full, nested = set(), set(), {}, {}
        starts = ends = None
        for stop, anchors in self.approx.iter(line):
            for ref, offset, size, allow_nested in anchors:
                m = len(ref)
                k = m // 9
                if ref not in full_seen:
                    full_seen.add(ref)
                    limit = max(m, n) // 10
                    if abs(n - m) <= limit:
                        distance = Levenshtein.distance(ref, line, score_cutoff=limit)
                        if 0 < distance <= limit:
                            full[ref] = (line, distance)
                if not allow_nested or n < m - k or ref in full or ref in nested:
                    continue
                if starts is None:
                    starts = [0] + [match.end() for match in re.finditer(" ", line)]
                    ends = [i - 1 for i in starts[1:]] + [n]
                anchor_start = stop + 1 - size
                low = bisect_left(starts, anchor_start - offset - k)
                high = bisect_right(starts, min(anchor_start, anchor_start - offset + k))
                for i in range(low, high):
                    start = starts[i]
                    left = bisect_left(ends, max(stop + 1, start + m - k), i + 3)
                    right = bisect_right(ends, start + m + k, left)
                    for end in ends[left:right]:
                        if (not start and end == n) or (ref, start, end) in tried:
                            continue
                        tried.add((ref, start, end))
                        limit = max(m, end - start) // 10
                        candidate = line[start:end]
                        distance = Levenshtein.distance(ref, candidate, score_cutoff=limit)
                        if 0 < distance <= limit:
                            nested[ref] = (candidate, distance)
                            break
                    if ref in nested:
                        break
        return full, {k: v for k, v in nested.items() if k not in full}

    def scan(self, lines):
        events = []
        tails = []
        for number, line in lines:
            previous = " " + " ".join(text for _, text in tails) + " " if tails else " "
            for end, ref in self.exact.iter(previous + line + " "):
                if end <= len(previous) or ref in SHORT_COMMON:
                    continue
                start = end - len(ref)
                if start < len(previous) and len(ref.split()) >= 3:
                    char = len(previous)
                    span = [number]
                    for row, text in reversed(tails):
                        char -= len(text) + 1
                        span.insert(0, row)
                        if start >= char:
                            break
                    events.append(("boundary", span, ref, ref, 0))
                elif start >= len(previous) and (line == ref or len(ref.split()) >= 4):
                    events.append(("exact" if line == ref else "embedded_exact", [number], ref, ref, 0))
            for ref in sorted(self.fragments.get(line, ())):
                events.append(("long_fragment", [number], ref, line, 0))
            for kind, matches in zip(("near_whole", "near_embedded"), self.near(line), strict=True):
                for ref, (candidate, distance) in sorted(matches.items()):
                    events.append((kind, [number], ref, candidate, distance))
            tails.append((number, line))
            while len(tails) > 1 and sum(len(text) + 1 for _, text in tails[1:]) >= self.max_ref:
                tails.pop(0)
        return events


def prepare(root, output):
    results, archive = source_paths(root)
    original = results / "d3_lm/d3.txt"
    manifest = read_json(original.with_name("texts.json"))
    signature = file_hash(original), file_hash(archive)
    if signature != (manifest["texts"]["d3"]["sha256"], manifest["archive_sha256"]):
        raise ValueError("Original corpus or archive differs from the D3 manifest")
    audit_path = output / "texts.json"
    clean = output / "d3_clean.txt"
    if audit_path.is_file():
        audit = read_json(audit_path)
        if (audit["original_sha256"], audit["archive_sha256"]) != signature or (
            audit["texts"]["d3_clean"]["sha256"] != file_hash(clean)
        ):
            raise ValueError("Existing cleaned corpus has different inputs")
        return audit
    metadata, _ = load_common_voice(archive)
    references = defaultdict(list)
    for split in SPLITS:
        for row in metadata[split]:
            references[normalize_text(row["sentence"])].append((split, row["path"]))
    scanner = Scanner(references)
    with original.open(encoding="utf-8") as stream:
        lines = [(i, line.rstrip("\n")) for i, line in enumerate(stream, 1)]
    start_count, start_words = len(lines), sum(len(line.split()) for _, line in lines)
    all_events, passes = [], []
    reasons = defaultdict(set)
    removed_words = 0
    while True:
        events = scanner.scan(lines)
        passes.append({"lines_scanned": len(lines), "matches": len(events),
                       "reasons": dict(Counter(kind for kind, *_ in events))})
        print(f"Audit pass {len(passes)}: {passes[-1]}", flush=True)
        if not events:
            break
        remove = set()
        for kind, numbers, ref, candidate, distance in events:
            reasons[kind].update(numbers)
            remove.update(numbers)
            all_events.append({"reason": kind, "source_lines": numbers, "reference": ref,
                               "candidate": candidate, "char_edits": distance,
                               "clips": references[ref], "pass": len(passes)})
        removed_words += sum(len(line.split()) for n, line in lines if n in remove)
        lines = [(n, line) for n, line in lines if n not in remove]
    def save(path):
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.writelines(line + "\n" for _, line in lines)

    write_atomic(clean, save)
    write_json(output / "removed_matches.json", all_events)
    affected = {s: sorted({clip for event in all_events for split, clip in event["clips"] if split == s}) for s in SPLITS}
    write_json(output / "affected_clips.json", affected)
    audit = {"original_sha256": signature[0], "archive_sha256": signature[1],
             "original_lines": start_count, "original_words": start_words,
             "removed_lines": start_count - len(lines), "removed_words": removed_words,
             "removed_lines_by_reason_nonexclusive": {k: len(v) for k, v in reasons.items()},
             "affected_clips": {k: len(v) for k, v in affected.items()}, "passes": passes,
             "ordinary_short_references_preserved": sorted(SHORT_COMMON),
             "texts": {"d3_clean": {"sha256": file_hash(clean), "sentences": len(lines),
                                    "words": start_words - removed_words, "heldout_overlap": 0}}}
    write_json(audit_path, audit)
    return audit


def verify(root, output):
    _, archive = source_paths(root)
    audit = read_json(output / "texts.json")
    text = output / "d3_clean.txt"
    checksum = file_hash(text)
    if file_hash(archive) != audit["archive_sha256"] or checksum != audit["texts"]["d3_clean"]["sha256"]:
        raise ValueError("Saved clean corpus or audit archive changed")
    metadata, _ = load_common_voice(archive)
    refs = {normalize_text(row["sentence"]) for split in SPLITS for row in metadata[split]}
    scanner = Scanner(refs)
    with text.open(encoding="utf-8") as stream:
        lines = [(i, line.rstrip("\n")) for i, line in enumerate(stream, 1)]
    events = scanner.scan(lines)
    report = {"sha256": checksum, "archive_sha256": audit["archive_sha256"], "lines": len(lines),
              "words": sum(len(line.split()) for _, line in lines), "actionable_matches": len(events),
              "by_reason": dict(Counter(kind for kind, *_ in events)),
              "short_common_exemptions": sorted(SHORT_COMMON)}
    write_json(output / "reaudit.json", report)
    if events:
        raise ValueError("The saved clean corpus still has actionable matches")
    return report


def train(output, kenlm_bin, scratch):
    text = output / "d3_clean.txt"
    audit = read_json(output / "texts.json")
    checksum = file_hash(text)
    if audit["texts"]["d3_clean"]["sha256"] != checksum or audit["passes"][-1]["matches"]:
        raise ValueError("Clean corpus has not passed the audit")
    suffix = ".exe" if os.name == "nt" else ""
    lmplz, binary = (kenlm_bin / (name + suffix) for name in ("lmplz", "build_binary"))
    target, manifest = output / f"{CLEAN}.binary", output / "models.json"
    options = ["-o", "5", "--discount_fallback", "-S", "512M"]
    tools = {"lmplz_sha256": file_hash(lmplz), "build_binary_sha256": file_hash(binary)}
    info = {"order": 5, "text": "d3_clean", "options": options, "tools": tools}
    if manifest.is_file():
        saved = read_json(manifest)
        if saved["text_sha256"] == checksum and saved["models"][CLEAN]["sha256"] == file_hash(target):
            return saved
        raise ValueError("Existing clean KenLM is incompatible with the corpus")
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        arpa = Path(work) / "clean.arpa"
        with text.open("rb") as source, arpa.open("wb") as stream:
            subprocess.run([lmplz, *options, "-T", work], stdin=source, stdout=stream, check=True)
        write_atomic(target, lambda tmp: subprocess.run([binary, arpa, tmp], check=True))
    result = {"text_sha256": checksum, "models": {CLEAN: {**info, "sha256": file_hash(target)}}}
    write_json(manifest, result)
    return result


def saved_logits(results, split, metadata, run_config, selection, original_config):
    import numpy as np

    cache_path = results / "d1/cache" / original_config["cache"].split("/")[-1]
    expected_hash = (selection["inputs"]["dev_logits_sha256"] if split == "dev"
                     else original_config["test_logits_sha256"])
    if file_hash(cache_path) != expected_hash:
        raise ValueError(f"{split} logits differ from the frozen baseline")
    processor = results / "e3_final/processor"
    encoder = read_json(processor / "vocab.json")[run_config["adapter"]]
    config = read_json(processor / "tokenizer_config.json")

    def content(token):
        return token["content"] if isinstance(token, dict) else token

    unknown = content(config["unk_token"])
    tokenizer = SimpleNamespace(encoder=encoder, unk_token=unknown, unk_token_id=encoder[unknown],
                                word_delimiter_token=config["word_delimiter_token"])
    with np.load(cache_path, allow_pickle=False) as data:
        raw = data["identity"].item()
        identity = json.loads(raw)
        expected = selection["inputs"]["dev_cache_identity"]
        if (hashlib.sha256(raw.encode()).hexdigest() != cache_path.stem
                or any(identity[k] != expected[k] for k in expected if k != "clip_ids")
                or identity["clip_ids"] != [row["path"] for row in metadata]
                or identity["tokens"] != sorted(encoder, key=encoder.get)
                or identity["blank_id"] != encoder[content(config["pad_token"])]):
            raise ValueError(f"Invalid {split} cache identity")
        logits = [data[f"clip_{i:03d}"] for i in range(len(metadata))]
        durations = data["durations"].tolist()
    if len(durations) != len(metadata) or not np.isfinite(durations).all() or min(durations) <= 0:
        raise ValueError("Invalid cached durations")
    if any(item.dtype != np.float32 or item.ndim != 2 or not item.size
           or item.shape[1] != len(encoder) or not np.isfinite(item).all() for item in logits):
        raise ValueError("Invalid cached logits")
    return metadata, logits, durations, SimpleNamespace(tokenizer=tokenizer), cache_path, identity


def counts(rows):
    errors, words, char_errors, chars = corpus_error_counts(
        (row["reference"] for row in rows), (row["prediction"] for row in rows))
    return {"clips": len(rows), "word_errors": errors, "words": words,
            "char_errors": char_errors, "chars": chars,
            "wer": errors / words if words else None, "cer": char_errors / chars if chars else None}


def evaluate(root, output):
    results, archive = source_paths(root)
    original = results / "e3_final"
    frozen_path = original / "selection.json"
    frozen = read_json(frozen_path)
    config = read_json(results / "e3.3/run_config.json")
    checkpoint = file_hash(results / "e3.3/best_checkpoint" / ADAPTER_FILE)
    audit = read_json(output / "texts.json")
    clean_models = read_json(output / "models.json")
    if (frozen["selected"] != BASE or frozen["setting"] != {"lm": BASE, **SETTING}
            or frozen["inputs"]["beam_options"] != BEAM_OPTIONS
            or checkpoint != frozen["inputs"]["checkpoint_sha256"]
            or config["experiment"] != "e3.3"
            or file_hash(archive) != audit["archive_sha256"]
            or audit["archive_sha256"] != frozen["inputs"]["archive_sha256"]
            or audit["texts"]["d3_clean"]["sha256"] != clean_models["text_sha256"]):
        raise ValueError("Clean comparison requires the audited corpus and frozen E3.3 D3 setting")
    model_info = clean_models["models"][CLEAN]
    if model_info["order"] != 5:
        raise ValueError("Expected the clean 5-gram model")
    events = read_json(output / "removed_matches.json")
    affected = {s: {clip for event in events if event["pass"] == 1
                    for split, clip in event["clips"] if split == s} for s in SPLITS}
    write_json(output / "affected_clips.json", {s: sorted(affected[s]) for s in SPLITS})
    metadata, _ = load_common_voice(archive)
    prepared = lm_inputs(output, CLEAN)
    setting = {"lm": CLEAN, **SETTING}
    summary = []
    comparison = {"acoustic_checkpoint_sha256": checkpoint, "fixed_setting": SETTING,
                  "original_selection_sha256": file_hash(frozen_path),
                  "original_predictions_sha256": {}, "clean_model_sha256": model_info["sha256"],
                  "decoder_versions": {name: version(name) for name in frozen["inputs"]["decoder"]},
                  "affected_definition": "clips matched by actionable removals on the first scan"}
    for split in SPLITS:
        directory = original / split / BASE
        original_config = read_json(directory / "run_config.json")
        base_csv = directory / f"{split}_predictions.csv"
        baseline = read_csv(base_csv)
        if (original_config["checkpoint_sha256"] != checkpoint or original_config["setting"] != {"lm": BASE, **SETTING}
                or original_config["kenlm_sha256"] != frozen["inputs"]["language_models"][BASE]["kenlm_sha256"]):
            raise ValueError(f"Baseline {split} predictions use different settings")
        if split == "test" and original_config["dev_selection_sha256"] != comparison["original_selection_sha256"]:
            raise ValueError("Baseline Test did not use the frozen Dev setting")
        comparison["original_predictions_sha256"][split] = file_hash(base_csv)
        cache = saved_logits(results, split, metadata[split], config, frozen, original_config)
        if [(x["clip_id"], x["reference"]) for x in baseline] != [
            (x["path"], x["sentence"]) for x in metadata[split]
        ]:
            raise ValueError(f"Baseline {split} predictions are not aligned with the archive")
        metric_keys = {"word_errors": "word_errors", "words": "reference_words",
                       "char_errors": "character_errors", "chars": "reference_characters"}
        observed, stored = counts(baseline), read_json(directory / "metrics.json")[split]
        if any(observed[key] != stored[name] for key, name in metric_keys.items()):
            raise ValueError(f"Baseline {split} metrics differ from individual predictions")
        variant = output / split / CLEAN
        provenance = {"kenlm_sha256": model_info["sha256"], "lm_text_sha256": clean_models["text_sha256"],
                      "logits_sha256": file_hash(cache[-2]), "baseline_predictions_sha256": file_hash(base_csv),
                      "decoder_versions": comparison["decoder_versions"]}
        complete = variant / "complete.json"
        if complete.is_file() and read_json(complete) == provenance:
            clean_rows = read_csv(variant / f"{split}_predictions.csv")
        else:
            print(f"Decoding {split} on CPU with fixed settings.", flush=True)
            clean_rows = beam_rows(cache, setting, output, prepared_lm=prepared)
            save_variant(output, split, CLEAN, clean_rows, setting, cache, provenance, "e3.3")
            write_json(complete, provenance)
        if [(x["clip_id"], x["reference"]) for x in clean_rows] != [
            (x["clip_id"], x["reference"]) for x in baseline
        ]:
            raise ValueError(f"Clean and baseline {split} predictions are not aligned")
        cases = {"all": {x["clip_id"] for x in baseline}, "affected": affected[split],
                 "unaffected": {x["clip_id"] for x in baseline} - affected[split]}
        for label, rows in ((BASE, baseline), (CLEAN, clean_rows)):
            for group, ids in cases.items():
                summary.append({"split": split, "variant": label, "group": group,
                                **counts([row for row in rows if row["clip_id"] in ids])})
        write_csv(output / f"{split}_paired.csv", [
            {"clip_id": old["clip_id"], "affected": old["clip_id"] in affected[split],
             "reference": old["reference"], "d3": old["prediction"], "d3_clean": new["prediction"]}
            for old, new in zip(baseline, clean_rows, strict=True)
        ], ("clip_id", "affected", "reference", "d3", "d3_clean"))
    write_csv(output / "comparison.csv", summary, list(summary[0]))
    write_json(output / "comparison.json", {**comparison, "metrics": summary})
    return summary


def log(root, output, artifact_root_uri=None):
    from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository

    results, _ = source_paths(root)
    metrics = read_json(output / "comparison.json")
    audit = read_json(output / "texts.json")
    identity = fingerprint([metrics, audit])
    with tracking_client(results / "mlflow/tracking.db") as client:
        name = "Ossetian ASR D3-clean"
        experiment = client.get_experiment_by_name(name)
        artifact_root = results / "mlflow/artifacts/d3_clean"
        uri = artifact_root_uri or artifact_root.as_uri()
        if experiment and experiment.artifact_location != uri:
            raise ValueError("Existing experiment has a different MLflow artifact location")
        exp_id = experiment.experiment_id if experiment else client.create_experiment(name, artifact_location=uri)
        existing = client.search_runs([exp_id], f"tags.source_digest = '{identity}' AND attributes.status = 'FINISHED'")
        if existing:
            return existing[0].info.run_id
        run = client.create_run(exp_id, tags={"source_digest": identity, "mlflow.runName": "D3 vs D3-clean (E3.3)"})
        rid = run.info.run_id
        # A Windows Drive mount writes to the same folder referenced by the Colab URI.
        repository = LocalArtifactRepository((artifact_root / rid / "artifacts").as_uri())
        for key, value in {"acoustic": "e3.3", "kenlm_order": 5, **SETTING}.items():
            client.log_param(rid, key, value)
        for key in ("removed_lines", "removed_words"):
            client.log_metric(rid, f"corpus.{key}", audit[key])
        for row in metrics["metrics"]:
            for kind in ("wer", "cer", "clips"):
                if row[kind] is not None:
                    client.log_metric(rid, ".".join([row["split"], row["variant"], row["group"], kind]), row[kind])
        for file in ("texts.json", "removed_matches.json", "affected_clips.json", "models.json",
                     "comparison.csv", "comparison.json", "dev_paired.csv", "test_paired.csv",
                     "reaudit.json", "baseline_replay.json", "report.md"):
            if not (output / file).is_file():
                continue
            repository.log_artifact(str(output / file))
        for split in SPLITS:
            repository.log_artifacts(str(output / split / CLEAN), f"{split}/{CLEAN}")
        client.set_terminated(rid)
        return rid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "verify", "train", "evaluate", "mlflow"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kenlm-bin", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--artifact-root-uri")
    args = parser.parse_args()
    output = args.output or args.root / "results/d3_clean"
    if args.stage == "prepare":
        result = prepare(args.root, output)
    elif args.stage == "verify":
        result = verify(args.root, output)
    elif args.stage == "train":
        if args.kenlm_bin is None:
            parser.error("--kenlm-bin is required for training")
        result = train(output, args.kenlm_bin, args.scratch)
    elif args.stage == "evaluate":
        result = evaluate(args.root, output)
    else:
        result = log(args.root, output, args.artifact_root_uri)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
