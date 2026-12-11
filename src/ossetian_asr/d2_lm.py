"""Prepare and train four word-level KenLM models using only CPU."""

import argparse
import bz2
import csv
import os
import subprocess
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from .common_voice import load_common_voice
from .normalization import normalize_text
from .oral_review import file_hash, read_json, write_atomic, write_json
from .tracking import code_version

TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/oss/oss_sentences.tsv.bz2"
ORDERS = (3, 5)
CORPORA = ("cv", "cv_tatoeba")


def clean_sentences(rows, heldout, alphabet, seen):
    kept, ids, counts = [], [], Counter()
    for identifier, original in rows:
        counts["input"] += 1
        sentence = normalize_text(original)
        if sentence in heldout:
            counts["heldout"] += 1
        elif not sentence or set(sentence) - alphabet:
            counts["unsupported_or_empty"] += 1
        elif sentence in seen:
            counts["duplicate"] += 1
        else:
            seen.add(sentence)
            kept.append(sentence)
            ids.append(identifier)
            counts["retained"] += 1
    return kept, ids, dict(counts)


def prepare(archive, tatoeba, output, alphabet):
    splits, _ = load_common_voice(archive)
    heldout = {normalize_text(row["sentence"]) for split in ("dev", "test") for row in splits[split]}
    if {r["path"] for r in splits["train"]} & {
        r["path"] for split in ("dev", "test") for r in splits[split]
    }:
        raise ValueError("Common Voice Train shares clip IDs with Dev/Test")
    cv, _, cv_stats = clean_sentences(
        ((row["path"], row["sentence"]) for row in splits["train"]), heldout, alphabet, set()
    )
    with bz2.open(tatoeba, "rt", encoding="utf-8", newline="") as stream:
        raw = list(csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not raw or any(len(row) < 3 or row[1] != "oss" or not row[0].isdigit() for row in raw):
        raise ValueError("Expected the Tatoeba oss sentence export")
    extra, ids, tatoeba_stats = clean_sentences(
        ((row[0], row[2]) for row in raw), heldout, alphabet, set(cv)
    )
    if not cv or not extra:
        raise ValueError("Both text sources must contribute eligible sentences")
    output.mkdir(parents=True, exist_ok=True)
    stats = {
        "archive_sha256": file_hash(archive), "tatoeba_sha256": file_hash(tatoeba),
        "tatoeba_source": TATOEBA_URL, "tatoeba_license": "CC BY 2.0 FR",
        "cv": cv_stats, "tatoeba": tatoeba_stats, "heldout_unique_sentences": len(heldout),
        "code_sha256": code_version(), "alphabet": sorted(alphabet), "texts": {},
    }
    for name, corpus in zip(CORPORA, (cv, cv + extra), strict=True):
        if set(corpus) & heldout:
            raise ValueError(f"{name}: Dev/Test text leakage")
        target = output / f"{name}.txt"
        write_atomic(target, lambda temp: temp.write_text("\n".join(corpus) + "\n", encoding="utf-8", newline="\n"))
        stats["texts"][name] = {"sentences": len(corpus), "words": sum(len(s.split()) for s in corpus),
                                "heldout_overlap": 0, "sha256": file_hash(target)}
    write_atomic(output / "tatoeba_ids.txt", lambda temp: temp.write_text("\n".join(ids) + "\n", encoding="ascii"))
    write_json(output / "texts.json", stats)
    return stats


def train_models(output, kenlm_bin):
    stats = read_json(output / "texts.json")
    suffix = ".exe" if os.name == "nt" else ""
    binary = kenlm_bin / f"build_binary{suffix}"
    lmplz = kenlm_bin / f"lmplz{suffix}"
    build = {"lmplz_sha256": file_hash(lmplz), "build_binary_sha256": file_hash(binary), "models": {}}
    for name in CORPORA:
        text = output / f"{name}.txt"
        if file_hash(text) != stats["texts"][name]["sha256"]:
            raise ValueError(f"LM text changed: {text}")
        for order in ORDERS:
            identifier = f"{name}_{order}"
            arpa, model = (output / f"{identifier}.{suffix}" for suffix in ("arpa", "binary"))
            options = ["-o", str(order), "--discount_fallback", "-S", "256M"]
            def build_arpa(path):
                with text.open("rb") as source, path.open("wb") as target:
                    subprocess.run([lmplz, *options], stdin=source, stdout=target, check=True)
            write_atomic(arpa, build_arpa)
            write_atomic(model, lambda path: subprocess.run([binary, arpa, path], check=True))
            build["models"][identifier] = {"order": order, "text": name, "options": options,
                                            "sha256": file_hash(model)}
    write_json(output / "models.json", build)


def download_tatoeba(path):
    if path.exists():
        return
    def download(temp):
        with urlopen(TATOEBA_URL, timeout=60) as response:
            payload = response.read()
        bz2.decompress(payload)
        temp.write_bytes(payload)
    write_atomic(path, download)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "tatoeba", "output", "d1-config"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kenlm-bin", type=Path)
    args = parser.parse_args()
    tokens = read_json(args.d1_config)["cache_identity"]["tokens"]
    alphabet = {normalized for token in tokens if len(token) == 1
                if len(normalized := normalize_text(token)) == 1} | {" "}
    download_tatoeba(args.tatoeba)
    stats = prepare(args.archive, args.tatoeba, args.output, alphabet)
    print(stats["texts"])
    if args.kenlm_bin:
        train_models(args.output, args.kenlm_bin)


if __name__ == "__main__":
    main()
