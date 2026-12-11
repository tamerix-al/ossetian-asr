"""Check corpus audio/document pairings using existing MMS emissions."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from .normalization import normalize_text
from .oral_pilot import REVISION, audio_key, load_csv, source_path

GRAM_SIZE = 10
FIELDS = ("recording_id", "catalogue_document_id", "status", "catalogue_matches",
          "best_document_id", "best_matches", "runner_up_matches", "audio_ngrams")


def ngrams(text):
    text = normalize_text(text).replace(" ", "")
    return {text[i:i + GRAM_SIZE] for i in range(len(text) - GRAM_SIZE + 1)}


def decode_cache(path, vocabulary):
    with np.load(path, allow_pickle=False) as cache:
        frames = cache["probabilities"]
        if frames.ndim != 2 or frames.shape[1] != len(vocabulary):
            raise ValueError(f"MMS cache and vocabulary do not match: {path}")
        return "".join(
            vocabulary[int(token)] for token, _ in groupby(frames.argmax(axis=1))
            if len(vocabulary[int(token)]) == 1 and vocabulary[int(token)] != "|"
        )


def audit(corpus, pilot_cache, vocabulary):
    documents = {
        row["document_id"]: ngrams(
            source_path(corpus, row["transcript_path"]).read_text(encoding="utf-8")
        )
        for row in load_csv(corpus / "documents.csv") if row["transcript_path"]
    }
    links = {}
    for link in load_csv(corpus / "recording_documents.csv"):
        links.setdefault(link["recording_id"], []).append(link["document_id"])
    for record in load_csv(corpus / "metadata.csv"):
        recording_id = record["recording_id"]
        associated = links.get(recording_id, [])
        row = dict(recording_id=recording_id, catalogue_document_id="|".join(associated))
        if not record["audio_path"]:
            yield dict(row, status="no_audio")
            continue
        if not (pilot_cache / recording_id).is_dir():
            yield dict(row, status="no_cached_mms")
            continue
        audio = source_path(corpus, record["audio_path"])
        cache = pilot_cache / recording_id / audio_key(audio) / f"mms-{REVISION}.npz"
        if not cache.is_file():
            yield dict(row, status="no_cached_mms")
            continue
        observed = ngrams(decode_cache(cache, vocabulary))
        hits = {doc: len(observed & reference) for doc, reference in documents.items()}
        ranking = sorted(hits, key=lambda doc: (-hits[doc], doc))
        if not ranking:
            yield dict(row, status="no_reference_text")
            continue
        best = ranking[0]
        runner_up = hits[ranking[1]] if len(ranking) > 1 else 0
        linked_matches = max((hits.get(doc, 0) for doc in associated), default=0)
        if hits[best] < 20 or hits[best] < 2 * runner_up:
            status = "inconclusive"
        elif best not in associated:
            status = "check_alternative_document"
        else:
            status = "supports_catalogue_pair"
        yield dict(row, status=status, catalogue_matches=linked_matches, best_document_id=best,
                   best_matches=hits[best], runner_up_matches=runner_up, audio_ngrams=len(observed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/oral_corpus"))
    parser.add_argument("--pilot-cache", type=Path, default=Path("data/oral_asr_pilot/cache"))
    parser.add_argument("--vocab", type=Path, required=True, help="Local MMS vocab.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))["oss"]
    vocabulary = {index: token for token, index in vocab.items()}
    rows = list(audit(args.corpus, args.pilot_cache, vocabulary))
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
