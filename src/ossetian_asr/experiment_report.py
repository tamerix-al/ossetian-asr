"""Compare greedy and beam results with reproducible word alignments."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import corpus_error_counts
from .normalization import normalize_text
from .oral_review import read_csv, read_json, write_csv
from .tracking import D1, E0, E1


def word_edits(reference, hypothesis):
    left = normalize_text(reference).split()
    right = normalize_text(hypothesis).split()
    distances = [list(range(len(right) + 1))]
    for i, expected in enumerate(left, 1):
        distances.append([i])
        for j, actual in enumerate(right, 1):
            distances[i].append(min(distances[i - 1][j - 1] + (expected != actual),
                                    distances[i - 1][j] + 1, distances[i][j - 1] + 1))
    i, j = len(left), len(right)
    while i or j:
        if i and j and distances[i][j] == distances[i - 1][j - 1] + (left[i - 1] != right[j - 1]):
            if left[i - 1] != right[j - 1]:
                yield "substitution", left[i - 1], right[j - 1]
            i, j = i - 1, j - 1
        elif i and distances[i][j] == distances[i - 1][j] + 1:
            yield "deletion", left[i - 1], ""
            i -= 1
        else:
            yield "insertion", "", right[j - 1]
            j -= 1


def aggregate(rows):
    refs, hyps = ([row[key] for row in rows] for key in ("reference", "prediction"))
    words_wrong, words, chars_wrong, chars = corpus_error_counts(refs, hyps)
    edits = Counter(edit for ref, hyp in zip(refs, hyps, strict=True) for edit in word_edits(ref, hyp))
    totals = Counter()
    for (operation, _, _), count in edits.items():
        totals[operation] += count
    if sum(totals.values()) != words_wrong:
        raise RuntimeError("Alignment and corpus WER disagree")
    return {
        "clips": len(rows), "reference_words": words, "reference_characters": chars,
        "wer": words_wrong / words, "cer": chars_wrong / chars,
        **{operation: totals[operation] for operation in ("substitution", "insertion", "deletion")},
    }, edits


def make_report(results, output, *, historical_only=False):
    variants = [("E0", results / E0), ("E1.1", results / E1 / "e1.1"),
                ("E1.2", results / E1 / "e1.2")]
    if historical_only:
        variants.extend((f"D1 {p.name}", p) for p in sorted((results / D1).glob("beam_*")) if p.is_dir())
    else:
        decode = results / "e2_d2"
        selection = read_json(decode / "selection.json")
        if not (decode / "test" / f'{selection["second"]}_d2_transfer' / "metrics.json").is_file():
            raise ValueError("Complete the frozen Test evaluation before compiling the final report")
        variants.extend((p.name, p) for split in ("dev", "test") for p in sorted((decode / split).iterdir())
                        if p.is_dir())
    summary, speakers, errors = [], [], []
    for label, folder in variants:
        for split in ("dev", "test"):
            path = folder / f"{split}_predictions.csv"
            if not path.is_file():
                continue
            rows = read_csv(path)
            stats, edits = aggregate(rows)
            key = {"split": split, "variant": label}
            summary.append({**key, **stats})
            by_speaker = defaultdict(list)
            for row in rows:
                by_speaker[row["client_id"]].append(row)
            for speaker, group in sorted(by_speaker.items()):
                speaker_stats, _ = aggregate(group)
                speakers.append({**key, "client_id": speaker, **speaker_stats})
            for (operation, reference, prediction), count in edits.most_common():
                errors.append({**key, "operation": operation, "reference": reference,
                               "prediction": prediction, "count": count})
    for name, rows in (("summary", summary), ("speakers", speakers), ("word_errors", errors)):
        write_csv(output / f"{name}.csv", rows, list(rows[0]))
    plot(output, summary, speakers)
    lines = ["| Split | Variant | WER | CER | S | I | D |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary:
        lines.append("| {split} | {variant} | {wer:.2%} | {cer:.2%} | {substitution} | {insertion} | {deletion} |".format(**row))
    if not historical_only:
        terms = read_json(results / "e2/run_config.json")["oral_usage_rights"]
        accessed = ".".join(reversed(terms["accessed_on"].split("-")))
        lines.extend(["", f'Источник устного корпуса — «Иронские тексты» проекта «Исследования по осетинской грамматике». '
                      f'Дата обращения {accessed}. [Корпус]({terms["source_url"]}) · '
                      f'[Условия использования]({terms["terms_url"]})'])
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(output, summary, speakers):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for split in sorted({row["split"] for row in summary}):
        rows = [row for row in summary if row["split"] == split]
        labels = [r["variant"] for r in rows]
        figure, axes = plt.subplots(1, 2, figsize=(12, max(4, .44 * len(rows))), layout="constrained")
        for axis, key in zip(axes, ("wer", "cer"), strict=True):
            axis.barh(labels, [100 * r[key] for r in rows], color="#326992")
            axis.invert_yaxis()
            axis.set_xlabel(f"{key.upper()}, %")
        figure.savefig(output / f"{split}_rates.png", dpi=150)
        plt.close(figure)
        figure, axis = plt.subplots(figsize=(8, max(4, .44 * len(rows))), layout="constrained")
        offset = [0.] * len(rows)
        for key, color in zip(("substitution", "insertion", "deletion"), ("#326992", "#cb7a28", "#843b56"), strict=True):
            counts = [100 * r[key] / r["reference_words"] for r in rows]
            axis.barh(labels, counts, left=offset, label=key, color=color)
            offset = [left + width for left, width in zip(offset, counts, strict=True)]
        axis.invert_yaxis()
        axis.set_xlabel("Word errors per 100 reference words")
        axis.legend()
        figure.savefig(output / f"{split}_edits.png", dpi=150)
        plt.close(figure)
        group = [r for r in speakers if r["split"] == split]
        ids = sorted({r["client_id"] for r in group})
        lookup = {(r["variant"], r["client_id"]): 100 * r["wer"] for r in group}
        figure, axis = plt.subplots(figsize=(max(8, .38 * len(ids)), max(4, .44 * len(rows))),
                                    layout="constrained")
        matrix = [[lookup.get((variant, speaker), float("nan")) for speaker in ids] for variant in labels]
        image = axis.imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
        axis.set_xticks(range(len(ids)), [f"S{i}" for i in range(1, len(ids) + 1)], rotation=60)
        axis.set_yticks(range(len(rows)), labels)
        axis.set_xlabel("Speaker index in client_id order")
        figure.colorbar(image, ax=axis, label="WER, %")
        figure.savefig(output / f"{split}_speakers.png", dpi=150)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()
    make_report(args.results, args.output, historical_only=args.historical_only)


if __name__ == "__main__":
    main()
