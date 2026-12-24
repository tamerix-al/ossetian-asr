"""Illustrative examples from the four completed final-audio variants; no inference."""

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path

VARIANTS = ("e0_greedy", "e3.3_greedy", "e0_d3_clean", "e3.3_d3_clean")
TITLES = ("E0 Greedy", "E3.3 Greedy", "E0 + KenLM", "E3.3 + KenLM")
CATEGORIES = {
    "all_correct": "Все четыре варианта совпали с заданием",
    "adapter_gain": "Адаптер улучшил Greedy",
    "lm_rescue": "KenLM исправила E3.3 до полного совпадения",
    "lm_regression": "KenLM ухудшила E3.3",
    "remaining_errors": "Ошибки остались после KenLM",
}
NOTICE = ("Иллюстративная подборка по типам результата, а не случайная выборка. "
          "Эталоны — задания для чтения, не проверенные по аудио; это не подтверждённые транскрипции. "
          "WER отдельных фраз не заменяет общую оценку на 144 записях. "
          "Пересечения с обучающими текстами KenLM не исключены.")


def load_examples(evaluation):
    data = {}
    for name in VARIANTS:
        with (Path(evaluation) / name / "new_test_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
            data[name] = list(csv.DictReader(handle))
    signature = lambda rows: [(r["clip_id"], r["client_id"], r["reference"], r["normalized_reference"]) for r in rows]
    first = data[VARIANTS[0]]
    if not first or len({r["clip_id"] for r in first}) != len(first):
        raise ValueError("Empty predictions or duplicate clip IDs")
    if any(signature(rows) != signature(first) for rows in data.values()):
        raise ValueError("Examples must use identical clip order, speakers and references")
    return [{"clip_id": r["clip_id"], "group": r.get("group", "unspecified"),
             "cohort": r.get("cohort", "unspecified"), "reference": r["reference"],
             "normalized_reference": r["normalized_reference"],
             "reference_status": r.get("reference_status", "unspecified"),
             "variants": {name: {"prediction": data[name][i]["prediction"],
                                 "wer": float(data[name][i]["wer"])} for name in VARIANTS}}
            for i, r in enumerate(first)]


def select_examples(rows, count=10):
    if not 1 <= count <= 30:
        raise ValueError("Example count must be between 1 and 30")
    def rate(row, name):
        return row["variants"][name]["wer"]
    buckets = {
        "all_correct": lambda r: all(rate(r, name) == 0 for name in VARIANTS),
        "adapter_gain": lambda r: rate(r, "e3.3_greedy") < rate(r, "e0_greedy"),
        "lm_rescue": lambda r: rate(r, "e3.3_greedy") > 0 and rate(r, "e3.3_d3_clean") == 0,
        "lm_regression": lambda r: rate(r, "e3.3_d3_clean") > rate(r, "e3.3_greedy"),
        "remaining_errors": lambda r: rate(r, "e3.3_d3_clean") > 0,
    }
    def score(row, category):
        words = len(row["normalized_reference"].split())
        if category == "adapter_gain":
            return (rate(row, "e0_greedy") - rate(row, "e3.3_greedy")) * words
        if category == "lm_rescue":
            return rate(row, "e3.3_greedy") * words
        if category == "lm_regression":
            return (rate(row, "e3.3_d3_clean") - rate(row, "e3.3_greedy")) * words
        return rate(row, "e3.3_d3_clean") * words if category == "remaining_errors" else words
    selected, used, groups = [], set(), Counter()
    while len(selected) < min(count, len(rows)):
        progressed = False
        for category, predicate in buckets.items():
            candidates = [r for r in rows if r["normalized_reference"] not in used and predicate(r)
                          and len(r["normalized_reference"].split()) >= 3]
            if not candidates:
                continue
            row = min(candidates, key=lambda r: (groups[r["group"]], -score(r, category), r["clip_id"]))
            selected.append({**row, "category": category})
            used.add(row["normalized_reference"])
            groups[row["group"]] += 1
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            break
    return selected


def render_html(selected):
    escape = html.escape
    blocks = []
    for index, row in enumerate(selected, 1):
        predictions = "".join("<tr><th>" + title + "</th><td>" + escape(row["variants"][name]["prediction"])
                              + f'</td><td>{100 * row["variants"][name]["wer"]:.1f}%</td></tr>'
                              for name, title in zip(VARIANTS, TITLES, strict=True))
        blocks.append(f'<section><h2>{index}. {escape(CATEGORIES[row["category"]])}</h2>'
                      f'<p>Набор: {escape(row["group"])} · {escape(row["cohort"])}</p>'
                      f'<p><b>Задание для чтения:</b> {escape(row["reference"])}</p>'
                      '<table><tr><th>Система</th><th>Распознавание</th><th>WER</th></tr>'
                      + predictions + '</table></section>')
    return ('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Примеры ASR</title>'
            '<style>body{font:17px sans-serif;max-width:1100px;margin:32px auto;padding:16px}'
            'table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:9px;text-align:left}'
            'section{margin:32px 0;break-inside:avoid}h2{font-size:20px}</style>'
            '<h1>E0 / E3.3: примеры с KenLM и без неё</h1><p>' + escape(NOTICE) + '</p>'
            + ''.join(blocks) + '</html>')


def export(evaluation, output, count=10):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    selected = select_examples(load_examples(evaluation), count)
    (output / "examples.html").write_text(render_html(selected), encoding="utf-8")
    (output / "examples.json").write_text(json.dumps({"notice": NOTICE, "examples": selected},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "examples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["clip_id", "category", "group", "cohort", "reference_status", "reference"]
        fields += [key for name in VARIANTS for key in (name, name + "_wer")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in selected:
            flat = {key: row[key] for key in fields[:6]}
            for name in VARIANTS:
                flat[name] = row["variants"][name]["prediction"]
                flat[name + "_wer"] = row["variants"][name]["wer"]
            writer.writerow(flat)
    print(f"Saved {len(selected)} illustrative examples: {output}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    export(args.evaluation, args.output, args.count)


if __name__ == "__main__":
    main()
