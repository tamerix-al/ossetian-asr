"""Versioned review assignments, decisions and exports for the full oral corpus."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

LANGUAGES = ("Ossetian", "Mixed", "Russian")
STATUSES = ("accepted", "rejected", "needs_review")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, lambda temp: temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def write_csv(path, rows, fields):
    def save(temp):
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)

    write_atomic(path, save)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_segments(rows):
    indexed = {row["segment_id"]: row for row in rows}
    if len(indexed) != len(rows) or "" in indexed:
        raise ValueError("Повторяющиеся или пустые segment_id.")
    return indexed


def check_decision(edit, row):
    if not isinstance(edit, dict) or edit.get("status") not in STATUSES:
        raise ValueError(f'Некорректное решение для {row["segment_id"]}.')
    text = edit.get("text")
    language = edit.get("language", "Ossetian")
    if not isinstance(text, str) or language not in LANGUAGES:
        raise ValueError(f'Некорректный текст или язык для {row["segment_id"]}.')
    if edit["status"] == "accepted" and not (row["path"] and text.strip()):
        raise ValueError("Для принятия нужны аудио и непустой текст.")
    return {"text": text, "status": edit["status"], "language": language}


def legacy_revision(rows):
    identity = sorted((row["segment_id"], row["path"], row["original_text"]) for row in rows)
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


def legacy_groups(rows, count, previous=()):
    older = {row["segment_id"]: i % count
             for i, row in enumerate(sorted(previous, key=lambda row: row["segment_id"]))}
    groups = [[] for _ in range(count)]
    unassigned = []
    for row in sorted(rows, key=lambda row: row["segment_id"]):
        sid = row["segment_id"]
        if sid in older:
            groups[older[sid]].append(sid)
        else:
            unassigned.append(sid)
    for sid in unassigned:
        min(groups, key=len).append(sid)
    return groups


def import_pilot(pilot, returned, rows):
    old = read_csv(pilot / "segments.csv")
    old_by_id = unique_segments(old)
    archived = pilot / "segments_before_zangieva_correction.csv"
    previous = read_csv(archived) if archived.is_file() else []
    versions = {legacy_revision(old): (old, previous)}
    if previous:
        versions[legacy_revision(previous)] = (previous, [])
    current = unique_segments(rows)
    unchanged = set()
    fields = ("recording_id", "document_id", "unit_ids", "original_text", "start", "end")
    for sid, row in current.items():
        prior = old_by_id.get(sid)
        if not prior or any(row[field] != prior[field] for field in fields):
            continue
        if prior["path"]:
            prior_audio = pilot / prior["path"]
            if not prior_audio.is_file() or file_hash(prior_audio) != row["audio_sha256"]:
                continue
        elif row["path"]:
            continue
        unchanged.add(sid)

    proposals = defaultdict(dict)
    skipped = []

    def propose(reviewer, sid, edit):
        if sid not in unchanged:
            skipped.append({"reviewer": reviewer, "segment_id": sid})
            return
        candidates = proposals[sid]
        checked = check_decision(edit, current[sid])
        if reviewer in candidates and candidates[reviewer] != checked:
            raise ValueError(f"Два разных решения {reviewer} для {sid}.")
        candidates[reviewer] = checked

    journal = pilot / "review_edits.json"
    if journal.is_file():
        for sid, edit in read_json(journal).items():
            propose("pilot-journal", sid, edit)
    seen = set()
    for path in sorted(returned.glob("*.json")):
        payload = read_json(path)
        reviewer = payload["reviewer_id"]
        revision = payload["manifest_sha256"]
        count, number = payload["batch_count"], payload["batch_number"]
        identity = (reviewer, revision)
        if identity in seen or revision not in versions or not 1 <= number <= count:
            raise ValueError(f"Неизвестная версия или повторный файл пилота: {path.name}")
        seen.add(identity)
        manifest, prior = versions[revision]
        version_rows = unique_segments(manifest)
        allowed = set(legacy_groups(manifest, count, prior)[number - 1])
        for sid, edit in payload["decisions"].items():
            if sid not in allowed:
                raise ValueError(f"Сегмент {sid} вне группы {reviewer}: {path.name}")
            if sid in unchanged and any(
                version_rows[sid][field] != old_by_id[sid][field] for field in (*fields, "path")
            ):
                skipped.append({"reviewer": reviewer, "segment_id": sid})
                continue
            propose(f"{reviewer}@{revision[:12]}", sid, edit)
    edits, conflicts = {}, {}
    for sid, choices in proposals.items():
        values = list(choices.values())
        if all(value == values[0] for value in values):
            edits[sid] = values[0]
        else:
            conflicts[sid] = choices
    return {"decisions": edits, "conflicts": conflicts, "unmigrated": skipped}


def assign_groups(rows, imported):
    pending = sorted(
        (row for row in rows if row["path"] and imported.get(row["segment_id"], {}).get("status")
         not in {"accepted", "rejected"}),
        key=lambda row: (row["recording_id"], float(row["start"]), row["segment_id"]),
    )
    cumulative = [0.0]
    for row in pending:
        cumulative.append(cumulative[-1] + float(row["duration"]))
    target = cumulative[-1] / 4
    cuts = [0]
    for number in range(1, 4):
        start = cuts[-1]
        remaining = 4 - number
        if len(pending) >= 4:
            candidates = range(start + 1, len(pending) - remaining + 1)
        else:
            candidates = range(start, len(pending) + 1)
        goal = target * number

        def rank(index):
            within_recording = (0 < index < len(pending)
                                and pending[index - 1]["recording_id"] == pending[index]["recording_id"])
            return (abs(cumulative[index] - goal) + within_recording * target * 0.025, index)

        cuts.append(min(candidates, key=rank))
    cuts.append(len(pending))
    return [
        {"number": i, "reviewer_id": f"reviewer-{i}",
         "segment_ids": [row["segment_id"] for row in pending[start:end]],
         "seconds": round(cumulative[end] - cumulative[start], 6)}
        for i, (start, end) in enumerate(zip(cuts, cuts[1:]), 1)
    ]


def load_release(root, revision):
    if not re.fullmatch(r"[a-f0-9]{64}", revision):
        raise ValueError("Укажите SHA-256 опубликованной версии корпуса.")
    release = root / "releases" / revision
    manifest = read_json(release / "dataset.json")
    expected = manifest["files"]
    if fingerprint(manifest) != revision or any(
        file_hash(release / name) != checksum for name, checksum in expected.items()
    ):
        raise ValueError("Файлы версии корпуса изменились после публикации.")
    rows = unique_segments(read_csv(release / "segments.csv"))
    groups = read_json(release / "groups.json")
    imported = read_json(release / "pilot_reviews.json")
    return release, rows, groups, imported


def reviewer_identity(revision, group):
    return {"manifest_sha256": revision, "group_number": group["number"],
            "reviewer_id": group["reviewer_id"], "group_sha256": fingerprint(group)}


def review_file(directory, identity):
    return directory / f'{identity["reviewer_id"]}-{identity["manifest_sha256"][:12]}.json'


def read_review(path, identity, group, rows):
    if not path.is_file():
        return {}
    payload = read_json(path)
    if any(payload.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Файл относится к другой версии/группе: {path.name}")
    decisions = payload["decisions"]
    if not isinstance(decisions, dict) or set(decisions) - set(group["segment_ids"]):
        raise ValueError(f"Решение за пределами группы: {path.name}")
    return {sid: check_decision(edit, rows[sid]) for sid, edit in decisions.items()}


def save_review(path, identity, group, rows, sid, decision, prior):
    if sid not in group["segment_ids"]:
        raise ValueError("Сегмент вне группы.")
    decisions = read_review(path, identity, group, rows)
    edit = check_decision(decision, rows[sid])
    if decisions.get(sid) not in (prior, edit):
        raise ValueError("Решение изменилось в другом сеансе. Загрузите группу заново.")
    decisions[sid] = edit
    write_json(path, {**identity, "decisions": decisions})
    return decisions


def merge_reviews(root, revision, returned, *, write=False, review_paths=None):
    release, rows, groups, imported = load_release(root, revision)
    all_edits = dict(imported["decisions"])
    conflicts = dict(imported["conflicts"])
    proposals = defaultdict(dict)
    groups_by_number = {item["number"]: item for item in groups}
    target = release / "merged_reviews.json"
    previous = read_json(target) if review_paths is None and target.is_file() else {}
    if previous and previous["manifest_sha256"] != revision:
        raise ValueError("Сводный JSON относится к другой версии.")
    submissions = dict(previous.get("submissions", {}))
    parent_revision = read_json(release / "dataset.json").get("parent_manifest_sha256")
    parent = load_release(root, parent_revision) if parent_revision else None
    for path in sorted(returned.glob("*.json") if review_paths is None else review_paths):
        payload = read_json(path)
        source_revision = payload.get("manifest_sha256")
        if source_revision == revision:
            source_rows, source_groups = rows, groups_by_number
        elif parent is not None and source_revision == parent_revision:
            source_rows = parent[1]
            source_groups = {item["number"]: item for item in parent[2]}
        else:
            raise ValueError(f"Файл другой версии корпуса: {path.name}")
        group = source_groups.get(payload.get("group_number"))
        if group is None:
            raise ValueError(f"Неизвестная группа: {path.name}")
        identity = reviewer_identity(source_revision, group)
        decisions = read_review(path, identity, group, source_rows)
        if any(rows.get(sid) != source_rows[sid] for sid in decisions):
            raise ValueError(f"Сегмент изменился при переносе решений: {path.name}")
        submissions[path.name] = {
            "identity": identity, "decisions": decisions,
        }
    for filename, submission in submissions.items():
        for sid, decision in submission["decisions"].items():
            proposals[sid][filename] = decision
    for sid, choices in proposals.items():
        existing = all_edits.get(sid)
        if existing and existing["status"] in {"accepted", "rejected"}:
            choices["pilot"] = existing
        values = list(choices.values())
        if all(edit == values[0] for edit in values):
            all_edits[sid] = values[0]
            if values[0]["status"] != "needs_review":
                conflicts.pop(sid, None)
        else:
            conflicts[sid] = {**conflicts.get(sid, {}), **choices}
            all_edits.pop(sid, None)
    merged = {"manifest_sha256": revision, "decisions": all_edits, "conflicts": conflicts,
              "submissions": submissions, "new_segments": len(proposals)}
    if write:
        write_json(target, merged)
    return merged


def export_reviews(root, revision, *, merged=None, output=None, audio_workers=1):
    from .normalization import normalize_text

    release, rows, _, _ = load_release(root, revision)
    if merged is None:
        merged = read_json(release / "merged_reviews.json")
    if merged["manifest_sha256"] != revision or (set(merged["decisions"]) | set(merged["conflicts"])) - rows.keys():
        raise ValueError("Решения относятся к другому манифесту.")
    alphabet = set(read_json(release / "alphabet.json"))
    resolved_root = root.resolve()

    def verify_audio(sid):
        row = rows[sid]
        path = (root / row["path"]).resolve()
        if not (path.is_relative_to(resolved_root) and path.is_file()
                and file_hash(path) == row["audio_sha256"]):
            raise ValueError(f"Missing or changed audio for accepted segment: {sid}")
        return sid

    accepted = [sid for sid, edit in merged["decisions"].items()
                if edit["status"] == "accepted" and sid not in merged["conflicts"]]
    with ThreadPoolExecutor(max_workers=audio_workers) as pool:
        verified = set(pool.map(verify_audio, accepted))
    categories = {key: [] for key in ("train", "mixed", "russian", "rejected",
                                    "needs_review", "ossetian_excluded")}
    for sid, row in rows.items():
        edit = merged["decisions"].get(sid)
        if edit is None or sid in merged["conflicts"]:
            edit = {"text": row["original_text"], "status": "needs_review", "language": "Ossetian"}
        edit = check_decision(edit, row)
        sentence = normalize_text(edit["text"])
        valid_audio = sid in verified
        eligible = (edit["status"] == "accepted" and edit["language"] == "Ossetian"
                    and valid_audio and bool(row["client_id"] and sentence)
                    and set(sentence).issubset(alphabet))
        flags = set(filter(None, row["quality_flags"].split("|")))
        if edit["status"] == "accepted" and edit["language"] == "Ossetian" and not eligible:
            if not row["client_id"]:
                flags.add("speaker_id_unknown")
            if not sentence or not set(sentence).issubset(alphabet):
                flags.add("unsupported_training_text")
        if sid in merged["conflicts"]:
            flags.add("review_conflict")
        export = {**row, "sentence": sentence, "review_status": edit["status"],
                  "language": edit["language"], "training_eligible": int(eligible),
                  "quality_flags": "|".join(sorted(flags))}
        if eligible:
            categories["train"].append(export)
        elif edit["status"] == "accepted" and edit["language"] == "Ossetian":
            categories["ossetian_excluded"].append(export)
        if edit["language"] in {"Mixed", "Russian"}:
            categories[edit["language"].lower()].append(export)
        if edit["status"] != "accepted":
            categories[edit["status"]].append(export)

    fields = list(next(iter(rows.values())))
    output = output if output is not None else release / "export"
    for name, entries in categories.items():
        write_csv(output / f"{name}.csv", entries, fields)
    stats = {name: {"segments": len(entries),
                    "seconds": round(sum(float(row["duration"] or 0) for row in entries), 6)}
             for name, entries in categories.items()}
    write_json(output / "stats.json", {"manifest_sha256": revision, "audio_root": str(root),
                                       "categories": stats})
    return stats
