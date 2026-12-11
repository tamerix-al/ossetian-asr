"""Download and audit the Iron oral corpus. Run with python -m ossetian_asr.oral_corpus."""

import argparse
import csv
import hashlib
import json
import logging
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

import soundfile as sf
from pypdf import PdfReader

from .oral_catalogue import (
    AUDIO, DIGOR, HOSTS, IRON_EN, IRON_RU, asset_allowed, asset_key, classify,
    document_key, extension, parse_catalogue, stable_id,
)
from .oral_transcripts import extract_odt, extract_pdf
from .oral_usage import USAGE_RIGHTS

LOG = logging.getLogger(__name__)
# The PDF and ODT have different URL stems only when the site uses a typo or
# different export names. Trailing dots are handled by document_key.
SOURCES = {"ru": IRON_RU, "en": IRON_EN, "digor": DIGOR}


class SiteRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.hostname not in HOSTS or (
            asset_allowed(req.full_url) and asset_key(newurl) != asset_key(req.full_url)
        ):
            raise ValueError(f"Unexpected redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = build_opener(SiteRedirect())


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(content.encode("utf-8"))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, columns, rows):
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns.split(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, buffer.getvalue())


def mirrors(url):
    parsed = urlsplit(url)
    for host in dict.fromkeys((parsed.netloc, "mail.ossetic-studies.org", "ossetic-studies.org")):
        yield urlunsplit(parsed._replace(scheme="https", netloc=host))


def open_url(url, timeout):
    return OPENER.open(
        Request(url, headers={"User-Agent": "ossetian-asr/1.0", "Accept": "*/*",
                              "Connection": "close"}),
        timeout=timeout,
    )


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(path, suffix):
    if suffix in AUDIO:
        with sf.SoundFile(path) as audio:
            formats = {"WAV", "WAVEX", "RF64"} if suffix == ".wav" else {"MP3", "MPEG"}
            if audio.format not in formats or not audio.frames:
                raise ValueError(f"Unexpected audio format or length: {audio.format}")
            frames = sum(len(block) for block in audio.blocks(blocksize=262144, dtype="float32"))
            if frames != audio.frames:
                raise ValueError("Incomplete audio decoding")
            if suffix == ".wav":
                with path.open("rb") as handle:
                    header = handle.read(12)
                if header[:4] in {b"RIFF", b"RIFX"}:
                    order = "little" if header[:4] == b"RIFF" else "big"
                    if int.from_bytes(header[4:8], order) + 8 > path.stat().st_size:
                        raise ValueError("Truncated RIFF container")
            return round(frames / audio.samplerate, 6)
    if suffix == ".odt":
        with ZipFile(path) as archive:
            if "content.xml" not in archive.namelist() or archive.testzip() is not None:
                raise ValueError("Invalid ODT archive")
    if suffix == ".pdf":
        with path.open("rb") as handle:
            if not len(PdfReader(handle).pages):
                raise ValueError("PDF has no pages")
    return None


def raw_path(url):
    key = asset_key(url)
    suffix = extension(url)
    folder = "audio" if suffix in AUDIO else suffix[1:]
    name = re.sub(r"[^\w.-]", "_", PurePosixPath(key).name)
    return Path("raw") / folder / (stable_id("file", key) + "_" + name)


def download(url, root, cache, timeout):
    if not asset_allowed(url):
        raise ValueError(f"Asset outside allowed Iron catalogue: {url}")
    key = asset_key(url)
    suffix = extension(url)
    relative = raw_path(url)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    old = cache.get(key, {})
    if path.is_file():
        try:
            digest = checksum(path)
            if digest == old.get("sha256") and old.get("size") == path.stat().st_size:
                return {**old, "url": url}
            duration = validate(path, suffix)
            return dict(path=relative.as_posix(), sha256=digest, duration=duration,
                        size=path.stat().st_size, url=url)
        except Exception as error:
            LOG.warning("Invalid cached file %s: %s", path, error)

    errors = []
    for candidate in mirrors(url):
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temporary_path = Path(temp.name)
        try:
            LOG.info("GET %s", candidate)
            with open_url(candidate, timeout) as response, temporary_path.open("wb") as target:
                shutil.copyfileobj(response, target, length=128 * 1024)
                size = target.tell()
                expected = response.headers.get("Content-Length")
                if expected and size != int(expected):
                    raise ValueError(f"Incomplete transfer: {size}/{expected}")
            duration = validate(temporary_path, suffix)
            digest = checksum(temporary_path)
            temporary_path.replace(path)
            return dict(path=relative.as_posix(), sha256=digest, duration=duration,
                        size=size, url=url, downloaded_from=candidate)
        except Exception as error:
            errors.append(f"{candidate}: {error}")
            time.sleep(0.5)
        finally:
            temporary_path.unlink(missing_ok=True)
    raise OSError(" | ".join(errors))


def load_catalogue(root, key, timeout, refresh):
    url = SOURCES[key]
    path = root / "raw" / "catalogue" / f"{key}.html"
    if path.is_file() and not refresh:
        return parse_catalogue(path.read_bytes(), url)
    errors = []
    for candidate in mirrors(url):
        try:
            with open_url(candidate, timeout) as response:
                raw = response.read(4 * 1024 * 1024)
            rows = parse_catalogue(raw, url)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                handle.write(raw)
            Path(handle.name).replace(path)
            return rows
        except (OSError, ValueError) as error:
            errors.append(f"{candidate}: {error}")
    raise OSError(" | ".join(errors))


def row_data(entry):
    return dict(title=entry.title, source_url=entry.source_url, section=entry.section,
                asset_urls=json.dumps(entry.assets, ensure_ascii=False))


def select_documents(ru, en, digor, review):
    excluded = [dict(**row_data(entry), reason="digor") for entry in digor]
    accepted, withheld = {}, set()
    for entry in ru:
        location, reason = classify(entry)
        keys = {document_key(url) for url in entry.documents}
        if reason in {"tskhinval", "non_iron"}:
            excluded.append(dict(**row_data(entry), reason=reason))
        elif reason:
            review(reason, detail=json.dumps(row_data(entry), ensure_ascii=False))
        elif len(keys) != 1:
            review("ambiguous_document", detail=json.dumps(row_data(entry), ensure_ascii=False))
        else:
            key = next(iter(keys))
            if key in accepted or key in withheld:
                competing = [row_data(entry)]
                previous = accepted.pop(key, None)
                if previous:
                    competing.insert(0, row_data(previous[0]))
                review("ambiguous_document", detail=json.dumps(competing, ensure_ascii=False))
                withheld.add(key)
            else:
                accepted[key] = (entry, location, list(entry.documents))
            continue
        withheld.update(keys)

    unsafe_variants = set()
    russian_audio_by_key = {
        key: {asset_key(url) for url in entry.audio}
        for key, (entry, _, _) in accepted.items()
    }
    for entry in en:
        _, reason = classify(entry)
        if reason in {"tskhinval", "non_iron"}:
            excluded.append(dict(**row_data(entry), reason=reason))
            continue
        keys = {document_key(url) for url in entry.documents}
        if len(keys) == 1 and keys <= accepted.keys() and all(map(asset_allowed, entry.documents)):
            key = next(iter(keys))
            accepted[key][2].extend(entry.documents)
            english_audio = {asset_key(url) for url in entry.audio}
            russian_audio = russian_audio_by_key[key]
            if english_audio and english_audio != russian_audio:
                unsafe_variants.update(map(asset_key, entry.documents))
                review("variant_audio_scope", document_id=stable_id("doc", key),
                       detail=json.dumps(row_data(entry), ensure_ascii=False))
        elif not keys or not keys <= withheld:
            review("unmatched_english_entry", detail=json.dumps(row_data(entry), ensure_ascii=False))
    return accepted, excluded, unsafe_variants


def person_id(name, location):
    label = re.sub(r"\s*\([^)]*\)\s*", " ", name).strip().casefold()
    # Full names are stable across locations. A short catalogue name is local.
    key = label if " " in label else f"{location}/{label}"
    return stable_id("speaker", key)


def document_transcript(entry, urls, files, root, doc_id, review, unsafe_variants):
    extracted = []
    for url in sorted(dict.fromkeys(urls), key=lambda url: extension(url) != ".odt"):
        record = files.get(asset_key(url))
        if not record:
            continue
        reader = extract_odt if extension(url) == ".odt" else extract_pdf
        try:
            units = reader(root / record["path"], entry.consultants)
        except Exception as error:
            review("extraction_error", document_id=doc_id, detail=f"{url}: {error}")
            continue
        extracted.append((url, record["path"], units))
    primary = next((item for item in extracted if asset_key(item[0]) not in unsafe_variants), None)
    if not primary:
        return "", "", []
    url, selected, units = primary
    if extension(url) == ".pdf":
        review("pdf_fallback", document_id=doc_id, detail=url)
    def signature(units):
        return [(unit.source_number, re.sub(r"\s+", "", unit.text)) for unit in units]

    baseline = signature(units)
    if len({number for number, _ in baseline if number}) != sum(bool(number) for number, _ in baseline):
        review("repeated_source_number", document_id=doc_id, detail=url)
    for alternate, _, other_units in extracted:
        if alternate != url and signature(other_units) != baseline:
            review("transcript_variant_differs", document_id=doc_id, detail=alternate)
    relative = f"intermediate/transcripts/{doc_id}.txt"
    write_text(root / relative, "\n".join(unit.text for unit in units) + "\n")
    return relative, selected, units


def run(root, timeout=30, refresh=False, mode="full", only=None, workers=2):
    root.mkdir(parents=True, exist_ok=True)
    review_rows, metadata, units_out, speaker_rows, links, documents = [], [], [], [], [], []
    def review(reason, document_id="", recording_id="", unit_id="", detail=""):
        review_rows.append(dict(reason=reason, document_id=document_id, recording_id=recording_id,
                                unit_id=unit_id, detail=detail))

    ru = load_catalogue(root, "ru", timeout, refresh)
    other = {}
    failed_sources = []
    for key in ("en", "digor"):
        try:
            other[key] = load_catalogue(root, key, timeout, refresh)
        except (OSError, ValueError) as error:
            review("catalogue_unavailable", detail=str(error))
            failed_sources.append(key)
            other[key] = []
    accepted, excluded, unsafe_variants = select_documents(ru, other["en"], other["digor"], review)
    if not other["digor"]:
        excluded.append(dict(title="Дигорские тексты", source_url=DIGOR, section="",
                             asset_urls="[]", reason="digor_section"))
    if only:
        accepted = {key: value for key, value in accepted.items() if key in only}
        unknown = set(only) - accepted.keys()
        if unknown:
            raise ValueError(f"Unknown or withheld document keys: {sorted(unknown)}")
    expected = {}
    for entry, _, variants in accepted.values():
        for url in (*entry.audio, *variants):
            expected.setdefault(asset_key(url), url)
    cache_path = root / "download_manifest.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    files = {}
    planned = {
        key: url for key, url in expected.items()
        if mode == "full" or (mode == "documents" and extension(url) not in AUDIO)
    }
    attempted = len(planned)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {key: executor.submit(download, url, root, cache, timeout)
                   for key, url in planned.items()}
        for key, future in futures.items():
            try:
                files[key] = future.result()
                cache[key] = files[key]
                write_json(cache_path, cache)
            except OSError as error:
                LOG.error("%s", error)
                review("download_error", detail=str(error))

    audio_groups = defaultdict(list)
    for key, url in expected.items():
        if extension(url) in AUDIO:
            fingerprint = files.get(key, {}).get("sha256", key)
            audio_groups[fingerprint].append(key)
    audio_ids = {}
    repeated_bytes = 0
    for keys in audio_groups.values():
        canonical = keys[0]
        if len(keys) > 1:
            repeated_bytes += len(keys) - 1
            review("identical_audio_bytes", recording_id=stable_id("rec", canonical),
                   detail=json.dumps(keys, ensure_ascii=False))
        for key in keys:
            audio_ids[key] = stable_id("rec", canonical)

    audio_documents = defaultdict(list)
    known_speakers = set()
    documents_with_unresolved_speakers = set()
    for key, (entry, location, variants) in accepted.items():
        doc_id = stable_id("doc", key)
        ids = list(dict.fromkeys(audio_ids[asset_key(url)] for url in entry.audio))
        if not ids:
            review("no_audio_link", document_id=doc_id)
        if len(ids) > 1:
            review("document_multiple_audio", document_id=doc_id, detail=" ".join(ids))
        path, transcribed_from, units = document_transcript(
            entry, variants, files, root, doc_id, review, unsafe_variants
        )
        if not path and mode != "catalogue":
            review("no_transcript", document_id=doc_id)
        odt = next((files[asset_key(url)]["path"] for url in variants
                    if extension(url) == ".odt" and asset_key(url) in files), "")
        pdf = next((files[asset_key(url)]["path"] for url in variants
                    if extension(url) == ".pdf" and asset_key(url) in files), "")
        document = dict(document_id=doc_id, document_key=key, title=entry.title, location=location,
                        dialect="iron", odt_path=odt, pdf_path=pdf, transcript_path=path,
                        transcription_source=transcribed_from, source_url=entry.source_url,
                        section=entry.section, asset_urls=json.dumps(variants, ensure_ascii=False))
        documents.append(document)
        for rec_id in ids:
            audio_documents[rec_id].append((document, entry))
            links.append(dict(recording_id=rec_id, document_id=doc_id))
        people = {name: person_id(name, location) for name in entry.consultants}
        for name, client in people.items():
            speaker_rows.append(dict(document_id=doc_id, client_id=client, name=name, speaker_label=""))
        unresolved_labels = set()
        for index, unit in enumerate(units, 1):
            unit_id = f"{doc_id}_{index:06d}"
            label_words = set(re.findall(r"[^\W\d_]+", unit.speaker_label.casefold()))
            matching = {identity for name, identity in people.items()
                        if label_words and label_words <= set(re.findall(r"[^\W\d_]+", name.casefold()))}
            if len(matching) != 1 and unit.speaker_label:
                review("speaker_identity_unresolved", document_id=doc_id,
                       unit_id=unit_id, detail=unit.speaker_label)
                unresolved_labels.add(unit.speaker_label)
            if "possible_speaker_label" in unit.flags:
                documents_with_unresolved_speakers.add(doc_id)
            units_out.append(dict(unit_id=unit_id, document_id=doc_id, recording_id="",
                                  position=index, source_number=unit.source_number, text=unit.text,
                                  speaker_label=unit.speaker_label,
                                  client_id=next(iter(matching)) if len(matching) == 1 else "",
                                  flags="|".join(unit.flags)))
            for flag in unit.flags:
                review(flag, document_id=doc_id, unit_id=unit_id, detail=unit.text)
        if unresolved_labels:
            documents_with_unresolved_speakers.add(doc_id)
        for label in sorted(unresolved_labels):
            speaker_rows.append(dict(document_id=doc_id, client_id="", name="", speaker_label=label))

    confirmed = {}
    link_counts = Counter(link["document_id"] for link in links)
    for keys in audio_groups.values():
        key = keys[0]
        rec_id = audio_ids[key]
        candidates = audio_documents[rec_id]
        direct = len(candidates) == 1 and link_counts[candidates[0][0]["document_id"]] == 1
        if len(candidates) > 1:
            review("audio_multiple_documents", recording_id=rec_id,
                   detail=" ".join(doc["document_id"] for doc, _ in candidates))
        doc, entry = candidates[0]
        locations = {doc["location"] for doc, _ in candidates}
        people = {person_id(name, doc["location"])
                  for doc, source in candidates for name in source.consultants}
        unresolved = any(item["document_id"] in documents_with_unresolved_speakers for item, _ in candidates)
        if key in files:
            known_speakers.update(people)
        if direct:
            confirmed[doc["document_id"]] = rec_id
        metadata.append(dict(
            recording_id=rec_id, audio_path=files.get(key, {}).get("path", ""),
            odt_path=doc["odt_path"] if direct else "", pdf_path=doc["pdf_path"] if direct else "",
            transcript_path=doc["transcript_path"] if direct else "",
            client_id=next(iter(people)) if len(people) == 1 and not unresolved else "",
            location=next(iter(locations)) if len(locations) == 1 else "", dialect="iron",
            duration=files.get(key, {}).get("duration", ""), source_url=expected[key],
            catalogue_url=entry.source_url, source_audio_urls=json.dumps([expected[k] for k in keys]),
            correspondence="document_to_recording" if direct else "review",
        ))
    for unit in units_out:
        unit["recording_id"] = confirmed.get(unit["document_id"], "")
    write_csv(root / "metadata.csv", "recording_id audio_path odt_path pdf_path transcript_path client_id "
              "location dialect duration source_url catalogue_url source_audio_urls correspondence", metadata)
    write_csv(root / "documents.csv", "document_id document_key title location dialect odt_path pdf_path "
              "transcript_path transcription_source source_url section asset_urls", documents)
    write_csv(root / "transcript_units.csv", "unit_id document_id recording_id position source_number "
              "text speaker_label client_id flags", units_out)
    write_csv(root / "recording_documents.csv", "recording_id document_id", links)
    write_csv(root / "speakers.csv", "document_id client_id name speaker_label", speaker_rows)
    write_csv(root / "review_queue.csv", "reason document_id recording_id unit_id detail", review_rows)
    write_csv(root / "excluded.csv", "reason title source_url section asset_urls", excluded)
    valid = [item for item in metadata if item["audio_path"]]
    types = Counter(extension(url) for url in expected.values())
    downloaded = Counter(extension(record["url"]) for record in files.values())
    duplicate_docs = sum(
        len(group) - len(set(group)) for group in [
            [record["sha256"] for key, record in files.items() if extension(key) == suffix]
            for suffix in (".pdf", ".odt")
        ]
    )
    reasons = Counter(row["reason"] for row in review_rows)
    confirmed_count = sum(bool(row["audio_path"] and row["transcript_path"]) for row in metadata)
    stats = dict(
        expected_files=types, validated_files=downloaded, expected_recordings=len(metadata),
        unique_audio_recordings=len(valid), matched_recordings_with_transcript=confirmed_count,
        duration_seconds=round(sum(row["duration"] for row in valid), 6),
        known_speakers=len(known_speakers), recordings_by_location=Counter(row["location"] for row in valid),
        catalogued_by_location=Counter(row["location"] for row in metadata),
        transcripts=sum(bool(doc["transcript_path"]) for doc in documents),
        transcript_units=len(units_out), duplicate_audio_files=repeated_bytes,
        repeated_audio_references=sum(len(entry.audio) for entry, _, _ in accepted.values()) - len(audio_ids),
        duplicate_document_files=duplicate_docs,
        ambiguous_correspondences=sum(reasons[reason] for reason in (
            "variant_audio_scope", "ambiguous_document", "document_multiple_audio",
            "audio_multiple_documents", "identical_audio_bytes", "unmatched_english_entry",
        )),
        exclusions=len(excluded), exclusion_reasons=Counter(row["reason"] for row in excluded),
        review_reasons=reasons, download_failures=attempted - len(files),
    )
    write_json(root / "stats.json", stats)
    write_json(root / "run_config.json", dict(
        schema_version=1, sources=SOURCES, mode=mode, only=sorted(only or ()),
        timeout_seconds=timeout, refresh_catalogues=refresh, unavailable_catalogues=failed_sources,
        workers=workers,
        usage_rights=USAGE_RIGHTS,
    ))
    LOG.info("Audit: %s", root / "stats.json")
    return int(bool(failed_sources) or attempted != len(files) or bool(reasons["no_transcript"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/oral_corpus"))
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--refresh-catalogues", action="store_true")
    parser.add_argument("--mode", choices=("full", "catalogue", "documents"), default="full")
    parser.add_argument("--only", nargs="+", metavar="DOCUMENT_KEY")
    args = parser.parse_args()
    if args.timeout <= 0 or args.workers < 1:
        parser.error("--timeout and --workers must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(args.output, args.timeout, args.refresh_catalogues, args.mode, args.only, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
