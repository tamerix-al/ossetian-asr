"""Build a written Ossetian KenLM corpus and audit its vocabulary."""

import bz2
import io
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from html import unescape
from pathlib import Path
from urllib.request import Request, urlopen

from .common_voice import load_common_voice
from .normalization import normalize_text
from .oral_review import file_hash, read_json, write_atomic, write_json
from .tracking import code_version

OSCAR = "oscar-corpus/community-oscar"
LID = "vpermilp/lid-oss"
IRON = "https://ossetic.web-corpora.net/ironcorpus/search"
WIKI = "https://dumps.wikimedia.org/oswiki/latest/oswiki-latest-pages-articles.xml.bz2"
USER_AGENT = "OssetianASR-D3/1.0 (research corpus; Wikimedia source attribution)"
LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-SA-3.0", "public-domain"}
BREAKS = re.compile(r"[\r\n]+|(?<=[.!?…])\s+")
OSSETIAN = re.compile(r"[ӕæ]|\b(?:уыд|уыди|уый|уым|йыл|адӕм|ирон|хуыцау)\b")
LANGUAGES = {"os", "oss"}
LID_WRITTEN = {"news", "library", "wiki", "tg-post", "tg-comment", "vk-post", "vk-comment"}
SOURCE_CONFIG = "written-sources-v2"


def download_wiki(path):
    if not path.is_file():
        def download(target):
            with urlopen(Request(WIKI, headers={"User-Agent": USER_AGENT}), timeout=90) as response:
                with target.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            with bz2.open(target, "rb") as stream:
                if b"<mediawiki" not in stream.read(4096):
                    raise ValueError("Expected Wikimedia XML dump")
        write_atomic(path, download)


def wiki_pages(path):
    import mwparserfromhell

    with bz2.open(path, "rb") as stream:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        for event, page in events:
            if event != "end" or not page.tag.endswith("}page"):
                continue
            if page.findtext("{*}ns") == "0" and page.find("{*}redirect") is None:
                source = page.findtext("{*}revision/{*}text") or ""
                markup = mwparserfromhell.parse(source)
                for tag in markup.filter_tags(recursive=False):
                    if str(tag.tag).lower() in {"ref", "gallery", "math", "table"}:
                        markup.remove(tag)
                for link in markup.filter_wikilinks(recursive=False):
                    if ":" in str(link.title):
                        markup.remove(link)
                yield (f"https://os.wikipedia.org/?oldid={page.findtext('{*}revision/{*}id')}",
                       markup.strip_code(), "CC-BY-SA-4.0")
            root.clear()


def oscar_pages(info, token):
    from huggingface_hub import HfApi, hf_hub_url
    from huggingface_hub.hf_api import RepoFile, RepoFolder
    import requests
    import zstandard

    if not token:
        raise PermissionError("Community-OSCAR requires the Colab HF_TOKEN secret")
    api = HfApi(token=token)
    revision = api.dataset_info(OSCAR).sha
    info["revision"] = revision

    def tree(path):
        return api.list_repo_tree(OSCAR, path, repo_type="dataset", revision=revision)

    shards = []
    for snapshot in tree("data"):
        if not isinstance(snapshot, RepoFolder) or not re.fullmatch(r"data/\d{4}-\d{2}", snapshot.path):
            continue
        for folder in tree(snapshot.path):
            if isinstance(folder, RepoFolder) and folder.path.rsplit("/", 1)[-1] in {"os_meta", "oss_meta"}:
                shards.extend(entry.path for entry in tree(folder.path)
                              if isinstance(entry, RepoFile) and entry.path.endswith(".jsonl.zst"))
    if not shards:
        raise FileNotFoundError("No Ossetian Community-OSCAR shards at this revision")
    info["shards"] = sorted(shards)
    info["shards_completed"] = 0

    with requests.Session() as session:
        for shard in info["shards"]:
            url = hf_hub_url(OSCAR, shard, repo_type="dataset", revision=revision)
            with session.get(url, headers={"Authorization": f"Bearer {token}"},
                             stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                reader = zstandard.ZstdDecompressor().stream_reader(response.raw, read_across_frames=True)
                with io.TextIOWrapper(reader, encoding="utf-8") as lines:
                    for number, line in enumerate(lines, 1):
                        row = json.loads(line)
                        source = (row.get("warc_headers") or {}).get("warc-target-uri") or f"{url}#L{number}"
                        yield source, row["content"], "upstream"
            info["shards_completed"] += 1


def lid_pages(info):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi(token=False).dataset_info(LID).sha
    info["revision"] = revision
    for row in load_dataset(LID, "all", revision=revision, split="train", streaming=True, token=False):
        if row["lang"] not in LANGUAGES or row["register"] not in LID_WRITTEN:
            info["rows_excluded"] = info.get("rows_excluded", 0) + 1
            continue
        yield f"{row['source']}:{row['id']}", row["text"], "upstream"


def written_pages(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["kind"] != "written" or row["language"] not in LANGUAGES
                    or row["license"] not in LICENSES or not row["source"].startswith("https://")):
                raise ValueError("Expected licensed written Ossetian text with HTTPS provenance")
            yield row["source"], row["text"], row["license"]


def source_documents(documents, stats, info):
    try:
        yield from documents
    except Exception as error:
        # Remote exceptions can contain signed download URLs.
        info["status"] = "partial" if stats["documents"] else "unavailable"
        info["error"] = type(error).__name__
        if isinstance(error, (FileNotFoundError, PermissionError)) and error.filename is None:
            info["reason"] = str(error)
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status is not None:
            info["http_status"] = status
    else:
        info["status"] = "loaded" if stats["documents"] else "empty"


def heldout_index(sentences):
    index = {}
    for sentence in sentences:
        words = tuple(sentence.split())
        if words:
            index.setdefault(words[0], set()).add(words)
    return index


def overlaps(words, index):
    return any(words[i:i + len(phrase)] == phrase and (len(phrase) > 1 or len(words) == 1)
               for i, word in enumerate(words) for phrase in index.get(word, ()))


def prepare(archive, d2, output, wiki, *, hf_token=None, iron_export=None, d1_config=None):
    if (output / "texts.json").exists():
        raise FileExistsError("D3 corpus already frozen; use a new output directory to rebuild")

    archive_hash = file_hash(archive)
    splits, _ = load_common_voice(archive)
    heldout = {normalize_text(row["sentence"]) for split in ("dev", "test") for row in splits[split]}
    index = heldout_index(heldout)
    sources = {
        "oscar": {"source": f"https://huggingface.co/datasets/{OSCAR}"},
        "lid_oss": {"source": f"https://huggingface.co/datasets/{LID}", "config": "all",
                    "compilation_license": "MIT"},
        "iron": {"source": IRON},
        "wikipedia": {"source": WIKI, "file": wiki.name},
        "d2": {"file": "cv_tatoeba.txt"},
    }

    def wikipedia_documents():
        download_wiki(wiki)
        sources["wikipedia"]["sha256"] = file_hash(wiki)
        yield from wiki_pages(wiki)

    def iron_documents():
        if iron_export is None or not iron_export.is_file():
            raise FileNotFoundError("No full written Iron corpus export available")
        sources["iron"].update(file=iron_export.name, sha256=file_hash(iron_export))
        yield from written_pages(iron_export)

    try:
        inputs = read_json(d2 / "texts.json")
        if inputs["archive_sha256"] != archive_hash:
            raise ValueError("D2 manifest is for another Common Voice archive")
        alphabet = set(inputs["alphabet"])
    except (OSError, ValueError, TypeError, KeyError) as error:
        inputs = None
        sources["d2"]["manifest_error"] = type(error).__name__
        if d1_config is None:
            raise ValueError("Provide the D1 config to recover the CTC alphabet") from error
        tokens = read_json(d1_config)["cache_identity"]["tokens"]
        alphabet = {normalized for token in tokens if len(token) == 1
                    if len(normalized := normalize_text(token)) == 1} | {" "}

    def d2_documents():
        if inputs is None:
            raise FileNotFoundError("No compatible D2 manifest")
        base = d2 / "cv_tatoeba.txt"
        base_hash = file_hash(base)
        if inputs["texts"]["cv_tatoeba"]["sha256"] != base_hash:
            raise ValueError("D2 corpus checksum mismatch")
        sources["d2"]["sha256"] = base_hash
        with base.open(encoding="utf-8") as stream:
            for line in stream:
                yield base.name, line, "D2"

    groups = [
        ("oscar", oscar_pages(sources["oscar"], hf_token)),
        ("lid_oss", lid_pages(sources["lid_oss"])),
        ("iron", iron_documents()),
        ("wikipedia", wikipedia_documents()),
        ("d2", d2_documents()),
    ]
    seen, vocabulary, attribution = set(), set(), set()
    count_fields = ("documents", "documents_retained", "sentences_input", "words_input",
                    "unsupported", "heldout", "language_filtered", "duplicate", "retained", "words")
    counts = {name: Counter(dict.fromkeys(count_fields, 0)) for name, _ in groups}
    licenses = Counter()

    def write_corpus(path):
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for name, documents in groups:
                stats = counts[name]
                for source, text, license_name in source_documents(documents, stats, sources[name]):
                    stats["documents"] += 1
                    retained_before = stats["retained"]
                    for part in BREAKS.split(text):
                        if not part.strip():
                            continue
                        stats["sentences_input"] += 1
                        stats["words_input"] += len(part.split())
                        if name != "d2":
                            part = re.sub(r"https?://\S+|<[^>]+>|\[\d+\]", " ", unescape(part))
                        sentence = normalize_text(part)
                        words = tuple(sentence.split())
                        if not words or set(sentence) - alphabet or len(words) > 160:
                            stats["unsupported"] += 1
                        elif overlaps(words, index):
                            stats["heldout"] += 1
                        elif name != "d2" and not OSSETIAN.search(sentence):
                            stats["language_filtered"] += 1
                        elif sentence in seen:
                            stats["duplicate"] += 1
                        else:
                            seen.add(sentence)
                            vocabulary.update(words)
                            licenses[license_name] += 1
                            stats["retained"] += 1
                            stats["words"] += len(words)
                            stream.write(sentence + "\n")
                    if stats["retained"] > retained_before:
                        stats["documents_retained"] += 1
                        attribution.add((name, source, license_name))

    text = output / "d3.txt"
    write_atomic(text, write_corpus)
    oov = {}
    for split in ("dev", "test"):
        words = [word for row in splits[split] for word in normalize_text(row["sentence"]).split()]
        missing = Counter(word for word in words if word not in vocabulary)
        oov[split] = {"words": len(words), "out_of_vocabulary": sum(missing.values()),
                      "rate": sum(missing.values()) / len(words) if words else None, "unique_oov": len(missing)}
    write_json(output / "attribution.json", sorted(attribution))
    stats = {
        "source_config": SOURCE_CONFIG,
        "archive_sha256": archive_hash, "alphabet": sorted(alphabet), "sources": sources,
        "counts": counts, "licenses": licenses, "oov": oov, "vocabulary": len(vocabulary),
        "code_sha256": code_version(), "heldout_unique_sentences": len(heldout),
        "texts": {"d3": {"sha256": file_hash(text), "heldout_overlap": 0, "sentences": len(seen),
                         "words": sum(count["words"] for count in counts.values())}},
    }
    write_json(output / "texts.json" if seen else output / "source_stats.json", stats)
    if not seen:
        raise ValueError("All D3 sources produced zero eligible sentences; see source_stats.json")
    return stats


def train(output, kenlm_bin, scratch, *, seven=False, memory="512M", seven_bin=None):
    text = output / "d3.txt"
    checksum = read_json(output / "texts.json")["texts"]["d3"]["sha256"]
    if file_hash(text) != checksum:
        raise ValueError("D3 text changed after audit")
    lmplz, binary = (kenlm_bin / name for name in ("lmplz", "build_binary"))
    identity = {"lmplz_sha256": file_hash(lmplz), "build_binary_sha256": file_hash(binary),
                "text_sha256": checksum}
    manifest = output / "models.json"
    build = read_json(manifest) if manifest.is_file() else {**identity, "models": {}}
    if any(build[key] != value for key, value in identity.items()):
        raise ValueError("KenLM build or input changed")
    for order in ((3, 5, 7) if seven else (3, 5)):
        tools = seven_bin if order == 7 else kenlm_bin
        if tools is None:
            raise ValueError("Provide 7-gram KenLM tools built with -DKENLM_MAX_ORDER=7")
        order_lmplz, order_binary = (tools / name for name in ("lmplz", "build_binary"))
        tools_digest = {"lmplz_sha256": file_hash(order_lmplz), "build_binary_sha256": file_hash(order_binary)}
        name = f"d3_{order}"
        target = output / f"{name}.binary"
        opts = ["-o", str(order), "--discount_fallback", "-S", memory]
        existing = build["models"].get(name)
        if (existing and existing["options"] == opts and existing["tools"] == tools_digest
                and target.is_file() and file_hash(target) == existing["sha256"]):
            continue
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            arpa = Path(temp) / "model.arpa"
            with text.open("rb") as source, arpa.open("wb") as target_stream:
                subprocess.run([order_lmplz, *opts, "-T", temp], stdin=source, stdout=target_stream, check=True)
            write_atomic(target, lambda out: subprocess.run([order_binary, arpa, out], check=True))
        build["models"][name] = {"order": order, "text": "d3", "options": opts, "tools": tools_digest,
                                 "sha256": file_hash(target)}
        write_json(manifest, build)
    return build
