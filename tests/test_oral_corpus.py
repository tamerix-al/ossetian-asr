import csv
import json
import wave
from zipfile import ZipFile

import pytest

pytest.importorskip("bs4")
pytest.importorskip("pypdf")

from ossetian_asr import oral_corpus as corpus
from ossetian_asr.oral_catalogue import IRON_RU, classify, parse_catalogue
from ossetian_asr.oral_transcripts import extract_odt


def html(section, rows):
    return f"<html><body><p>{section}</p><table>{rows}</table></body></html>".encode()


def row(title, name, *paths):
    anchors = " ".join(f'<a href="{path}">file</a>' for path in paths)
    return f"<tr><td>{title}</td><td>{name}</td><td>{anchors}</td></tr>"


def make_odt(path, text="Мæ мæ, уым."):
    tokens = [
        ("Interlin_Phrase_Number", "1.1"),
        ("Interlin_Base_os", "Диктор"),
        ("Interlin_Baseline", ":"),
        ("Interlin_Base_os", text),
        ("Interlin_Morph_os", "морфема"),
        ("Interlin_Word_Gloss_ru", "перевод"),
        ("Interlin_Phrase_Number", "1.2"),
        ("Interlin_Base_os", "Потому что [[неразборчиво]]."),
    ]
    first, second = tokens[:6], tokens[6:]
    def phrase(values):
        inner = "".join(f'<text:p text:style-name="{style}">{value}</text:p>' for style, value in values)
        return f'<text:p text:style-name="Interlin_Words">{inner}</text:p>'
    block = ('<text:p text:style-name="Interlin_Title">Title</text:p>'
             + phrase(first) + '<text:p text:style-name="Interlin_Freeform_Gloss_ru">Перевод</text:p>'
             + phrase(second))
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "content.xml",
            '<root xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
            + block + block + "</root>",
        )


def records(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("spelling", ["Цхинвал", "Tshkhinval", "Tskhinvali", "ცხინვალი", "Чъреба"])
def test_location_aliases(spelling):
    page = html(spelling, row("Test", "Person", "/corpus/iron/sample.wav"))
    entry, = parse_catalogue(page, IRON_RU)
    assert classify(entry) == ("", "tskhinval")


def test_odt_surface_order_labels_and_repetitions(tmp_path):
    path = tmp_path / "test.odt"
    make_odt(path)
    first, second = extract_odt(path)
    assert (first.source_number, first.text, first.speaker_label) == ("1.1", "Мæ мæ, уым.", "Диктор")
    assert second.source_number == "1.2"
    assert second.speaker_label == "Диктор"
    assert second.text == "Потому что [[неразборчиво]]."
    assert set(second.flags) == {"possible_russian", "uncertain_source_text"}


def test_corpus_audit_with_shared_audio_and_variants(tmp_path, monkeypatch):
    folder = tmp_path / "raw" / "catalogue"
    folder.mkdir(parents=True)
    (folder / "ru.html").write_bytes(html(
        "Даргавс",
        row("First", "Иван", "/corpus/iron/a-ru.odt", "/corpus/iron/one.wav")
        + row("Second", "Иван", "/corpus/iron/b-ru.odt", "/corpus/iron/one.wav")
        + row("Third", "Мария", "/corpus/iron/c-ru.odt", "/corpus/iron/two.wav")
        + row("Одноклассники", "Ведущая", "/corpus/iron/radio.mp3", "/corpus/iron/radio.odt")
        + row("Цхинвал", "Excluded", "/corpus/iron/excluded.odt"),
    ))
    (folder / "en.html").write_bytes(html(
        "Dargavs", row("First", "Ivan", "/corpus/iron/a-en.odt", "/corpus/iron/one.wav")
    ))
    (folder / "digor.html").write_bytes(html(
        "Digor", row("Excluded", "Speaker", "/corpus/digor/never.odt")
    ))
    odt = tmp_path / "fixture.odt"
    make_odt(odt)
    audio = tmp_path / "fixture.wav"
    with wave.open(str(audio), "wb") as target:
        target.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        target.writeframes(b"\0\0" * 8000)
    requested = []

    def open_sample(url, timeout):
        requested.append(url)
        path = audio if url.endswith(".wav") else odt
        if url.endswith("/two.wav"):
            # Give the second recording different PCM bytes.
            other = tmp_path / "other.wav"
            other.write_bytes(audio.read_bytes()[:-2] + b"\1\0")
            path = other
        handle = path.open("rb")
        handle.headers = {"Content-Length": str(path.stat().st_size)}
        return handle

    monkeypatch.setattr(corpus, "open_url", open_sample)
    assert corpus.run(tmp_path) == 0
    assert len(requested) == 6
    assert not any(word in url for url in requested for word in ("digor", "excluded", "radio"))
    metadata = records(tmp_path / "metadata.csv")
    assert len(metadata) == 2
    assert {item["correspondence"] for item in metadata} == {"review", "document_to_recording"}
    assert len(records(tmp_path / "transcript_units.csv")) == 6
    assert len(records(tmp_path / "recording_documents.csv")) == 3
    assert {item["reason"] for item in records(tmp_path / "excluded.csv")} == {"digor", "tskhinval"}
    stats = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert stats["duration_seconds"] == 2
    assert stats["repeated_audio_references"] == 1
    assert stats["duplicate_document_files"] == 3
    assert corpus.run(tmp_path) == 0
    assert len(requested) == 6
    assert records(tmp_path / "metadata.csv") == metadata

    damaged = tmp_path / metadata[0]["audio_path"]
    damaged.write_bytes(b"partial")
    assert corpus.run(tmp_path) == 0
    assert len(requested) == 7


def test_incomplete_html_is_rejected():
    with pytest.raises(ValueError, match="Incomplete HTML"):
        parse_catalogue(b"<html><body><table>", IRON_RU)


def test_verified_wolf_woman_link_correction():
    page = html("Даргавс", row("Test", "Person", "/corpus/iron/wolf-woman-ru..odt"))
    entry, = parse_catalogue(page, IRON_RU)
    assert entry.documents[0].endswith("/wolf-woman-ru.odt")
