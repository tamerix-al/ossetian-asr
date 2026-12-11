"""Extract surface forms from FLEx interlinear exports."""

import re
from collections import Counter
from dataclasses import dataclass
from xml.etree import ElementTree as ET
from zipfile import ZipFile

TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
STYLE = TEXT + "style-name"
NUMBER = r"\d+(?:\.\d+)*"
LABEL = re.compile(r"^(?P<label>[\w.() -]{1,60})\s*:\s*")
RUSSIAN = re.compile(
    r"\b(?:потому что|я буду|мы были|у меня|вы знаете|в общем|значит|"
    r"конечно|который|чтобы|говорить|здравствуйте|по обычаю|знаменитый охотник)\b", re.I
)


@dataclass
class Unit:
    source_number: str
    text: str
    speaker_label: str
    flags: tuple[str, ...]


def rendered_text(element):
    pieces = [element.text or ""]
    for child in element:
        if child.tag == TEXT + "s":
            pieces.append(" " * int(child.get(TEXT + "c", 1)))
        elif child.tag in {TEXT + "tab", TEXT + "line-break"}:
            pieces.append(" ")
        elif child.tag in {TEXT + "span", TEXT + "a"}:
            pieces.append(rendered_text(child))
        pieces.append(child.tail or "")
    return "".join(pieces)


def format_tokens(tokens):
    text = " ".join(filter(None, tokens))
    text = re.sub(r"\s+([,.;:!?%)»\]])", r"\1", text)
    return re.sub(r"([«\[(])\s+", r"\1", text)


def unique_blocks(blocks):
    seen = set()
    for block in blocks:
        key = tuple(block)
        if key and key not in seen:
            yield from block
            seen.add(key)


def mark_and_split(phrases, consultants):
    known = {
        word.casefold() for name in consultants
        for word in re.findall(r"[^\W\d_]+", name)
    }
    labels = Counter(
        match["label"].strip() for _, text in phrases
        if (match := LABEL.match(text)) and len(match["label"].split()) <= 3
    )
    active = ""
    output = []
    for number, text in phrases:
        flags = []
        match = LABEL.match(text)
        if match:
            label = match["label"].strip()
            words = re.findall(r"[^\W\d_]+", label)
            if ((len(words) <= 3 and any(word.casefold() in known for word in words))
                    or (labels[label] > 1 and words and all(word[0].isupper() for word in words))
                    or re.fullmatch(r"[A-ZА-ЯЁ]{1,4}\d*|[A-ZА-ЯЁ]\.|\d+", label)
                    or re.fullmatch(r"диктор|ведущ[а-я]+|голос\s*\d*|кто-то|неизвестн[а-я]+", label, re.I)):
                active = label
                text = text[match.end():]
            else:
                flags.append("possible_speaker_label")
                active = ""
        if re.search(r"\[|\]|\(\(|\(\?\)|\?\?+|\*|�|\bнрзб\b|\(неразб", text, re.I):
            flags.append("uncertain_source_text")
        if RUSSIAN.search(text) or (
            not re.search(r"[æÆӕӔ]", text) and len(re.findall(r"[а-яё]+", text, re.I)) >= 3
        ):
            flags.append("possible_russian")
        if text:
            label = active
            if not label and len(consultants) == 1 and not labels:
                label = consultants[0]
            output.append(Unit(number, text, label, tuple(flags)))
    return output


def extract_odt(path, consultants=()):
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("content.xml"))
    blocks, phrases = [], []
    for paragraph in root.iter(TEXT + "p"):
        style = paragraph.get(STYLE)
        if style == "Interlin_Title" and phrases:
            blocks.append(phrases)
            phrases = []
        if style != "Interlin_Words":
            continue
        tokens, number = [], ""
        for element in paragraph.iter(TEXT + "p"):
            style = element.get(STYLE, "")
            if style == "Interlin_Phrase_Number":
                number = rendered_text(element).strip()
            elif style in {"Interlin_Base_os", "Interlin_Baseline"}:
                tokens.append(rendered_text(element).strip())
        text = format_tokens(tokens)
        if text:
            phrases.append((number, text))
    blocks.append(phrases)
    phrases = list(unique_blocks(blocks))
    if not phrases:
        raise ValueError("No FLEx surface tier (Interlin_Words / Interlin_Base_os)")
    return mark_and_split(phrases, consultants)


def extract_pdf(path, consultants=()):
    """Use the coordinates of the FLEx surface tier to recover punctuation."""
    from pypdf import PdfReader

    blocks, phrases = [], []
    number = ""
    chunks = []
    for page in PdfReader(path).pages:
        rows = {}

        def visit(text, cm, tm, font, size):
            if font and text.strip() and size >= 9:
                # FLEx emits separate positioned text for each cell.
                x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
                y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
                bold = "bold" in str(font.get("/BaseFont", "")).lower()
                rows.setdefault(round(y, 1), []).append((x, text.strip(), bold, size))

        page.extract_text(visitor_text=visit)
        for _, row in sorted(rows.items(), reverse=True):
            line = sorted(row, key=lambda cell: cell[0])
            if any(bold and size >= 14 for _, _, bold, size in line):
                if number and chunks:
                    phrases.append((number, " ".join(chunks)))
                if phrases:
                    blocks.append(phrases)
                phrases, number, chunks = [], "", []
                continue
            if not any(bold for _, _, bold, _ in line):
                if number and chunks and len(line) == 1 and re.fullmatch(r"[.!?…]+", line[0][1]):
                    chunks.append(line[0][1])
                continue
            _, first, bold, _ = line[0]
            if not bold and re.fullmatch(NUMBER, first):
                if number and chunks:
                    phrases.append((number, " ".join(chunks)))
                if phrases and first == phrases[0][0]:
                    blocks.append(phrases)
                    phrases = []
                number, chunks = first, []
                line = line[1:]
            if number:
                chunks.extend(text for _, text, bold, _ in line
                              if bold or re.fullmatch(r"[^\w\s]+", text))
    if number and chunks:
        phrases.append((number, " ".join(chunks)))
    blocks.append(phrases)
    phrases = list(unique_blocks(blocks))
    if not phrases:
        raise ValueError("PDF does not expose a numbered bold FLEx surface tier")
    return mark_and_split(
        [(number, format_tokens(text.split())) for number, text in phrases],
        consultants,
    )
