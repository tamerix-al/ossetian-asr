import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text for WER and CER while preserving letter distinctions."""
    text = unicodedata.normalize("NFC", text).casefold().replace("æ", "ӕ")
    characters = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in "LM" or char.isdigit():
            characters.append(char)
        elif char.isspace() or category[0] in "PS":
            characters.append(" ")
    return unicodedata.normalize("NFC", " ".join("".join(characters).split()))
