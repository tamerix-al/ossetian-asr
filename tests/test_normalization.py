import pytest

from ossetian_asr import normalize_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  «ÆЗ»—ДÆ\tБОН!\n", "ӕз дӕ бон"),
        ("æ Æ ӕ Ӕ Ҕ", "ӕ ӕ ӕ ӕ ҕ"),
        ("Ӕ А Е Ё Straße", "ӕ а е ё strasse"),
        ("А\u0301+１２🙂٣", "а\u0301 １２ ٣"),
        ("\ufeffД\u200bÆ\u200d БО\u2060Н\u00ad\u202e\x00", "дӕ бон"),
        ("Е\u200d\u0308", "ё"),
        ("\u200b\u2060\ufeff", ""),
        ("И\u0306, Е\u0308", "й ё"),
        ("УÆ\u00a0БОН\t\nХОРЗ", "уӕ бон хорз"),
        (" …!? ", ""),
    ],
)
def test_normalize_text(text, expected):
    assert normalize_text(text) == expected
