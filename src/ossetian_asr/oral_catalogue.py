"""Discovery and selection for the Ossetic Grammatical Studies catalogues."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup

BASE = "https://www.ossetic-studies.org"
IRON_RU = BASE + "/ru/texts/iron"
IRON_EN = BASE + "/en/texts/iron"
DIGOR = BASE + "/ru/texts/digor"
HOSTS = {"www.ossetic-studies.org", "ossetic-studies.org", "mail.ossetic-studies.org"}
AUDIO = {".wav", ".mp3"}
FORMATS = AUDIO | {".odt", ".pdf"}
CORRECTED_LINKS = {
    "/corpus/iron/wolf-woman-ru..odt": "/corpus/iron/wolf-woman-ru.odt",
}
TSKHINVAL = re.compile(
    r"цхинвал|т[сш]хинвал|ч[ъу]?реба|ст[аæӕ]линир|"
    r"(?:tskh|tsh(?:kh?)?|tsch|zch|ch|cx)inval|tschinwal|zchinwal|"
    r"(?:t?ch|čh)reba|stalinir|ცხინვალ|სტალინირ", re.I
)
NON_IRON = re.compile(r"дигорск|digor|уаллагком|wallagkom|kudar|кудар", re.I)
LOCATIONS = {
    "Даргавс": r"даргавс|даргъæвс|даргъӕвс|dargav[sz]|dargaws|დარგავს",
    "Гизель": r"гизел|гизæл|гизӕл|g[ui]zel|გიზელ",
    "Алагир": r"алагир|alagir|alaghir|ალაგირ",
}


def stable_id(prefix, key):
    return prefix + "_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


def asset_key(url):
    return unquote(urlsplit(url).path)


def extension(url):
    return PurePosixPath(asset_key(url)).suffix.lower()


def document_key(url):
    return re.sub(r"[-_](ru|en)$", "", PurePosixPath(asset_key(url)).stem.rstrip("."), flags=re.I)


def asset_allowed(url):
    parts = urlsplit(url)
    path = PurePosixPath(asset_key(url))
    return (
        parts.scheme in {"http", "https"} and parts.hostname in HOSTS
        and path.parts[:3] == ("/", "corpus", "iron") and ".." not in path.parts
        and extension(url) in FORMATS and not TSKHINVAL.search(str(path))
        and not NON_IRON.search(str(path))
    )


@dataclass(frozen=True)
class Entry:
    source_url: str
    title: str
    consultants: tuple[str, ...]
    section: str
    assets: tuple[str, ...]

    @property
    def audio(self):
        return tuple(url for url in self.assets if extension(url) in AUDIO)

    @property
    def documents(self):
        return tuple(url for url in self.assets if extension(url) in {".odt", ".pdf"})


def parse_catalogue(html, source_url):
    soup = BeautifulSoup(html.decode("utf-8-sig", errors="replace"), "html.parser")
    if not soup.find("body") or not re.search(rb"</html\s*>", html, re.I):
        raise ValueError(f"Incomplete HTML: {source_url}")
    entries = []
    for table in soup.find_all("table"):
        previous = table.find_previous_sibling()
        section = previous.get_text(" ", strip=True) if previous else ""
        for row in table.find_all("tr"):
            cells = row.find_all(["td", "th"], recursive=False)
            if len(cells) < 3:
                continue
            assets = []
            for link in row.find_all("a", href=True):
                url = urljoin(source_url, link["href"]).split("#", 1)[0]
                if urlsplit(url).hostname in HOSTS and asset_key(url) in CORRECTED_LINKS:
                    url = urljoin(source_url, CORRECTED_LINKS[asset_key(url)])
                if extension(url) in FORMATS:
                    assets.append(url)
            if not assets:
                continue
            title = cells[0].get_text(" ", strip=True)
            names = tuple(
                name.strip() for name in re.split(r"[,;\n]+", cells[1].get_text("\n", strip=True))
                if name.strip()
            )
            entries.append(Entry(source_url, title, names, section, tuple(dict.fromkeys(assets))))
    if not entries:
        raise ValueError(f"No catalogue entries: {source_url}")
    return entries


def classify(entry):
    evidence = " ".join((entry.section, entry.title, *map(asset_key, entry.assets)))
    if TSKHINVAL.search(evidence) or re.search(r"medoeva|медоева", evidence, re.I):
        return "", "tskhinval"
    if entry.source_url == DIGOR or NON_IRON.search(evidence):
        return "", "non_iron"
    if not all(map(asset_allowed, entry.assets)):
        return "", "unverified_asset"
    if re.search(r"одноклассники|classmates", entry.title, re.I):
        return "", "unknown_recording_location"
    locations = [name for name, pattern in LOCATIONS.items() if re.search(pattern, entry.section, re.I)]
    if len(locations) == 1:
        return locations[0], ""
    return "", "unknown_recording_location"
