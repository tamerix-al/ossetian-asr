import csv
import tarfile
from collections.abc import Callable, Collection
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from typing import BinaryIO

SPLITS = ("train", "dev", "test")


def _read_splits(
    files: Collection[PurePosixPath],
    open_file: Callable[[PurePosixPath], BinaryIO],
    selected_splits: tuple[str, ...],
) -> tuple[dict[str, list[dict[str, str]]], dict[PurePosixPath, PurePosixPath]]:
    roots = {
        path.parent
        for path in files
        if path.name == "train.tsv"
        and all(path.parent / f"{split}.tsv" in files for split in SPLITS)
    }
    ossetian_roots = {root for root in roots if root.name == "os"}
    candidates = ossetian_roots or roots
    if len(candidates) != 1:
        raise ValueError("Expected one corpus folder containing train.tsv, dev.tsv and test.tsv")
    root = candidates.pop()

    splits = {}
    for split in selected_splits:
        metadata_path = root / f"{split}.tsv"
        with TextIOWrapper(open_file(metadata_path), encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t", strict=True)
            if not {"client_id", "path", "sentence"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{metadata_path}: expected client_id, path and sentence columns")
            rows = []
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{metadata_path}:{reader.line_num}: invalid column count")
                rows.append(row)
            splits[split] = rows
    clips = root / "clips"
    return splits, {path.relative_to(clips): path for path in files if path.is_relative_to(clips)}


def load_common_voice(
    source: str | Path,
) -> tuple[dict[str, list[dict[str, str]]], set[PurePosixPath]]:
    """Return split metadata and the available paths relative to clips/."""
    with open_common_voice(source) as (splits, clips, _):
        return splits, set(clips)


def clip_path(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if (
        not path.parts or path.is_absolute() or ".." in path.parts
        or "\\" in name or ":" in name or "\x00" in name
    ):
        return None
    return path


@contextmanager
def open_common_voice(source: str | Path, selected_splits: tuple[str, ...] = SPLITS):
    """Provide metadata and access to clips while the corpus is open."""
    source = Path(source)
    if source.is_dir():
        files = {
            PurePosixPath(path.relative_to(source).as_posix())
            for path in source.rglob("*")
            if path.is_file()
        }
        def open_file(path: PurePosixPath) -> BinaryIO:
            return (source / path).open("rb")

        splits, clips = _read_splits(files, open_file, selected_splits)
        yield splits, clips, open_file
        return

    with tarfile.open(source, "r:gz") as archive:
        members = {
            PurePosixPath(member.name): member for member in archive if member.isfile()
        }

        def open_member(path: PurePosixPath) -> BinaryIO:
            stream = archive.extractfile(members[path])
            if stream is None:
                raise ValueError(f"Cannot read {path} from the archive")
            return stream

        splits, clips = _read_splits(members.keys(), open_member, selected_splits)
        yield splits, clips, open_member
