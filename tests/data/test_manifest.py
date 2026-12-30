import random
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from bulwark.config import SplitFractions
from bulwark.data.manifest import (
    IMAGE_SUFFIXES,
    ManifestRow,
    assign_splits,
    manifest_hash,
    read_manifest,
    scan_images,
    write_manifest,
)

DEFAULT_FRACTIONS = SplitFractions(train=0.6, val=0.2, test=0.2)


def make_rows(count: int, start: int = 0) -> list[ManifestRow]:
    return [
        ManifestRow(path=f"img/{i:05d}.png", label=i % 2, source="src", generator="gen")
        for i in range(start, start + count)
    ]


def split_of(splits: dict[str, list[ManifestRow]]) -> dict[str, str]:
    return {row.path: name for name, rows in splits.items() for row in rows}


# --- suffixes and scanning --------------------------------------------------------------------


def test_image_suffixes() -> None:
    assert {suffix.lower() for suffix in IMAGE_SUFFIXES} == {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
    }


@pytest.fixture
def image_tree(tmp_path: Path, write_png: Callable[..., Path]) -> Path:
    for relpath in [
        "real/a.png",
        "real/c.WebP",
        "real/d.jpeg",
        "real/e.BMP",
        "real/sub/b.JPG",
        "real/sub/deeper/f.jpg",
        "fake/x.png",
    ]:
        write_png(relpath, (4, 4))
    (tmp_path / "real" / "notes.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / "real" / "archive.png.zip").write_bytes(b"")
    return tmp_path


def test_scan_images_is_recursive_sorted_and_case_insensitive(image_tree: Path) -> None:
    rows = scan_images(image_tree / "real", image_tree, label=0, source="s", generator="g")
    assert [row.path for row in rows] == [
        "real/a.png",
        "real/c.WebP",
        "real/d.jpeg",
        "real/e.BMP",
        "real/sub/b.JPG",
        "real/sub/deeper/f.jpg",
    ]


def test_scan_images_paths_are_relative_to_root(image_tree: Path) -> None:
    rows = scan_images(image_tree / "real", image_tree / "real", label=0, source="s", generator="g")
    assert rows[0].path == "a.png"
    assert "sub/b.JPG" in [row.path for row in rows]


def test_scan_images_uses_posix_paths(image_tree: Path) -> None:
    rows = scan_images(image_tree / "real", image_tree, label=0, source="s", generator="g")
    assert all("\\" not in row.path for row in rows)


def test_scan_images_stamps_label_source_and_generator(image_tree: Path) -> None:
    rows = scan_images(image_tree / "fake", image_tree, label=1, source="lab", generator="sdxl")
    assert rows == [ManifestRow(path="fake/x.png", label=1, source="lab", generator="sdxl")]


def test_scan_images_of_empty_directory_is_empty(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert scan_images(tmp_path / "empty", tmp_path, label=0, source="s", generator="g") == []


def test_scan_images_raises_for_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_images(tmp_path / "nope", tmp_path, label=0, source="s", generator="g")


# --- CSV I/O ----------------------------------------------------------------------------------


def test_manifest_round_trips_through_csv(tmp_path: Path) -> None:
    rows = make_rows(5)
    path = tmp_path / "manifest.csv"
    write_manifest(rows, path)
    assert read_manifest(path) == rows


def test_write_manifest_writes_expected_header(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    write_manifest(make_rows(1), path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "path,label,source,generator"


def test_read_manifest_gives_integer_labels(tmp_path: Path) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text("path,label,source,generator\na.png,1,s,g\nb.png,0,s,g\n", encoding="utf-8")
    assert [row.label for row in read_manifest(path)] == [1, 0]


@pytest.mark.parametrize(
    "header",
    ["path,label,source", "path,source,label,generator", "file,label,source,generator"],
)
def test_read_manifest_rejects_wrong_header(tmp_path: Path, header: str) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text(f"{header}\na.png,1,s,g\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(path)


@pytest.mark.parametrize("label", ["2", "-1", "fake"])
def test_read_manifest_rejects_label_outside_zero_one(tmp_path: Path, label: str) -> None:
    path = tmp_path / "manifest.csv"
    path.write_text(f"path,label,source,generator\na.png,{label},s,g\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(path)


# --- assign_splits ----------------------------------------------------------------------------


def test_assign_splits_returns_the_three_splits() -> None:
    assert set(assign_splits(make_rows(20), DEFAULT_FRACTIONS, seed=0)) == {"train", "val", "test"}


def test_assign_splits_partitions_the_rows() -> None:
    rows = make_rows(200)
    splits = assign_splits(rows, DEFAULT_FRACTIONS, seed=0)
    assigned = [row for split in splits.values() for row in split]
    assert sorted(assigned, key=lambda row: row.path) == rows


def test_assign_splits_sorts_each_split_by_path() -> None:
    rows = make_rows(100)
    random.Random(0).shuffle(rows)
    for split in assign_splits(rows, DEFAULT_FRACTIONS, seed=0).values():
        assert [row.path for row in split] == sorted(row.path for row in split)


def test_assign_splits_is_independent_of_row_order() -> None:
    rows = make_rows(300)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert assign_splits(shuffled, DEFAULT_FRACTIONS, seed=4) == assign_splits(
        rows, DEFAULT_FRACTIONS, seed=4
    )


def test_assign_splits_never_moves_existing_rows_when_rows_are_added() -> None:
    rows = make_rows(300)
    before = split_of(assign_splits(rows, DEFAULT_FRACTIONS, seed=2))
    after = split_of(assign_splits(rows + make_rows(200, start=300), DEFAULT_FRACTIONS, seed=2))
    assert {path: after[path] for path in before} == before


def test_assign_splits_is_repeatable() -> None:
    rows = make_rows(100)
    first = assign_splits(rows, DEFAULT_FRACTIONS, seed=9)
    assert assign_splits(rows, DEFAULT_FRACTIONS, seed=9) == first


def test_assign_splits_depends_on_seed() -> None:
    rows = make_rows(200)
    first = split_of(assign_splits(rows, DEFAULT_FRACTIONS, seed=0))
    second = split_of(assign_splits(rows, DEFAULT_FRACTIONS, seed=1))
    assert first != second


def test_assign_splits_approximates_fractions_on_many_rows() -> None:
    rows = make_rows(5000)
    fractions = SplitFractions(train=0.7, val=0.2, test=0.1)
    splits = assign_splits(rows, fractions, seed=0)
    assert len(splits["train"]) / 5000 == pytest.approx(0.7, abs=0.03)
    assert len(splits["val"]) / 5000 == pytest.approx(0.2, abs=0.03)
    assert len(splits["test"]) / 5000 == pytest.approx(0.1, abs=0.03)


def test_assign_splits_puts_everything_in_a_split_of_fraction_one() -> None:
    rows = make_rows(50)
    splits = assign_splits(rows, SplitFractions(train=0.0, val=0.0, test=1.0), seed=0)
    assert (len(splits["train"]), len(splits["val"]), splits["test"]) == (0, 0, rows)


def test_assign_splits_of_no_rows_gives_empty_splits() -> None:
    assert assign_splits([], DEFAULT_FRACTIONS, seed=0) == {"train": [], "val": [], "test": []}


# --- manifest_hash ----------------------------------------------------------------------------


def test_manifest_hash_is_12_hex_characters() -> None:
    assert re.fullmatch(r"[0-9a-f]{12}", manifest_hash(make_rows(10)))


def test_manifest_hash_ignores_row_order() -> None:
    rows = make_rows(30)
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    assert manifest_hash(shuffled) == manifest_hash(rows)


def test_manifest_hash_changes_with_content() -> None:
    rows = make_rows(10)
    changed = [*rows[:-1], ManifestRow(path=rows[-1].path, label=0, source="src", generator="gen")]
    assert manifest_hash(changed) != manifest_hash(rows)


def test_manifest_hash_changes_when_a_row_is_added() -> None:
    assert manifest_hash(make_rows(11)) != manifest_hash(make_rows(10))
