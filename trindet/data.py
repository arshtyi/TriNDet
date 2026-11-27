"""Prepare aligned official frames once; train from local uint8 RGB/IR/depth arrays."""

import json
import math
import random
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

_Box = tuple[int, float, float, float, float]
_Index = dict[str, dict[str, str]]
_CLASSES = 12
_SEED = 2026


def _index(archive: ZipFile, labeled: bool) -> _Index:
    folders = ("visible", "infrared", "depth", "labels") if labeled else ("visible", "infrared", "depth")
    index: _Index = {name: {} for name in folders}
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        folder = str(path.parent)
        suffixes = (".txt",) if folder == "labels" else (".png", ".jpg", ".jpeg")
        if (
            folder not in index
            or path.suffix.lower() not in suffixes
            or not path.stem.isascii()
            or not path.stem.replace("_", "").isalnum()
        ):
            raise ValueError(f"Unexpected member in {archive.filename}: {info.filename}")
        if path.stem in index[folder]:
            raise ValueError(f"Ambiguous stem in {archive.filename}: {folder}/{path.stem}")
        index[folder][path.stem] = info.filename
    stems = index["visible"].keys()
    expected = 2000 if labeled else 1000
    if len(stems) != expected or any(members.keys() != stems for members in index.values()):
        raise ValueError(f"Expected {expected} aligned frames in {archive.filename}")
    return index


def _sample(index: _Index, limit: int | None) -> list[str]:
    stems = sorted(index["visible"])
    if limit is None or limit >= len(stems):
        return stems
    # Smoke subsets deliberately cover both depth storage formats, not just the first IDs.
    rng = random.Random(_SEED)
    rng.shuffle(stems)
    groups: dict[str, list[str]] = {}
    for stem in stems:
        groups.setdefault(PurePosixPath(index["depth"][stem]).suffix.lower(), []).append(stem)
    selected: list[str] = []
    while len(selected) < limit:
        for group in groups.values():
            if group and len(selected) < limit:
                selected.append(group.pop())
    return sorted(selected)


def _labels(data: bytes, stats: Counter[str]) -> list[_Box]:
    boxes: list[_Box] = []
    seen: set[_Box] = set()
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        stats["rows"] += 1
        try:
            category, cx, cy, w, h = line.split()
            label = int(category)
            x, y, width, height = map(float, (cx, cy, w, h))
        except ValueError:
            stats["illegal"] += 1
            continue
        if not 0 <= label < _CLASSES or not all(map(math.isfinite, (x, y, width, height))):
            stats["illegal"] += 1
            continue
        raw = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        left, top, right, bottom = (max(0.0, min(1.0, v)) for v in raw)
        if (left, top, right, bottom) != raw:
            stats["clipped"] += 1
        if right <= left or bottom <= top:
            stats["degenerate"] += 1
            continue
        box = (label, left, top, right, bottom)
        if box in seen:
            stats["duplicate"] += 1
            continue
        seen.add(box)
        boxes.append(box)
    stats["kept"] += len(boxes)
    return boxes


def _holdout(labels: dict[str, list[_Box]]) -> set[str]:
    # Select a seeded random holdout closest to the per-class frame frequencies.
    stems = sorted(labels)
    n = len(stems)
    k = max(2 if n >= 4 else 1, round(n * 0.1))
    presence = np.zeros((n, _CLASSES), dtype=np.int32)
    for i, stem in enumerate(stems):
        for box in labels[stem]:
            presence[i, box[0]] = 1
    total = presence.sum(axis=0)
    expected = total * (k / n)
    rng = np.random.default_rng(_SEED)
    best_score = (float("inf"), float("inf"))
    best: set[str] = set()
    for _ in range(128):
        indices = rng.choice(n, k, replace=False)
        count = presence[indices].sum(axis=0)
        # First keep classes in training and represent all splittable classes on both sides.
        missing = ((count == total) & (total > 0)).sum() + ((count == 0) & (total > 1)).sum()
        error = (((count - expected) ** 2) / np.maximum(expected, 1)).sum()
        score = (float(missing), float(error))
        if score < best_score:
            best_score = score
            best = {stems[i] for i in indices}
    return best


def _depth(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    # Do not pass 16-bit PNGs through convert('L'), which saturates values above 255.
    if image.mode not in ("L", "I", "I;16", "I;16L", "I;16B"):
        image = image.convert("L")
    values = np.asarray(image.resize(size, Image.Resampling.NEAREST))
    valid = values > 0
    out = np.zeros(values.shape, dtype=np.uint8)
    if valid.any():
        positive = values[valid].astype(np.float32)
        lo, hi = np.percentile(positive, (2, 98))
        if hi > lo:
            np.clip(positive, lo, hi, out=positive)
            positive -= lo
            positive *= 254 / (hi - lo)
            out[valid] = np.rint(positive) + 1
        else:
            out[valid] = 128
    return out


def _cache_frame(archive: ZipFile, index: _Index, stem: str, folder: Path, edge: int) -> None:
    with archive.open(index["visible"][stem]) as file, Image.open(file) as image:
        w, h = image.size
        scale = edge / max(w, h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        frame = np.empty((size[1], size[0], 5), dtype=np.uint8)
        frame[:, :, :3] = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR))
    with archive.open(index["infrared"][stem]) as file, Image.open(file) as image:
        frame[:, :, 3] = np.asarray(image.convert("L").resize(size, Image.Resampling.BILINEAR))
    with archive.open(index["depth"][stem]) as file, Image.open(file) as image:
        frame[:, :, 4] = _depth(image, size)
    np.save(folder / f"{stem}.npy", frame, allow_pickle=False)


def prepare(raw: Path, dest: Path, long_edge: int, limit: int | None = None) -> None:
    """Build a new cache. A limit applies separately to each archive and marks a smoke cache."""
    raw, dest = raw.resolve(), dest.resolve()
    protected = [raw, Path(__file__).resolve().parents[1] / "data"]
    protected.extend(p for p in raw.parents if p.name == "data")
    if any(dest.is_relative_to(p) for p in protected):
        raise ValueError("Cache destination must be outside the read-only data directory")
    if long_edge < 1 or (limit is not None and limit < 2):
        raise ValueError("long_edge must be positive and limit must be at least 2")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"Cache destination is not empty: {dest}")
    with (
        ZipFile(raw / "Train2000.zip") as train,
        ZipFile(raw / "Test1000.zip") as test,
        TemporaryDirectory(dir=dest, prefix=".prepare-") as staging,
    ):
        train_idx, test_idx = _index(train, True), _index(test, False)
        if train_idx["visible"].keys() & test_idx["visible"].keys():
            raise ValueError("Official train and test stems must be disjoint")
        train_ids, test_ids = _sample(train_idx, limit), _sample(test_idx, limit)
        stats = Counter(dict.fromkeys(("rows", "clipped", "illegal", "degenerate", "duplicate", "kept"), 0))
        labels = {s: _labels(train.read(train_idx["labels"][s]), stats) for s in train_ids}
        val = _holdout(labels)
        splits = {
            "train": {s: labels[s] for s in train_ids if s not in val},
            "val": {s: labels[s] for s in train_ids if s in val},
            "test": {s: [] for s in test_ids},
        }
        folder = Path(staging) / "frames"
        folder.mkdir()
        for archive, index, stems in ((train, train_idx, train_ids), (test, test_idx, test_ids)):
            for i, stem in enumerate(stems, start=1):
                _cache_frame(archive, index, stem, folder, long_edge)
                if i % 200 == 0:
                    print(f"{Path(str(archive.filename)).name}: {i}/{len(stems)} frames", flush=True)
        for split, annotations in splits.items():
            (folder / f"{split}.json").write_text(json.dumps(annotations), encoding="utf-8")
        manifest = {
            "version": 1,
            "long_edge": long_edge,
            "full": limit is None,
            "limit": limit,
            "counts": {k: len(v) for k, v in splits.items()},
            "label_stats": dict(stats),
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        folder.rename(dest / "frames")
    print(json.dumps(manifest, sort_keys=True))


def _manifest(root: Path) -> dict:
    meta = json.loads((root / "frames" / "manifest.json").read_text(encoding="utf-8"))
    if meta["version"] != 1:
        raise ValueError("Unsupported frame cache version; prepare a fresh cache")
    return meta


def cache_edge(root: Path) -> int:
    return _manifest(root)["long_edge"]


def is_full(root: Path) -> bool:
    try:
        meta = _manifest(root)
    except (FileNotFoundError, KeyError, ValueError):
        return False
    return meta["full"] is True and meta["counts"] == {"train": 1800, "val": 200, "test": 1000}


class Frames(Dataset[tuple[Tensor, dict[str, Tensor], str]]):
    def __init__(self, root: Path, split: str, augment: bool = False) -> None:
        if split not in ("train", "val", "test") or (augment and split != "train"):
            raise ValueError("Expected train, val or test; augmentation is train-only")
        self.folder = root / "frames"
        self.augment = augment
        counts = _manifest(root)["counts"]
        self.annotations = json.loads((self.folder / f"{split}.json").read_text(encoding="utf-8"))
        self.stems: list[str] = list(self.annotations)
        if len(self.stems) != counts[split]:
            raise ValueError(f"Incomplete {split} index")

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor], str]:
        stem = self.stems[index]
        frame = torch.from_numpy(np.load(self.folder / f"{stem}.npy", allow_pickle=False))
        h, w = frame.shape[:2]
        rows = self.annotations[stem]
        boxes = torch.tensor([r[1:] for r in rows], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([r[0] for r in rows], dtype=torch.int64)
        boxes *= boxes.new_tensor([w, h, w, h])
        if self.augment:
            if random.random() < 0.5:
                frame = frame.flip(1)
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            if random.random() < 0.15:
                channels = random.choice((slice(0, 3), slice(3, 4), slice(4, 5)))
                frame[:, :, channels] = 0
        image = frame.permute(2, 0, 1).to(torch.float32, memory_format=torch.contiguous_format)
        return image.div_(255), {"boxes": boxes, "labels": labels}, stem
