"""Create and independently validate the competition's flat results ZIP."""

import math
import os
import stat
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from torch import Tensor

_MAX_BOXES = 100
_CLASSES = {str(i) for i in range(12)}


def _expected(path: Path, stems: Sequence[str]) -> set[str]:
    if path.name != "results.zip":
        raise ValueError("the submission must be named results.zip")
    expected = set(stems)
    if len(expected) != len(stems):
        raise ValueError("duplicate expected image stems")
    for stem in expected:
        if not stem or stem in {".", ".."} or any(c in stem for c in "/\\:\0\r\n"):
            raise ValueError(f"unsafe image stem: {stem!r}")
    return expected


def _encode(boxes: Tensor, labels: Tensor, scores: Tensor, width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or labels.shape != (len(boxes),):
        raise ValueError("expected boxes of shape [N, 4] and labels of shape [N]")
    if scores.shape != labels.shape:
        raise ValueError("expected one score per box")

    rows = []
    for box, label, score in zip(boxes.tolist(), labels.tolist(), scores.tolist(), strict=True):
        if not all(math.isfinite(x) for x in box) or not 0 <= score <= 1:
            continue
        if not 0 <= label < 12 or int(label) != label:
            continue
        x1, y1, x2, y2 = box
        x1, x2 = max(x1, 0), min(x2, width)
        y1, y2 = max(y1, 0), min(y2, height)
        if x2 <= x1 or y2 <= y1:
            continue
        rows.append((score, int(label), (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                     (x2 - x1) / width, (y2 - y1) / height))
    rows.sort(key=lambda row: row[0], reverse=True)
    return "".join(
        f"{label} {cx:.17g} {cy:.17g} {w:.17g} {h:.17g} {score:.17g}\n"
        for score, label, cx, cy, w, h in rows[:_MAX_BOXES]
    )


def write_results(
    path: Path,
    detections: Iterable[tuple[str, Tensor, Tensor, Tensor, int, int]],
    stems: Sequence[str],
) -> None:
    """Publish a complete archive or leave an existing submission untouched."""
    remaining = _expected(path, stems)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with ZipFile(staged, "x", compression=ZIP_DEFLATED) as archive:
            for stem, boxes, labels, scores, width, height in detections:
                if stem not in remaining:
                    raise ValueError(f"duplicate or unexpected detection stem: {stem!r}")
                remaining.remove(stem)
                archive.writestr(f"{stem}.txt", _encode(boxes, labels, scores, width, height))
        if remaining:
            raise ValueError(f"missing detections for {len(remaining)} images: {min(remaining)!r}")
        check_results(staged, stems)
        os.replace(staged, path)


def check_results(path: Path, stems: Sequence[str]) -> None:
    """Raise on malformed ZIPs, incomplete coverage, or invalid prediction rows."""
    remaining = {f"{stem}.txt" for stem in _expected(path, stems)}
    with ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.orig_filename
            if name not in remaining:
                raise ValueError(f"unexpected or duplicate submission member: {name!r}")
            remaining.remove(name)
            kind = stat.S_IFMT(info.external_attr >> 16)
            if kind not in (0, stat.S_IFREG) or info.file_size > 64 * 1024:
                raise ValueError(f"invalid file type or excessive file size: {name!r}")
            lines = archive.read(info).decode("ascii").splitlines()
            if len(lines) > _MAX_BOXES:
                raise ValueError(f"too many boxes: {name!r}")
            previous = 1.0
            for n, line in enumerate(lines, start=1):
                fields = line.split()
                if len(fields) != 6 or fields[0] not in _CLASSES:
                    raise ValueError(f"{name}:{n}: expected class 0..11 and five numbers")
                cx, cy, w, h, score = map(float, fields[1:])
                if not (0 <= score <= previous and 0 <= cx <= 1 and 0 <= cy <= 1
                        and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"{name}:{n}: invalid box, confidence, or ordering")
                # Permit only float roundoff at a clipped image edge.
                eps = math.ulp(1.0)
                if (cx - w / 2 < -eps or cy - h / 2 < -eps or cx + w / 2 > 1 + eps
                        or cy + h / 2 > 1 + eps):
                    raise ValueError(f"{name}:{n}: box extends beyond the frame")
                previous = score
    if remaining:
        raise ValueError(f"missing {len(remaining)} prediction files: {min(remaining)!r}")
