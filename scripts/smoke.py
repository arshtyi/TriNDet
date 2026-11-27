"""Exercise real data, optimization, AP selection, checkpoint reload and ZIP export."""

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from trindet.__main__ import BATCH, EDGE, RAW, official_test_stems
from trindet.data import Frames, prepare
from trindet.ensemble import ensemble
from trindet.metrics import BoxAP
from trindet.submission import check_results, write_results
from trindet.views import fuse_views


def submission_edges(root: Path) -> None:
    # Asymmetric clipping makes x/y swaps and incorrect coordinate normalization observable.
    boxes = torch.tensor([[-5, 10, 50, 60]]).repeat(102, 1)
    labels = torch.full((102,), 11)
    scores = torch.linspace(0.1, 1.0, 102)
    stems = ["edge", "empty"]
    path = root / "contract" / "results.zip"
    write_results(path, [
        ("edge", boxes, labels, scores, 100, 50),
        ("empty", boxes[:0], labels[:0], scores[:0], 100, 50),
    ], stems)
    check_results(path, stems)
    with ZipFile(path) as archive:
        rows = archive.read("edge.txt").splitlines()
        assert list(map(float, rows[0].split())) == [11, 0.25, 0.6, 0.5, 0.8, 1.0]
        assert len(rows) == 100 and float(rows[-1].split()[-1]) == scores[2].item()
        assert archive.read("empty.txt") == b""

    truth = {"boxes": boxes[:1].float(), "labels": torch.tensor([0])}
    perfect = BoxAP()
    perfect.add(truth, {**truth, "scores": scores[-1:]})
    assert all(math.isclose(v, 1.0) for v in perfect.compute())
    wrong = BoxAP()
    wrong.add(truth, {"boxes": truth["boxes"], "labels": labels[:1], "scores": scores[-1:]})
    assert wrong.compute() == (0.0, 0.0)


def fusion_geometry() -> None:
    original = {
        "boxes": torch.tensor([[5.0, 8, 25, 16], [5, 8, 25, 16]]),
        "labels": torch.tensor([0, 11]),
        "scores": torch.tensor([0.8, 0.9]),
    }
    flipped = {**original, "boxes": torch.tensor([[75.0, 8, 95, 16], [75, 8, 95, 16]])}
    merged, = fuse_views([torch.zeros(5, 50, 100)], [original], [flipped], reflected=True)
    assert sorted(merged["labels"].tolist()) == [0, 11]
    torch.testing.assert_close(merged["boxes"], original["boxes"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    Path("work").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="smoke-", dir="work") as tmp:
        root = Path(tmp)
        cache, run = root / "cache", root / "run"
        submission_edges(root)
        fusion_geometry()
        prepare(args.raw, cache, EDGE, limit=12)
        train_set, val_set, test_set = (Frames(cache, s) for s in ("train", "val", "test"))
        assert not set(train_set.stems).intersection(val_set.stems)
        assert len(train_set) + len(val_set) == 12 and len(test_set) == 12
        assert set(test_set.stems) <= set(official_test_stems(args.raw))
        for dataset in (train_set, val_set, test_set):
            for image, target, _ in dataset:
                assert image.shape[0] == 5 and image.dtype == torch.float32
                assert target["boxes"].shape == (len(target["labels"]), 4)
        subprocess.run([
            sys.executable, "-m", "trindet", "train", "--epochs", "1", "--batch", str(BATCH),
            "--workers", "2", "--device", args.device, "--cache", str(cache), "--run", str(run),
        ], check=True)
        with (run / "metrics.csv").open() as f:
            row, = csv.DictReader(f)
            assert math.isfinite(float(row["train_loss"])) and float(row["train_loss"]) > 0
            assert 0 <= float(row["map50_95"]) <= 1
        assert (run / "last.pt").is_file()
        detail_run = root / "detail-run"
        detail_cache = root / "detail-cache"
        prepare(args.raw, detail_cache, 1152, limit=12)
        subprocess.run([
            sys.executable, "-m", "trindet", "train", "--epochs", "1", "--batch", "2",
            "--workers", "2", "--device", args.device, "--cache", str(detail_cache),
            "--run", str(detail_run), "--init-from", str(run / "best.pt"),
        ], check=True)
        regions = root / "regions"
        subprocess.run([
            sys.executable, "-m", "trindet", "train", "--epochs", "1", "--batch", str(BATCH),
            "--workers", "2", "--device", args.device, "--cache", str(cache), "--run", str(regions),
            "--regions", "--init-from", str(run / "best.pt"),
        ], check=True)
        output = root / "inference" / "results.zip"
        ensemble((cache, detail_cache), (run / "best.pt", detail_run / "best.pt"),
                 output, 2, 2, args.device, region_weights=regions / "best.pt", subset=True)
        check_results(output, test_set.stems)
        with ZipFile(output) as archive:
            count = sum(len(archive.read(name).splitlines()) for name in archive.namelist())
        if count == 0:
            raise AssertionError("Reloaded ensemble produced no valid detections")
        print(f"Smoke passed: {len(train_set)} train, {len(val_set)} val, "
              f"{len(test_set)} test, {count} valid boxes. Temporary artifacts removed on exit.")


if __name__ == "__main__":
    main()
