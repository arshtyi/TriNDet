"""Local command line for the TriNDet competition pipeline."""

import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .data import prepare
from .engine import train
from .ensemble import ensemble
from .submission import check_results

RAW = Path("data/datasets/404578/Multimodal-Object-Detection")
CACHE = Path("work/cache")
RUN = Path("work/run")
EDGE = 960
BATCH = 4


def _output(value: str) -> Path:
    path = Path(value)
    if path.resolve().is_relative_to(Path("data").resolve()):
        raise argparse.ArgumentTypeError("data/ is read-only")
    return path


def official_test_stems(raw: Path) -> list[str]:
    with ZipFile(raw / "Test1000.zip") as archive:
        stems = [
            p.stem for member in archive.namelist()
            if (p := PurePosixPath(member)).parent == PurePosixPath("visible")
            and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
    if len(stems) != 1000 or len(set(stems)) != 1000:
        raise ValueError("Expected 1000 distinct visible test frames in Test1000.zip")
    return sorted(stems)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    prep = cmds.add_parser("prepare", help="build the cache from the two read-only official ZIPs")
    prep.add_argument("--raw", type=Path, default=RAW)
    prep.add_argument("--cache", type=_output, default=CACHE)
    prep.add_argument("--edge", type=int, default=EDGE, help="maximum cached long edge in pixels")
    fit = cmds.add_parser("train", help="fit from scratch and select on training-set holdout AP")
    infer = cmds.add_parser("predict", help="export predictions from the three-model ensemble")
    evaluate = cmds.add_parser("evaluate", help="measure ensemble AP on the training holdout")
    for cmd in (infer, evaluate):
        cmd.add_argument("--weights", type=Path, default=RUN / "best.pt")
        cmd.add_argument("--detail-cache", type=Path, default=Path("work/detail1440"))
        cmd.add_argument("--detail-weights", type=Path, default=Path("work/adapt1440/best.pt"))
        cmd.add_argument("--region-weights", type=Path, default=Path("work/regions/best.pt"))
    for cmd in (fit, infer, evaluate):
        cmd.add_argument("--cache", type=Path, default=CACHE)
        cmd.add_argument("--batch", type=int, default=BATCH if cmd is fit else 2)
        cmd.add_argument("--workers", type=int, default=4)
        cmd.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    fit.add_argument("--run", type=_output, default=RUN)
    fit.add_argument("--epochs", type=int, default=80)
    fit.add_argument("--lr", type=float, default=0.0005)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--resume", action="store_true", help="continue from the last complete epoch")
    fit.add_argument("--init-from", type=Path, help="initialize trainable FCOS from the same official split")
    fit.add_argument("--regions", action="store_true", help="fit a stride-4 Faster R-CNN with focus crops")
    infer.add_argument("--output", type=_output, default=Path("work/prediction/results.zip"))
    verify = cmds.add_parser("validate", help="independently check results against Test1000.zip")
    verify.add_argument("--raw", type=Path, default=RAW)
    verify.add_argument("--output", type=Path, default=Path("results.zip"))
    args = parser.parse_args()
    match args.command:
        case "prepare":
            if args.edge < 64:
                parser.error("--edge must be at least 64")
            prepare(args.raw, args.cache, args.edge)
        case "train" | "predict" | "evaluate":
            if args.batch < 1 or args.workers < 0:
                parser.error("--batch must be positive and --workers nonnegative")
            if args.command == "train":
                if args.epochs < 1 or not 0 < args.lr < 1 or not 0 <= args.seed < 2**32:
                    parser.error("expected epochs >= 1, 0 < lr < 1 and an unsigned 32-bit seed")
                train(args.cache, args.run, args.epochs, args.batch, args.workers,
                      args.device, args.lr, args.seed, args.resume,
                      init_from=args.init_from, regions=args.regions)
            else:
                output = args.output if args.command == "predict" else None
                ensemble((args.cache, args.detail_cache), (args.weights, args.detail_weights),
                         output, args.batch, args.workers, args.device, region_weights=args.region_weights)
        case "validate":
            check_results(args.output, official_test_stems(args.raw))
            print(f"Validated all 1000 official test filenames and prediction rows: {args.output}")


if __name__ == "__main__":
    main()
