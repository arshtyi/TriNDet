"""Train from scratch, select by holdout AP, and run offline inference."""

import csv
import math
import random
from collections import Counter
from pathlib import Path
from time import monotonic
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models.detection import FCOS

from .data import Frames, cache_edge, is_full
from .focus import FocusFrames
from .metrics import BoxAP
from .model import build_model
from .regions import RegionDetector
from .views import fuse_views

Sample = tuple[Tensor, dict[str, Tensor], str]
Detector = FCOS | RegionDetector


def _collate(samples: list[Sample]) -> list[Sample]:
    return samples


def _loader(
    frames: Frames, batch: int, workers: int, device: torch.device, shuffle: bool = False,
    sampler: WeightedRandomSampler | None = None,
):
    return DataLoader(
        frames,
        batch_size=batch,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        collate_fn=_collate,
    )


def _device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; check the WSL driver and CUDA PyTorch build")
        print(f"Device: {torch.cuda.get_device_name(device)}; torch {torch.__version__}", flush=True)
    return device


def _images(samples: list[Sample], device: torch.device) -> list[Tensor]:
    return [img.to(device, non_blocking=True) for img, _, _ in samples]


def _infer(model: Detector, loader: DataLoader, device: torch.device, flip: bool = False):
    model.eval()
    with torch.inference_mode():
        for samples in loader:
            images = _images(samples, device)
            outputs = model(images)
            if flip:
                outputs = fuse_views(images, outputs, model([im.flip(-1) for im in images]), reflected=True)
            yield from zip(samples, outputs, strict=True)


def _evaluate(model: Detector, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    metric = BoxAP()
    for (_, target, _), output in _infer(model, loader, device):
        metric.add(target, output)
    return metric.compute()


def _save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _rare_frame_sampler(frames: Frames) -> WeightedRandomSampler:
    classes = [{row[0] for row in frames.annotations[s]} for s in frames.stems]
    frequency = Counter(c for group in classes for c in group)
    weights = [
        max([1.0, *(min(3.0, math.sqrt(0.1 * len(frames) / frequency[c])) for c in group)])
        for group in classes
    ]
    return WeightedRandomSampler(weights, len(frames), replacement=True)


def _load(weights: Path, edge: int, full: bool, score: float, device: torch.device):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["full"] != full:
        raise ValueError("Checkpoint and cache must match in dataset scope")
    model: Detector
    match config.get("stage"):
        case "regions":
            model = RegionDetector(edge, score)
        case None | "detail":
            model = build_model(edge, score)
        case stage:
            raise ValueError(f"Unsupported checkpoint stage: {stage}")
    model.load_state_dict(checkpoint["model"])
    return model.to(device), config


def train(
    cache: Path,
    run: Path,
    epochs: int,
    batch: int,
    workers: int,
    device_name: str,
    lr: float,
    seed: int,
    resume: bool,
    *,
    init_from: Path | None = None,
    regions: bool = False,
) -> None:
    device = _device(device_name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    edge = cache_edge(cache)
    train_set = FocusFrames(cache) if regions else Frames(cache, "train", augment=True)
    val_set = Frames(cache, "val")
    if regions and init_from is None:
        raise ValueError("Region training requires --init-from with an official-split FCOS")
    train_loader = _loader(
        train_set, batch, workers, device, shuffle=not regions,
        sampler=_rare_frame_sampler(train_set) if regions else None,
    )
    val_loader = _loader(val_set, batch, workers, device)
    steps = len(train_loader)
    config = {
        "long_edge": edge,
        "full": is_full(cache),
        "epochs": epochs,
        "batch": batch,
        "lr": lr,
        "seed": seed,
        "train_stems": train_set.stems,
        "val_stems": val_set.stems,
    }
    if init_from is not None:
        config["stage"] = "detail"
    run.mkdir(parents=True, exist_ok=True)
    if not resume and any(run.iterdir()):
        raise FileExistsError(f"Run directory not empty: {run}. Use --resume or a new --run.")
    model: Detector
    if regions:
        config["stage"] = "regions"
        model = RegionDetector(edge)
    else:
        model = build_model(edge)
    if init_from is not None and not resume:
        base = torch.load(init_from, map_location="cpu", weights_only=True)
        source = base["config"]
        if source.get("stage") not in {None, "detail"} or any(
            source[k] != config[k] for k in ("full", "train_stems", "val_stems")
        ):
            raise ValueError("Initialization needs an FCOS trained on the exact same split")
        if isinstance(model, RegionDetector):
            model.load_fcos(base["model"])
        else:
            model.load_state_dict(base["model"])
        del base
    model.to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.97)) if regions else None
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    start, best = 0, -1.0
    if resume:
        last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if last["config"] != config:
            raise ValueError("Resume requires the same split, size, epochs, batch, seed and LR")
        model.load_state_dict(last["model"])
        if ema is not None:
            ema.load_state_dict(last["ema"])
        optimizer.load_state_dict(last["optimizer"])
        start, best = last["epoch"], last["best_map"]
        if start >= epochs:
            print(f"Already finished {epochs} epochs: {run}")
            return
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    total = steps * epochs
    warmup = min(3 * steps, max(1, total // 10))
    print(
        f"train={len(train_set)} val={len(val_set)} edge={edge} batch={batch} "
        f"epochs={epochs} bf16={amp}", flush=True,
    )
    with (run / "metrics.csv").open("a" if resume else "w", newline="") as f:
        log = csv.writer(f)
        if not resume:
            log.writerow(["epoch", "train_loss", "map50_95", "map50", "seconds"])
        for epoch in range(start, epochs):
            then = monotonic()
            model.train()
            loss_sum = torch.zeros((), device=device)
            for i, samples in enumerate(train_loader):
                step = epoch * steps + i
                if step < warmup:
                    factor = max(0.05, (step + 1) / warmup)
                else:
                    progress = (step - warmup) / max(1, total - warmup - 1)
                    factor = 0.05 + 0.475 * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = lr * factor
                targets = [
                    {k: v.to(device, non_blocking=True) for k, v in target.items()}
                    for _, target, _ in samples
                ]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    parts = model(_images(samples, device), targets)
                    loss = torch.stack(list(parts.values())).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
                optimizer.step()
                if ema is not None and (i % 4 == 0 or i + 1 == steps):
                    ema.update_parameters(model)
                loss_sum += loss.detach()
                if (i + 1) % 100 == 0:
                    print(f"epoch={epoch + 1} step={i + 1}/{steps} loss={loss_sum.item() / (i + 1):.4f}", flush=True)
            selected = cast(Detector, ema.module) if ema is not None else model
            ap, ap50 = _evaluate(selected, val_loader, device)
            loss_value = loss_sum.item() / steps
            payload: dict[str, Any] = {
                "epoch": epoch + 1, "model": model.state_dict(), "config": config,
            }
            if ap > best:
                best = ap
                _save({**payload, "model": selected.state_dict(), "best_map": best}, run / "best.pt")
            if ema is not None:
                payload["ema"] = ema.state_dict()
            _save({**payload, "best_map": best, "optimizer": optimizer.state_dict()}, run / "last.pt")
            elapsed = monotonic() - then
            log.writerow([epoch + 1, loss_value, ap, ap50, round(elapsed, 2)])
            f.flush()
            print(
                f"epoch={epoch + 1}/{epochs} loss={loss_value:.4f} "
                f"val_mAP={ap:.4f} AP50={ap50:.4f} best={best:.4f} time={elapsed:.1f}s",
                flush=True,
            )
