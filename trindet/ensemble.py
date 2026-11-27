"""Fuse flip-augmented detectors at their respective training resolutions."""

from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

from .data import Frames, cache_edge, is_full
from .engine import _device, _infer, _load, _loader
from .metrics import BoxAP
from .submission import write_results
from .views import fuse_views


def ensemble(
    caches: tuple[Path, Path], weights: tuple[Path, Path], output: Path | None,
    batch: int, workers: int, device_name: str,
    *, region_weights: Path, subset: bool = False,
) -> None:
    split = "val" if output is None else "test"
    device = _device(device_name)
    streams = []
    stems = None
    sources = list(zip(caches, weights, strict=True))
    sources.append((caches[0], region_weights))
    for cache, checkpoint in sources:
        full = is_full(cache)
        if not full and not subset:
            raise ValueError("Expected a full official cache")
        edge = cache_edge(cache)
        model, config = _load(checkpoint, edge, full, 0.01, device)
        if edge != config["long_edge"] or config["val_stems"] != Frames(cache, "val").stems:
            raise ValueError("Cache does not match checkpoint resolution or holdout")
        frames = Frames(cache, split)
        if stems is not None and stems != frames.stems:
            raise ValueError("Frame order differs between caches")
        stems = frames.stems
        streams.append(_infer(model, _loader(frames, batch, workers, device), device, flip=True))
    assert stems is not None
    metric = BoxAP()

    def detections() -> Iterator[tuple[str, Tensor, Tensor, Tensor, int, int]]:
        for first, *rest in zip(*streams, strict=True):
            (im, target, stem), merged = first
            h, w = im.shape[-2:]
            for (other, _, key), detection in rest:
                if key != stem:
                    raise ValueError("Different stems in paired batches")
                oh, ow = other.shape[-2:]
                if (oh, ow) != (h, w):
                    boxes = detection["boxes"]
                    scale = boxes.new_tensor([w / ow, h / oh, w / ow, h / oh])
                    detection = {**detection, "boxes": boxes * scale}
                merged, = fuse_views([im], [merged], [detection], reflected=False)
            if output is None:
                metric.add(target, merged)
            yield stem, merged["boxes"], merged["labels"], merged["scores"], w, h

    if output is None:
        for _ in detections():
            pass
        ap, ap50 = metric.compute(breakdown=True)
        print(f"Ensemble: frames={len(stems)} mAP50-95={ap:.6f} AP50={ap50:.6f}")
    else:
        write_results(output, detections(), stems)
        print(f"Validated {len(stems)} predictions: {output}")
