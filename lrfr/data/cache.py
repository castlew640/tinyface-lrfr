"""Decode every image once, at NATIVE resolution, into a ragged array (DATA-04).

Resizing is never baked in. The cache stores each image at its own size, so
interpolation (bicubic, bilinear, nearest, or an SR front-end) stays an
experimental variable applied at load time, with no re-decode.

Layout under ``<cache_dir>/``, written through LocalStore as kind ``cache``
(local-only: decoded pixels are licensed imagery and never leave the machine):

* ``pixels.npy``  uint8, every image's HxWx3 RGB bytes concatenated
* ``offsets.npy`` int64 (N+1,), image i is ``pixels[offsets[i]:offsets[i+1]]``
* ``shapes.npy``  int32 (N, 2), (height, width)
* ``meta.json``   manifest sha256, N, the channel order, and source image modes

CHANNEL ORDER IS RGB. The reference evaluator reads with ``cv2.imread`` (BGR)
and never converts. Whether a given checkpoint wants BGR is a model-input
question, so it is settled in the Phase 4 transform, not here.

A file that fails to decode raises with every failing path. Dropping it would
change the protocol's composition (DATA-05).
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lrfr.data.manifest import Manifest
from lrfr.storage import LocalStore

__all__ = ["CACHE_VERSION", "CacheError", "ImageCache", "build_cache", "cache_stats", "sample_grid"]

CACHE_VERSION = 1


class CacheError(RuntimeError):
    pass


def _decode(path: str) -> tuple[np.ndarray | None, str, str | None]:
    from PIL import Image

    try:
        with Image.open(path) as im:
            mode = im.mode
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return arr, mode, None
    except Exception as exc:  # reported, never swallowed: see build_cache
        return None, "", f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True, eq=False)
class ImageCache:
    pixels: np.ndarray
    offsets: np.ndarray
    shapes: np.ndarray
    meta: dict[str, Any]

    def __len__(self) -> int:
        return int(self.shapes.shape[0])

    def __getitem__(self, i: int) -> np.ndarray:
        h, w = (int(x) for x in self.shapes[i])
        return self.pixels[self.offsets[i] : self.offsets[i + 1]].reshape(h, w, 3)

    @classmethod
    def load(cls, cache_dir: Path, *, expect_manifest_sha256: str | None = None) -> ImageCache:
        cache_dir = Path(cache_dir)
        meta = json.loads((cache_dir / "meta.json").read_text())
        if expect_manifest_sha256 is not None and meta["manifest_sha256"] != expect_manifest_sha256:
            raise CacheError("cache was built from a different manifest; rebuild it")
        return cls(
            pixels=np.load(cache_dir / "pixels.npy", mmap_mode="r"),
            offsets=np.load(cache_dir / "offsets.npy"),
            shapes=np.load(cache_dir / "shapes.npy"),
            meta=meta,
        )


def build_cache(manifest: Manifest, cache_dir: Path, *, workers: int = 2, chunksize: int = 512) -> ImageCache:
    """Decode every manifest row in order. Reuses a cache built from the same manifest."""
    cache_dir = Path(cache_dir)
    sha = manifest.sha256()
    if (cache_dir / "meta.json").exists():
        try:
            return ImageCache.load(cache_dir, expect_manifest_sha256=sha)
        except CacheError:
            pass

    paths = [str(manifest.root / r.relpath) for r in manifest.rows]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_decode, paths, chunksize=chunksize))
    else:
        results = [_decode(p) for p in paths]

    failures = [(p, err) for p, (_, _, err) in zip(paths, results) if err is not None]
    if failures:
        detail = "\n".join(f"  {p}: {e}" for p, e in failures[:20])
        raise CacheError(f"{len(failures)} images failed to decode; none were dropped:\n{detail}")

    arrays = [a for a, _, _ in results]
    shapes = np.array([a.shape[:2] for a in arrays], dtype=np.int32)
    sizes = shapes[:, 0].astype(np.int64) * shapes[:, 1] * 3
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    pixels = np.concatenate([a.reshape(-1) for a in arrays]) if arrays else np.zeros(0, np.uint8)
    meta = {
        "cache_version": CACHE_VERSION,
        "manifest_sha256": sha,
        "n": len(arrays),
        "channel_order": "RGB",
        "source_modes": dict(Counter(m for _, m, _ in results)),
    }

    store = LocalStore(cache_dir)
    store.put("pixels.npy", kind="cache", write_fn=lambda fh: np.save(fh, pixels))
    store.put("offsets.npy", kind="cache", write_fn=lambda fh: np.save(fh, offsets))
    store.put("shapes.npy", kind="cache", write_fn=lambda fh: np.save(fh, shapes))
    # meta.json last: its presence is what marks the cache complete.
    store.put("meta.json", kind="cache", write_fn=lambda fh: fh.write(json.dumps(meta, indent=1).encode()))
    return ImageCache(pixels=pixels, offsets=offsets, shapes=shapes, meta=meta)


def cache_stats(cache: ImageCache, manifest: Manifest) -> dict[str, dict[str, float]]:
    """Per-role native size statistics: height, width, and pixel area quantiles."""
    roles = np.array([r.role for r in manifest.rows])
    out = {}
    for role in dict.fromkeys(roles.tolist()):
        s = cache.shapes[roles == role]
        area = s[:, 0] * s[:, 1]
        out[role] = {
            "n": int(len(s)),
            "h_median": float(np.median(s[:, 0])),
            "w_median": float(np.median(s[:, 1])),
            "area_p05": float(np.percentile(area, 5)),
            "area_p50": float(np.percentile(area, 50)),
            "area_p95": float(np.percentile(area, 95)),
            "h_min": int(s[:, 0].min()),
            "h_max": int(s[:, 0].max()),
        }
    return out


def sample_grid(cache: ImageCache, manifest: Manifest, *, role: str, n: int = 64, seed: int = 0, cell: int = 64):
    """A matplotlib figure of ``n`` random images of ``role``, nearest-upscaled.

    For visual audit only. Notebook outputs are stripped at commit, so the
    rendered faces never enter git.
    """
    import matplotlib.pyplot as plt

    idx = np.flatnonzero(np.array([r.role == role for r in manifest.rows]))
    pick = np.sort(np.random.default_rng(seed).choice(idx, size=min(n, len(idx)), replace=False))
    cols = int(np.ceil(np.sqrt(len(pick))))
    rows = int(np.ceil(len(pick) / cols))
    canvas = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
    for j, i in enumerate(pick):
        img = cache[int(i)]
        scale = max(1, min(cell // img.shape[0], cell // img.shape[1]))
        up = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)[:cell, :cell]
        r, c = divmod(j, cols)
        canvas[r * cell : r * cell + up.shape[0], c * cell : c * cell + up.shape[1]] = up
    fig, ax = plt.subplots(figsize=(cols * 1.2, rows * 1.2))
    ax.imshow(canvas, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(f"{role}: {len(pick)} random images at native resolution (nearest upscale, seed {seed})")
    return fig
