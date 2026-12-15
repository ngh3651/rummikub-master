"""The few scipy.ndimage / Pillow operations of the screen reader, also in plain numpy.

The phone build (Chaquopy) has numpy but neither scipy nor Pillow. ``recognize.py`` needs
hole filling, opening, dilation, connected components with their bounding boxes, a small
Gaussian blur and Pillow's BOX resize. The numpy versions here give scipy's / Pillow's
results: identical for the binary operations, labels and boxes; the blur and the resize
repeat scipy's / Pillow's arithmetic step by step (float64 sums in the same order, float32
in between), so they match to the last bit or, at worst (another numpy ``exp``, fused
multiply-add, an older Pillow), by float32 rounding. So glyph templates made on a PC
keep matching.

``ndimage`` (a namespace holding only the functions the reader uses) and ``resize_box`` are
scipy / Pillow when those can be imported, so results on a PC stay byte-identical, and the
numpy versions otherwise. ``RUMMIKUB_NUMPY_ONLY=1`` (read at import) forces numpy.
The numpy versions are also available as ``np_*`` and ``numpy_ndimage``, so tests can
compare both in one process.

Scope is what the reader uses, with scipy's defaults: 2-D images (binary morphology and
the blur take any number of dimensions), the 4-connected cross
``generate_binary_structure(2, 1)``, ``border_value=0``, Gaussian ``mode='reflect'``.

Connected components (``label``, ``binary_fill_holes``) work on row runs instead of
pixels: runs in adjacent rows that overlap are joined by a vectorised union-find
(roots hooked with ``np.minimum.at``, then pointer jumping), so the cost is a few passes
over the image plus work in proportion to the number of runs. Plain numpy, no 2.x-only
API (tested with numpy 1.26 and 2.5).
"""

from __future__ import annotations

import math
import os
import types
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "USING_SCIPY", "USING_PILLOW", "NUMPY_ONLY", "ndimage", "numpy_ndimage", "resize_box",
    "np_fill_holes", "np_binary_erosion", "np_binary_dilation", "np_binary_opening",
    "np_label", "np_find_objects", "np_gaussian_filter", "np_resize_box",
]


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no", "off")


NUMPY_ONLY = _env_flag("RUMMIKUB_NUMPY_ONLY")    # forced at import: no scipy / Pillow even if installed

_scipy_ndimage = None
_PILImage = None
if not NUMPY_ONLY:
    try:
        from scipy import ndimage as _scipy_ndimage
    except ImportError:
        _scipy_ndimage = None
    try:
        from PIL import Image as _PILImage
    except ImportError:
        _PILImage = None

USING_SCIPY = _scipy_ndimage is not None        # ndimage.* are scipy's own functions
USING_PILLOW = _PILImage is not None            # resize_box is Pillow's BOX resize


# ---------------------------------------------------------------------------- morphology

def _axis(ndim: int, axis: int, index) -> tuple:
    idx = [slice(None)] * ndim
    idx[axis] = index
    return tuple(idx)


def _dilate_once(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    for ax in range(a.ndim):
        tail, head = _axis(a.ndim, ax, slice(1, None)), _axis(a.ndim, ax, slice(None, -1))
        out[tail] |= a[head]
        out[head] |= a[tail]
    return out


def _erode_once(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    if a.size == 0:
        return out
    for ax in range(a.ndim):
        tail, head = _axis(a.ndim, ax, slice(1, None)), _axis(a.ndim, ax, slice(None, -1))
        out[tail] &= a[head]
        out[head] &= a[tail]
        # border_value=0: the neighbour outside the image is background
        out[_axis(a.ndim, ax, 0)] = False
        out[_axis(a.ndim, ax, -1)] = False
    return out


def _repeat(step, a: np.ndarray, iterations: int) -> np.ndarray:
    if iterations < 1:                  # scipy: repeat until nothing changes
        while True:
            b = step(a)
            if np.array_equal(a, b):
                return b
            a = b
    for _ in range(int(iterations)):
        a = step(a)
    return a


def np_binary_erosion(input, iterations: int = 1) -> np.ndarray:
    """``scipy.ndimage.binary_erosion(input, iterations=iterations)`` (cross, border 0)."""
    return _repeat(_erode_once, np.asarray(input).astype(bool, copy=False), iterations)


def np_binary_dilation(input, iterations: int = 1) -> np.ndarray:
    """``scipy.ndimage.binary_dilation(input, iterations=iterations)`` (cross, border 0)."""
    return _repeat(_dilate_once, np.asarray(input).astype(bool, copy=False), iterations)


def np_binary_opening(input, iterations: int = 1) -> np.ndarray:
    """``scipy.ndimage.binary_opening``: ``iterations`` erosions, then as many dilations."""
    return np_binary_dilation(np_binary_erosion(input, iterations), iterations)


# ---------------------------------------------------------------------------- row runs

def _bool_2d(input) -> np.ndarray:
    a = np.asarray(input)
    if a.ndim != 2:
        raise ValueError(f"only 2-D images are supported here, got {a.ndim}-D")
    return a.astype(bool, copy=False)


def _row_runs(mask: np.ndarray, invert: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Runs of True (of False with ``invert``) along the rows of a 2-D bool array, in raster
    order, as keys ``row * (W + 1) + first column`` and ``row * (W + 1) + end column``
    (exclusive). The extra column keeps the runs of different rows apart."""
    H, W = mask.shape
    W1 = W + 1
    buf = np.zeros(H * W1 + 1, bool)             # buf[1 + r * W1 + c] = mask[r, c]; zeros around
    rows = buf[1:].reshape(H, W1)[:, :W]
    if invert:
        np.logical_not(mask, out=rows)
    else:
        rows[...] = mask
    t = np.flatnonzero(buf[1:] != buf[:-1])      # alternately a run's first column and its end
    return t[0::2], t[1::2]


def _run_edges(starts: np.ndarray, stops: np.ndarray, W1: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (a, b) of runs that touch (4-connected): b one row below a, columns overlapping.
    For each run b, the runs of the row above that overlap it are a contiguous range
    [lo, hi): found with two binary searches on the keys shifted up by one row."""
    lo = np.searchsorted(stops, starts - W1, side="right")     # first with end > b's first column
    hi = np.searchsorted(starts, stops - W1, side="left")      # last with first column < b's end
    cnt = np.maximum(hi - lo, 0)
    total = int(cnt.sum())
    if total == 0:
        e = np.zeros(0, np.intp)
        return e, e
    b = np.repeat(np.arange(len(starts)), cnt)
    a = np.arange(total) + np.repeat(lo - (np.cumsum(cnt) - cnt), cnt)
    return a, b


def _roots(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union-find over n nodes and the edges (a, b): the root of each node's component,
    which is its smallest node (parents only ever point to smaller nodes)."""
    parent = np.arange(n)
    while a.size:
        pa, pb = parent[a], parent[b]
        apart = pa != pb
        if not apart.any():
            break
        a, b, pa, pb = a[apart], b[apart], pa[apart], pb[apart]
        np.minimum.at(parent, np.maximum(pa, pb), np.minimum(pa, pb))   # hook the larger root
        while True:                                                     # pointer jumping
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return parent


def _components(mask: np.ndarray, invert: bool = False):
    """Runs of the mask (keys, see ``_row_runs``) and the root run of each run's component."""
    W1 = mask.shape[1] + 1
    starts, stops = _row_runs(mask, invert)
    roots = _roots(len(starts), *_run_edges(starts, stops, W1))
    return starts, stops, roots


# ---------------------------------------------------------------------------- components

def np_label(input) -> tuple[np.ndarray, int]:
    """``scipy.ndimage.label(input)``: 4-connected components numbered 1..n in raster order
    of their first pixel (as scipy does); int32 labels."""
    a = _bool_2d(input)
    H, W = a.shape
    if a.size == 0:
        return np.zeros((H, W), np.int32), 0
    starts, stops, roots = _components(a)
    n = len(starts)
    if n == 0:
        return np.zeros((H, W), np.int32), 0
    # runs are in raster order and a root is its component's first run, so numbering the
    # roots in order numbers the components by their first pixel
    number = np.cumsum(roots == np.arange(n), dtype=np.int64)
    lab = number[roots].astype(np.int32)
    # paint: +label at each run's first pixel, -label after its last one, then a running sum
    row = starts // (W + 1)
    d = np.zeros(H * W + 1, np.int32)
    d[stops - row] = -lab                       # ends are unique (as are the starts)...
    d[starts - row] += lab                      # ...but an end may be the next row's start
    np.cumsum(d, dtype=np.int32, out=d)
    return d[:H * W].reshape(H, W), int(number[-1])


def np_fill_holes(input) -> np.ndarray:
    """``scipy.ndimage.binary_fill_holes(input)``: background components (4-connected) that
    do not touch the border of the image become True."""
    a = _bool_2d(input)
    out = a.copy()
    H, W = a.shape
    if a.size == 0:
        return out
    W1 = W + 1
    starts, stops, roots = _components(a, invert=True)
    if len(starts) == 0:
        return out
    row = starts // W1
    first, end = starts - row * W1, stops - row * W1
    border = (row == 0) | (row == H - 1) | (first == 0) | (end == W)
    outside = np.zeros(len(starts), bool)
    outside[roots[border]] = True
    hole = ~outside[roots]
    if hole.any():
        flat = (row * W + first)[hole]
        length = (end - first)[hole]
        offset = np.cumsum(length) - length
        idx = np.arange(int(length.sum())) + np.repeat(flat - offset, length)
        out.reshape(-1)[idx] = True
    return out


def np_find_objects(input, max_label: int = 0) -> list[Optional[tuple[slice, slice]]]:
    """``scipy.ndimage.find_objects(input, max_label)`` for a 2-D integer label image: item i
    is the (rows, columns) slices around label i + 1, or None where that label is absent."""
    a = np.asarray(input)
    if a.ndim != 2:
        raise ValueError(f"only 2-D images are supported here, got {a.ndim}-D")
    if a.dtype == bool:
        a = a.view(np.uint8)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError("find_objects needs an integer label image")
    max_label = int(max_label)
    H, W = a.shape
    if a.size == 0:
        return [None] * max(max_label, 0)
    W1 = W + 1
    buf = np.zeros(H * W1 + 1, a.dtype)        # same layout as _row_runs: zeros around each row
    buf[1:].reshape(H, W1)[:, :W] = a
    t = np.flatnonzero(buf[1:] != buf[:-1])     # where a constant stretch of one row begins
    if t.size < 2:
        return [None] * max(max_label, 0)
    start, stop = t[:-1], t[1:]                 # the last stretch is the trailing zeros
    val = buf[start + 1].astype(np.int64)
    keep = val > 0
    n = max_label if max_label >= 1 else (int(val[keep].max()) if keep.any() else 0)
    keep &= val <= n
    start, stop, val = start[keep], stop[keep], val[keep]
    row = start // W1
    big = np.iinfo(np.int64).max
    y0, x0 = np.full(n + 1, big, np.int64), np.full(n + 1, big, np.int64)
    y1, x1 = np.full(n + 1, -1, np.int64), np.full(n + 1, -1, np.int64)
    np.minimum.at(y0, val, row)
    np.maximum.at(y1, val, row)
    np.minimum.at(x0, val, start - row * W1)
    np.maximum.at(x1, val, stop - row * W1)
    y0, y1, x0, x1 = y0.tolist(), y1.tolist(), x0.tolist(), x1.tolist()
    return [None if y1[i] < 0 else (slice(y0[i], y1[i] + 1), slice(x0[i], x1[i]))
            for i in range(1, n + 1)]


# ---------------------------------------------------------------------------- blur

def _gaussian_1d(a: np.ndarray, sigma, axis: int, truncate: float) -> np.ndarray:
    """scipy's gaussian_filter1d (order 0, mode 'reflect') in float64."""
    lw = int(truncate * float(sigma) + 0.5)
    x = np.arange(-lw, lw + 1)
    sigma2 = sigma * sigma                      # the same arithmetic as scipy's kernel
    phi = np.exp(-0.5 / sigma2 * x ** 2)
    w = (phi / phi.sum())[::-1]                 # scipy correlates with the reversed kernel
    line = np.moveaxis(a.astype(np.float64), axis, -1)
    n = line.shape[-1]
    if n == 0 or line.size == 0:
        return np.moveaxis(line, -1, axis)
    # 'reflect' = d c b a | a b c d | d c b a, numpy's 'symmetric' (also past the far end)
    pad = np.pad(line, [(0, 0)] * (line.ndim - 1) + [(lw, lw)], mode="symmetric")
    # the order of scipy's loop for symmetric kernels: centre, then pairs from the outside in
    acc = pad[..., lw:lw + n] * w[lw]
    for d in range(lw, 0, -1):
        acc += (pad[..., lw - d:lw - d + n] + pad[..., lw + d:lw + d + n]) * w[lw - d]
    return np.moveaxis(acc, -1, axis)


def np_gaussian_filter(input, sigma, truncate: float = 4.0) -> np.ndarray:
    """``scipy.ndimage.gaussian_filter(input, sigma, truncate=truncate)`` (mode 'reflect'):
    one axis after the other, each result stored in the input's dtype."""
    a = np.asarray(input)
    if np.ndim(sigma) == 0:
        sigmas = [sigma] * a.ndim
    else:
        sigmas = list(sigma)
        if len(sigmas) != a.ndim:
            raise RuntimeError("sequence argument must have length equal to input rank")
    out = a
    for axis, s in enumerate(sigmas):
        if s > 1e-15:
            out = _gaussian_1d(out, s, axis, truncate).astype(a.dtype, order="C")
    return out.copy() if out is a else out


# ---------------------------------------------------------------------------- resize

def _box_coeffs(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Pillow's precompute_coeffs() for the BOX filter: first source pixel and normalised
    weights (padded with zeros to the same length) of every output pixel."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 0.5 * filterscale                 # BOX support 0.5, stretched when downscaling
    ksize = math.ceil(support) * 2 + 1
    ss = 1.0 / filterscale
    center = 0.0 + (np.arange(out_size) + 0.5) * scale
    xmin = np.maximum(np.trunc(center - support + 0.5).astype(np.int64), 0)   # C (int) casts
    xmax = np.minimum(np.trunc(center + support + 0.5).astype(np.int64), in_size)
    x = np.arange(ksize)
    t = ((x[None, :] + xmin[:, None]) - center[:, None] + 0.5) * ss
    k = ((t > -0.5) & (t <= 0.5) & (x[None, :] < (xmax - xmin)[:, None])).astype(np.float64)
    ww = k.sum(axis=1, keepdims=True)
    np.divide(k, ww, out=k, where=ww != 0)
    return xmin, k


def _box_pass(a: np.ndarray, out_size: int, axis: int) -> np.ndarray:
    in_size = a.shape[axis]
    first, k = _box_coeffs(in_size, out_size)
    src = a.astype(np.float64)
    idx = np.minimum(first[:, None] + np.arange(k.shape[1]), in_size - 1)   # past the end: weight 0
    shape = [1] * a.ndim
    shape[axis] = out_size
    acc = np.zeros(src.shape[:axis] + (out_size,) + src.shape[axis + 1:])
    for j in range(k.shape[1]):                 # Pillow sums the taps in this order, in double
        acc += np.take(src, idx[:, j], axis=axis) * k[:, j].reshape(shape)
    return acc.astype(np.float32)


def np_resize_box(arr, size: Sequence[int]) -> np.ndarray:
    """``np.asarray(Image.fromarray(float32 arr).resize(size, Image.BOX))`` without Pillow:
    size = (width, height); float32 (height, width) result.

    Two passes with a float32 image in between; an axis that keeps its size is skipped.
    The horizontal pass goes first unless the height shrinks by more than twice as many
    pixels as the width (Pillow 13's ImagingResampleInner; older Pillow always started
    with the horizontal pass). The order only matters when both axes shrink, and then by
    float32 rounding (1 ulp) only."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"only 2-D images are supported here, got {a.ndim}-D")
    w, h = int(size[0]), int(size[1])
    if w < 1 or h < 1:
        raise ValueError("height and width must be > 0")
    H, W = a.shape
    if a.size == 0:
        return np.zeros((h, w), np.float32)    # what Pillow gives for an empty image
    passes = [(w, 1), (h, 0)]
    if 0 < H - h and 2 * (W - w) < H - h:
        passes.reverse()
    out = a
    for n, axis in passes:
        if n != out.shape[axis]:
            out = _box_pass(out, n, axis)
    return np.array(out, dtype=np.float32, order="C") if out is a else out


# ---------------------------------------------------------------------------- selection

numpy_ndimage = types.SimpleNamespace(
    binary_fill_holes=np_fill_holes,
    binary_opening=np_binary_opening,
    binary_dilation=np_binary_dilation,
    label=np_label,
    find_objects=np_find_objects,
    gaussian_filter=np_gaussian_filter,
)

if USING_SCIPY:
    ndimage = types.SimpleNamespace(**{name: getattr(_scipy_ndimage, name) for name in vars(numpy_ndimage)})
else:
    ndimage = numpy_ndimage

if USING_PILLOW:
    _PIL_BOX = getattr(_PILImage, "Resampling", _PILImage).BOX

    def resize_box(arr, size: Sequence[int]) -> np.ndarray:
        """Pillow's BOX resize of a float32 (mode 'F') image; size = (width, height).
        Returns a writeable copy, like the numpy version (np.asarray of an image is read-only)."""
        img = _PILImage.fromarray(np.ascontiguousarray(arr, dtype=np.float32))
        return np.array(img.resize((int(size[0]), int(size[1])), _PIL_BOX), dtype=np.float32)
else:
    resize_box = np_resize_box
