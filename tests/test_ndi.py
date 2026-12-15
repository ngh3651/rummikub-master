"""``coach/vision/ndi.py``: numpy stand-ins for the scipy.ndimage / Pillow calls of the reader.

The phone build has numpy only, so there the screen reader runs on the numpy versions.
They must give scipy's / Pillow's results, or the glyph templates made on a PC stop
matching.

* Smoke tests (first): small hand-made masks with hand-written results. They need numpy
  only, so they also run in a phone-like set-up (no scipy / Pillow, or
  ``RUMMIKUB_NUMPY_ONLY=1``).
* Equivalence: random masks and images against scipy / Pillow (skipped without them).
* Realistic masks: synthetic screens and the official app's layout at full and half
  resolution, each step of the reader's mask pipeline and whole screen reads. Set
  ``RUMMIKUB_SCREENSHOTS`` to a folder of the app's screenshots (PNG) to also compare on
  real captures.
"""

import glob
import importlib.util
import os
import subprocess
import sys
import time
import types

import numpy as np
import pytest

from rummikub.coach.vision import ndi

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = {"binary_fill_holes", "binary_opening", "binary_dilation", "label", "find_objects", "gaussian_filter"}
S = slice


def M(*rows: str) -> np.ndarray:
    """A mask from text rows, '#' = True."""
    return np.array([[c == "#" for c in r] for r in rows], bool)


def assert_mask(got, want):
    want = np.asarray(want, bool)
    assert isinstance(got, np.ndarray) and got.dtype == bool and got.shape == want.shape
    np.testing.assert_array_equal(got, want)


@pytest.fixture(params=["numpy", "selected"])
def be(request):
    """(ndimage, resize_box): the numpy versions, and what the module picked here."""
    if request.param == "numpy":
        return ndi.numpy_ndimage, ndi.np_resize_box
    return ndi.ndimage, ndi.resize_box


# ---------------------------------------------------------------------------- smoke tests (numpy only)

def test_backend_selection():
    assert set(vars(ndi.ndimage)) == NAMES and set(vars(ndi.numpy_ndimage)) == NAMES
    assert all(callable(f) for f in vars(ndi.ndimage).values())
    scipy_ok = importlib.util.find_spec("scipy") is not None and not ndi.NUMPY_ONLY
    pil_ok = importlib.util.find_spec("PIL") is not None and not ndi.NUMPY_ONLY
    assert ndi.USING_SCIPY == scipy_ok and ndi.USING_PILLOW == pil_ok
    assert (ndi.ndimage is ndi.numpy_ndimage) == (not scipy_ok)
    assert (ndi.resize_box is ndi.np_resize_box) == (not pil_ok)


def test_numpy_only_env_forces_numpy():
    code = ("import sys; from rummikub.coach.vision import ndi; "
            "print(ndi.USING_SCIPY, ndi.USING_PILLOW, ndi.ndimage is ndi.numpy_ndimage, "
            "ndi.resize_box is ndi.np_resize_box, 'scipy' in sys.modules, 'PIL' in sys.modules)")
    env = dict(os.environ, RUMMIKUB_NUMPY_ONLY="1")
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, "src")] + [p for p in [env.get("PYTHONPATH")] if p])
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "False", "True", "True", "False", "False"]


def test_fill_holes_by_hand(be):
    nd, _ = be
    ring = M("......",
             ".####.",
             ".#..#.",
             ".####.",
             "......")
    assert_mask(nd.binary_fill_holes(ring), M("......", ".####.", ".####.", ".####.", "......"))
    # 4-connected: background that meets the outside only at a corner is still a hole
    corner = M(".####",
               "#.#.#",
               "#####")
    assert_mask(nd.binary_fill_holes(corner), M(".####", "#####", "#####"))
    # a gap to the border: not a hole
    gap = M("#####",
            "#...#",
            "#....",
            "#####")
    assert_mask(nd.binary_fill_holes(gap), gap)
    for m in (np.zeros((0, 4), bool), np.zeros((3, 4), bool), np.ones((1, 5), bool), M("#.#"),
              M("#", ".", "#"), M("."), M("#")):
        assert_mask(nd.binary_fill_holes(m), m)
    assert_mask(nd.binary_fill_holes(np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])), np.ones((3, 3), bool))


def test_dilation_and_opening_by_hand(be):
    nd, _ = be
    dot = M(".....", ".....", "..#..", ".....", ".....")
    assert_mask(nd.binary_dilation(dot), M(".....", "..#..", ".###.", "..#..", "....."))
    assert_mask(nd.binary_dilation(dot, iterations=2), M("..#..", ".###.", "#####", ".###.", "..#.."))
    assert_mask(nd.binary_dilation(M("#..", "...", "...")), M("##.", "#..", "..."))
    square = M(".....", ".###.", ".###.", ".###.", ".....")
    cross = M(".....", "..#..", ".###.", "..#..", ".....")
    assert_mask(nd.binary_opening(square), cross)
    assert_mask(nd.binary_opening(cross), cross)                # the structuring element itself stays
    assert_mask(nd.binary_opening(M("....", ".##.", ".##.", "....")), np.zeros((4, 4), bool))
    # outside the image counts as background (border_value=0)
    assert_mask(nd.binary_opening(np.ones((5, 5), bool)), M(".###.", "#####", "#####", "#####", ".###."))
    assert_mask(nd.binary_opening(np.ones((3, 3), bool)), M(".#.", "###", ".#."))
    assert_mask(nd.binary_opening(np.ones((3, 3), bool), iterations=2), np.zeros((3, 3), bool))
    assert_mask(nd.binary_opening(np.ones((1, 6), bool)), np.zeros((1, 6), bool))
    # 7 x 7 block: eroded twice to 3 x 3, dilated twice back to the block without its corners
    big = np.zeros((9, 9), bool)
    big[1:8, 1:8] = True
    assert_mask(nd.binary_opening(big, iterations=2), M(".........",
                                                        "...###...",
                                                        "..#####..",
                                                        ".#######.",
                                                        ".#######.",
                                                        ".#######.",
                                                        "..#####..",
                                                        "...###...",
                                                        "........."))
    for m in (np.zeros((0, 3), bool), np.zeros((4, 0), bool)):
        assert_mask(nd.binary_opening(m), m)
        assert_mask(nd.binary_dilation(m), m)


def test_label_and_find_objects_by_hand(be):
    nd, _ = be
    m = M("..#..#",
          "#.#..#",
          "#.####",
          "....#.",
          "##.#..")
    lab, n = nd.label(m)
    # numbered in raster order of each component's first pixel; the U on top is one component
    # (its arms meet below), the dot at the bottom touches it only diagonally
    assert n == 4 and lab.dtype == np.int32
    np.testing.assert_array_equal(lab, [[0, 0, 1, 0, 0, 1],
                                        [2, 0, 1, 0, 0, 1],
                                        [2, 0, 1, 1, 1, 1],
                                        [0, 0, 0, 0, 1, 0],
                                        [3, 3, 0, 4, 0, 0]])
    boxes = [(S(0, 4), S(2, 6)), (S(1, 3), S(0, 1)), (S(4, 5), S(0, 2)), (S(4, 5), S(3, 4))]
    assert nd.find_objects(lab) == boxes
    # labels that vanish (as in lab * mask): None in their place, the list ends at the largest label
    assert nd.find_objects(np.where(lab == 2, 0, lab)) == [boxes[0], None, boxes[2], boxes[3]]
    assert nd.find_objects(np.where(lab >= 3, 0, lab)) == boxes[:2]
    assert nd.find_objects(lab * M("..#...", "......", "#....#", "......", "......")) == [
        (S(0, 3), S(2, 6)), (S(2, 3), S(0, 1))]
    assert nd.find_objects(np.zeros((3, 4), np.int32)) == []
    assert nd.find_objects(lab, max_label=2) == boxes[:2]
    assert nd.find_objects(lab, max_label=6) == boxes + [None, None]
    for m in (np.zeros((3, 4), bool), np.zeros((0, 4), bool), np.zeros((4, 0), bool)):
        lab, n = nd.label(m)
        assert n == 0 and lab.shape == m.shape and lab.dtype == np.int32 and not lab.any()
    lab, n = nd.label(np.ones((2, 3), bool))
    assert n == 1 and (lab == 1).all()
    lab, n = nd.label(np.indices((4, 4)).sum(axis=0) % 2 == 0)     # checkerboard: 8 single pixels
    assert n == 8 and sorted(lab[lab > 0]) == list(range(1, 9))


W08 = [0.4986765, 0.2283107, 0.0219103, 0.0004407]   # exp(-x^2 / (2 * 0.8^2)) for x = 0..3, normalised over -3..3


def test_gaussian_filter_by_hand(be):
    nd, _ = be
    img = np.zeros((9, 9), np.float32)
    img[4, 4] = 1
    out = nd.gaussian_filter(img, 0.8)
    assert out.dtype == np.float32 and img.sum() == 1          # the input is left alone
    k = np.array(W08[:0:-1] + W08)
    want = np.zeros((9, 9))
    want[1:8, 1:8] = np.outer(k, k)
    np.testing.assert_allclose(out, want, atol=1e-6)
    # mode 'reflect' (d c b a | a b c d | d c b a), also further out than the image is wide
    w0, w1, w2, w3 = W08
    row = nd.gaussian_filter(np.array([[1, 0, 0]], np.float32), 0.8)
    np.testing.assert_allclose(row, [[w0 + w1, w1 + w2, w2 + 2 * w3]], atol=1e-6)
    col = nd.gaussian_filter(np.array([[1], [0], [0]], np.float32), 0.8)
    np.testing.assert_allclose(col, [[w0 + w1], [w1 + w2], [w2 + 2 * w3]], atol=1e-6)
    np.testing.assert_allclose(nd.gaussian_filter(np.full((4, 6), 0.25, np.float32), 0.8), 0.25, atol=1e-7)
    np.testing.assert_allclose(nd.gaussian_filter(np.full((1, 1), 3.0, np.float32), 0.8), [[3.0]], atol=1e-6)


def test_resize_box_by_hand(be):
    _, resize = be
    a = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = resize(a, (2, 2))
    assert out.dtype == np.float32 and out.shape == (2, 2) and out.flags.writeable
    np.testing.assert_array_equal(out, [[2.5, 4.5], [10.5, 12.5]])
    # output pixel i takes the source pixels whose centres lie in (i * scale, (i + 1) * scale]:
    # 3 -> 2 averages the first two and keeps the last one alone
    np.testing.assert_array_equal(resize(np.array([[0, 2, 4]], np.float32), (2, 1)), [[1, 4]])
    np.testing.assert_array_equal(resize(np.array([[0], [2], [4]], np.float32), (1, 2)), [[1], [4]])
    np.testing.assert_array_equal(resize(np.array([[0, 2, 4]], np.float32), (5, 1)), [[0, 0, 2, 4, 4]])
    np.testing.assert_array_equal(resize(np.arange(12, dtype=np.float32).reshape(2, 6), (3, 1)), [[3.5, 5.5, 7.5]])
    np.testing.assert_array_equal(resize(np.array([[1, 2], [3, 4]], np.float32), (4, 3)),
                                  [[1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]])
    same = resize(a, (4, 4))
    assert same is not a and same.dtype == np.float32
    np.testing.assert_array_equal(same, a)
    with pytest.raises(ValueError):
        resize(a, (0, 2))


def _table_like_mask(H=760, W=1670, seed=0):
    """About the face mask of the official app's table at full resolution: ~60 tiles on a
    lattice, each with a digit-shaped hole (with an island of face inside), plus specks."""
    rng = np.random.default_rng(seed)
    m = np.zeros((H, W), bool)
    for r in range(6):
        for c in range(20):
            if rng.random() < 0.5:
                continue
            y, x = 6 + r * 126, 4 + c * 83
            m[y:y + 114, x:x + 80] = True
            m[y + 18:y + 72, x + 18:x + 62] = False
            m[y + 30:y + 60, x + 30:x + 50] = True
    m ^= rng.random((H, W)) < 0.002
    return m


def test_numpy_versions_are_fast():
    """Run-based, no per-pixel Python loops: a table-sized mask takes milliseconds."""
    m = _table_like_mask()
    for f in (ndi.np_fill_holes, ndi.np_label, lambda x: ndi.np_binary_opening(x, 2)):
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            f(m)
            best = min(best, time.perf_counter() - t)
        assert best < 0.5, (f, best)


# ---------------------------------------------------------------------------- equivalence with scipy / Pillow

@pytest.fixture(scope="module")
def sp():
    return pytest.importorskip("scipy.ndimage")


@pytest.fixture(scope="module")
def pil():
    return pytest.importorskip("PIL.Image")


SHAPES = [(1, 1), (1, 2), (2, 1), (1, 17), (17, 1), (2, 2), (3, 5), (5, 3), (8, 8), (13, 29), (29, 13),
          (40, 40), (64, 33), (7, 90)]
DENSITIES = (0.05, 0.15, 0.3, 0.45, 0.55, 0.7, 0.85, 0.95)


def _random_masks(seed):
    rng = np.random.default_rng(seed)
    for shape in SHAPES:
        for d in DENSITIES:
            yield f"random {shape} p={d}", rng.random(shape) < d


def _block_masks(seed):
    """Blocky shapes with pinholes and specks, touching the border or inside a frame."""
    rng = np.random.default_rng(100 + seed)
    for H, W in [(12, 12), (30, 50), (64, 64), (5, 70), (70, 5)]:
        for d in (0.2, 0.5, 0.8):
            for cell in (2, 3, 5):
                coarse = rng.random((H // cell + 1, W // cell + 1)) < d
                m = np.kron(coarse, np.ones((cell, cell), bool))[:H, :W]
                m ^= rng.random((H, W)) < 0.04
                yield f"blocks {H}x{W} p={d} cell={cell}", m
                framed = np.zeros((H + 2, W + 2), bool)
                framed[1:-1, 1:-1] = m
                yield f"framed blocks {H}x{W} p={d} cell={cell}", framed


def _spiral(n):
    """One long wall spiralling inwards (one gap between the turns)."""
    m = np.zeros((n, n), bool)
    y = x = 0
    dy, dx = 0, 1
    m[0, 0] = True
    while True:
        for _ in range(2):                  # straight on, else turn right
            ny, nx, ay, ax = y + dy, x + dx, y + 2 * dy, x + 2 * dx
            if (0 <= ny < n and 0 <= nx < n and not m[ny, nx]
                    and not (0 <= ay < n and 0 <= ax < n and m[ay, ax])):
                y, x = ny, nx
                m[y, x] = True
                break
            dy, dx = dx, -dy
        else:
            return m


def _special_masks(seed):
    yield "empty 0x5", np.zeros((0, 5), bool)
    yield "empty 5x0", np.zeros((5, 0), bool)
    yield "empty 0x0", np.zeros((0, 0), bool)
    for shape in [(1, 1), (1, 6), (6, 1), (7, 9)]:
        yield f"all False {shape}", np.zeros(shape, bool)
        yield f"all True {shape}", np.ones(shape, bool)
    for n in (5, 12, 31, 50):
        y, x = np.indices((n, n))
        ring = np.minimum(np.minimum(y, x), np.minimum(n - 1 - y, n - 1 - x))
        yield f"nested rings {n}", ring % 2 == 0
        yield f"nested rings inside {n}", ring % 2 == 1
        yield f"checkerboard {n}", (y + x) % 2 == 0
        yield f"spiral {n}", _spiral(n)
        yield f"spiral corridor {n}", ~_spiral(n)
        yield f"vertical stripes {n}", x % 2 == 0
        yield f"horizontal stripes {n}", y % 3 != 1
        serp = y % 2 == 0
        serp[1::4, -1] = True
        serp[3::4, 0] = True
        yield f"serpentine {n}", serp


FAMILIES = {"random": _random_masks, "blocks": _block_masks, "special": _special_masks}


def _check_binary(sp, m, what):
    assert_mask(ndi.np_fill_holes(m), sp.binary_fill_holes(m))
    for k in (1, 2, 3):
        assert np.array_equal(ndi.np_binary_opening(m, k), sp.binary_opening(m, iterations=k)), (what, "opening", k)
        assert np.array_equal(ndi.np_binary_dilation(m, k), sp.binary_dilation(m, iterations=k)), (what, "dilation", k)
        assert np.array_equal(ndi.np_binary_erosion(m, k), sp.binary_erosion(m, iterations=k)), (what, "erosion", k)
    lab, n = ndi.np_label(m)
    want, want_n = sp.label(m)
    assert n == want_n and type(n) is int, what
    assert lab.dtype == want.dtype == np.int32 and np.array_equal(lab, want), what
    if m.size:
        assert ndi.np_find_objects(want) == sp.find_objects(want), what
        sub = want * (np.arange(m.size).reshape(m.shape) % 3 != 0)       # some labels vanish
        assert ndi.np_find_objects(sub) == sp.find_objects(sub), what


@pytest.mark.parametrize("family,seed", [("random", 0), ("random", 1), ("blocks", 0), ("blocks", 1), ("special", 0)])
def test_binary_ops_match_scipy(sp, family, seed):
    count = 0
    for what, m in FAMILIES[family](seed):
        _check_binary(sp, m, what)
        count += 1
    assert count >= 20


def test_find_objects_matches_scipy(sp):
    rng = np.random.default_rng(3)
    for _ in range(300):
        shape = tuple(int(v) for v in rng.integers(1, 25, size=2))
        for dtype in (np.int32, np.int64, np.uint8, np.int16):
            lo = -2 if np.issubdtype(dtype, np.signedinteger) else 0
            lab = rng.integers(lo, rng.integers(1, 12), size=shape).astype(dtype)
            lab[rng.random(shape) < 0.5] = 0
            for max_label in (0, 3, 15):
                assert ndi.np_find_objects(lab, max_label) == sp.find_objects(lab, max_label), (lab, max_label)


@pytest.mark.parametrize("sigma", [0.3, 0.5, 0.8, 1.0, 1.6, 3.0, (0.8, 0.0), (0.5, 2.0)])
def test_gaussian_filter_matches_scipy(sp, sigma):
    rng = np.random.default_rng(4)
    for shape in [(24, 36), (1, 1), (1, 9), (9, 1), (2, 3), (5, 5), (13, 4), (40, 31)]:
        for dtype in (np.float32, np.float64):
            for x in (rng.random(shape), (rng.random(shape) < 0.4) - 0.3 * rng.random(shape)):
                x = x.astype(dtype)
                got, want = ndi.np_gaussian_filter(x, sigma), sp.gaussian_filter(x, sigma)
                assert got.dtype == want.dtype and got.shape == want.shape
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)


def _pil_resize(pil, x, size):
    return np.asarray(pil.fromarray(x).resize(size, pil.BOX), dtype=np.float32)


def test_resize_box_matches_pillow(pil):
    rng = np.random.default_rng(5)
    sizes = [1, 2, 3, 5, 7, 11, 24, 36, 41, 64]
    for H in sizes:
        for W in sizes:
            for x in (rng.random((H, W)), rng.random((H, W)) < 0.5):
                x = x.astype(np.float32)
                targets = {(1, 1), (W, H), (max(1, W // 2), max(1, H // 3)), (2 * W + 1, H), (W, 2 * H + 1),
                           (36, 24), (7, 13), (2 * W + 3, max(1, H // 2)), (max(1, W - 1), max(1, H - 1)),
                           (max(1, (2 * W) // 3), max(1, (3 * H) // 5))}
                for size in sorted(targets):
                    got = ndi.np_resize_box(x, size)
                    want = _pil_resize(pil, x, size)
                    assert got.dtype == np.float32 and got.shape == want.shape
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5, err_msg=f"{(H, W)} -> {size}")


def test_resize_box_glyph_sizes_match_pillow(pil):
    """The sizes the reader asks for: an ink crop scaled to 24 high or 36 wide."""
    rng = np.random.default_rng(6)
    for _ in range(400):
        h, w = (int(v) for v in rng.integers(1, 130, size=2))
        m = (rng.random((h, w)) < 0.6).astype(np.float32) * rng.random((h, w)).astype(np.float32)
        scale = min(24 / h, 36 / w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        np.testing.assert_allclose(ndi.np_resize_box(m, size), _pil_resize(pil, m, size), rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------- realistic masks

SHOTS = os.environ.get("RUMMIKUB_SCREENSHOTS")


@pytest.fixture(scope="module")
def vision(sp):
    """The reader's modules (they need scipy and Pillow) and both back ends."""
    pil = pytest.importorskip("PIL.Image")
    from rummikub.coach.vision import recognize, render
    from rummikub.coach.vision.calibrate import synthetic_templates
    from rummikub.coach.vision.profile import SYNTHETIC, load_profile

    app = load_profile(os.path.join(ROOT, "profiles", "rummikub_app_2340x1080.json"))
    return types.SimpleNamespace(
        R=recognize, render=render, pil=pil, SYNTHETIC=SYNTHETIC, app=app,
        synthetic_templates=synthetic_templates(SYNTHETIC),
        app_templates=recognize.Templates.load(os.path.join(ROOT, "profiles", app.templates)),
        scipy_nd=types.SimpleNamespace(**{k: getattr(sp, k) for k in NAMES}),
        pil_resize=lambda x, size: _pil_resize(pil, np.ascontiguousarray(x, dtype=np.float32), size),
    )


def _pipeline(nd, mask):
    """The reader's steps on a mask: find_tiles, board_lattice, count_glyphs."""
    face = nd.binary_fill_holes(mask)
    out = {"filled": face}
    for k in (1, 2):
        opened = nd.binary_opening(face, iterations=k)
        lab, n = nd.label(opened)
        out.update({f"opened {k}": opened, f"labels {k}": lab, f"n {k}": n, f"boxes {k}": nd.find_objects(lab)})
    lab, n = nd.label(nd.binary_dilation(mask, iterations=1))
    out.update({"grown labels": lab, "grown n": n, "stroke boxes": nd.find_objects(lab * mask)})
    return out


def _check_pipeline(v, mask, what):
    want, got = _pipeline(v.scipy_nd, mask), _pipeline(ndi.numpy_ndimage, mask)
    for key, w in want.items():
        g = got[key]
        if isinstance(w, np.ndarray):
            assert g.dtype == w.dtype and g.shape == w.shape and np.array_equal(g, w), f"{what}: {key}"
        else:
            assert g == w, f"{what}: {key}"
    return int(want["n 1"])


def _check_areas(v, profile, img, what):
    """Face masks of the table, the rack and the whole screen; returns the tile blobs found."""
    rec = v.R.Recognizer(profile, None)
    H, W = img.shape[:2]
    blobs = 0
    for name, box in (("board", profile.board), ("rack", profile.rack_area or profile.rack), ("screen", (0, 0, 1, 1))):
        x0, y0, x1, y1 = rec._px(box, W, H)
        n = _check_pipeline(v, rec._face_mask(img[y0:y1, x0:x1]), f"{what} {name}")
        blobs += n if name != "screen" else 0
    return blobs


def _read(v, profile, templates, img, nd, resize):
    """A whole screen read with this back end (the reader looks the names up at call time;
    while recognize.py still calls Pillow itself, both reads resize with Pillow)."""
    R = v.R
    saved = {k: getattr(R, k) for k in ("ndimage", "resize_box") if hasattr(R, k)}
    try:
        R.ndimage = nd
        if "resize_box" in saved:
            R.resize_box = resize
        return R.Recognizer(profile, templates).read(img)
    finally:
        for k, f in saved.items():
            setattr(R, k, f)


def _check_read(v, profile, templates, img, what):
    want = _read(v, profile, templates, img, v.scipy_nd, v.pil_resize)
    got = _read(v, profile, templates, img, ndi.numpy_ndimage, ndi.np_resize_box)
    assert got.board.cells == want.board.cells and got.rack == want.rack, what
    for a, b in ((got.board_tiles, want.board_tiles), (got.rack_tiles, want.rack_tiles)):
        assert [(t.tile, t.box, t.cell) for t in a] == [(t.tile, t.box, t.cell) for t in b], what
        for ta, tb in zip(a, b):
            assert [c for c, _ in ta.candidates] == [c for c, _ in tb.candidates], what
            np.testing.assert_allclose([s for _, s in ta.candidates], [s for _, s in tb.candidates], atol=1e-5)
    keys = ("active", "timer", "hand_sizes", "timer_seconds", "pool_size", "dragging", "warnings")
    assert [getattr(got, k) for k in keys] == [getattr(want, k) for k in keys], what
    _check_glyphs(v, profile, img, want.board_tiles + want.rack_tiles, what)
    return want


def _check_glyphs(v, profile, img, tiles, what):
    """Resize and blur on the real ink of every tile found, the way recognize._normalise
    uses them: the ink crop scaled to 24 high or 36 wide, put on a 24 x 36 canvas, blurred."""
    rec = v.R.Recognizer(profile, None)
    a, b = profile.glyph_band
    for t in tiles:
        x0, y0, x1, y1 = t.box
        k = rec._ink_strength(img[y0:y1, x0:x1])
        k[:int(a * k.shape[0])] = 0
        k[int(b * k.shape[0]):] = 0
        ys, xs = np.nonzero(k > 0.3)
        if len(ys) < 4:
            continue
        m = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
        scale = min(24 / m.shape[0], 36 / m.shape[1])
        tw, th = max(1, round(m.shape[1] * scale)), max(1, round(m.shape[0] * scale))
        small = ndi.np_resize_box(m, (tw, th))
        np.testing.assert_allclose(small, v.pil_resize(m, (tw, th)), rtol=0, atol=1e-5, err_msg=what)
        canvas = np.zeros((24, 36), np.float32)
        canvas[(24 - th) // 2:(24 - th) // 2 + th, (36 - tw) // 2:(36 - tw) // 2 + tw] = small
        np.testing.assert_allclose(ndi.np_gaussian_filter(canvas, 0.8), v.scipy_nd.gaussian_filter(canvas, 0.8),
                                   rtol=0, atol=1e-5, err_msg=what)


def _synthetic_states(v):
    from rummikub.coach.board import Board
    from rummikub.tiles import parse_tiles as T

    board = Board.auto_layout([T("R3 R4 R5 R6"), T("K7 B7 Y7"), T("B10 B11 J B13"), T("K1 R1 B1 Y1"),
                               T("Y8 Y9 Y10 Y11 Y12"), T("K10 K11 K12 K13"), T("R9 B9 K9")], rows=6, cols=24)
    rack = T("K2 K3 R9 B5 Y13 J K12 R12 B6 Y4 K10 R8 B8 Y6 Y5 K13 R13 R10 B2")
    yield v.render.ScreenState(board, rack, 1, 0.62, [11, 9, 14, 6], ["Me", "A", "B", "C"])
    yield v.render.ScreenState(Board(6, 24), T("R1 R2"), None, None, [2, 0, 0, 0], ["Me", "A", "B", "C"])


@pytest.mark.parametrize("width", [1600, 800])
def test_synthetic_screens_match_scipy(vision, width):
    import random

    v = vision
    blobs = 0
    for i, st in enumerate(_synthetic_states(v)):
        clean = v.render.render(st, v.SYNTHETIC, width)
        for j, im in enumerate((clean, v.render.degrade(clean, random.Random(i), 1.0))):
            img = np.asarray(im)
            blobs += _check_areas(v, v.SYNTHETIC, img, f"synthetic {width} #{i}.{j}")
            _check_read(v, v.SYNTHETIC, v.synthetic_templates, img, f"synthetic {width} #{i}.{j}")
    assert blobs > 20


@pytest.mark.parametrize("width", [2340, 1170])
def test_app_layout_matches_scipy(vision, width):
    """The official app's layout and face colours (grey, shaded tiles), drawn by the renderer."""
    from rummikub.coach.board import Board
    from rummikub.tiles import parse_tiles as T

    v = vision
    board = Board.from_sets(6, 20, [(0, 4, T("Y1 K1 R1 B1")), (2, 1, T("K8 K9 K10 J K12")),
                                    (3, 16, T("Y13 K13 R13")), (5, 10, T("B11 B12 B13")), (1, 7, T("R3 R4 R5"))])
    rack = T("K6 R7 B11 K10 R4 K5 Y13 Y3 R2 Y10 B13 R6 B3 Y1 J")
    img = np.asarray(v.render.render(v.render.ScreenState(board, rack, active=None), v.app, width))
    assert _check_areas(v, v.app, img, f"app layout {width}") > 10
    read = _check_read(v, v.app, v.app_templates, img, f"app layout {width}")
    assert read.board_tiles and read.rack_tiles          # the glyph steps ran too


def _screenshots():
    return sorted(glob.glob(os.path.join(SHOTS, "*.png"))) if SHOTS else []


@pytest.mark.skipif(not SHOTS, reason="set RUMMIKUB_SCREENSHOTS to a folder with the app's screenshots")
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_real_screenshots_match_scipy(vision, scale):
    v = vision
    paths = _screenshots()
    if not paths:
        pytest.skip(f"no PNG files in {SHOTS}")
    for path in paths:
        im = v.pil.open(path).convert("RGB")
        if scale != 1.0:
            im = im.resize((round(im.width * scale), round(im.height * scale)), v.pil.BILINEAR)
        img = np.asarray(im)
        what = f"{os.path.basename(path)} x{scale}"
        _check_areas(v, v.app, img, what)
        _check_read(v, v.app, v.app_templates, img, what)
