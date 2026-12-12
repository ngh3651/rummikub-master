"""Turn a target arrangement into single-tile drags a person can follow.

``rearrange.plan`` decides *which* sets the table should end up with and which
current set each one grows out of. Here we decide *where* every target set sits on
the grid, which physical tile goes where, and in what order to drag them, and we
write each drag as one short Korean instruction:

    1. 내 패의 파랑 2를 빈 곳(위에서 4번째 줄 왼쪽)에 놓으세요
    2. '2 그룹(검정·빨강·노랑·파랑)' 묶음에서 노랑 2를 파랑 2 오른쪽에 붙이세요
    ...

``boards[i]`` is the expected table after ``i`` drags, so the tracker can confirm each
drag on screen before showing the next one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from ..tiles import JOKER, MAX_VALUE, Counts, color_of, value_of
from .board import Board, Cell, TableSet, set_ko, tile_ko, where_ko
from .rearrange import Rearrangement, TargetSet, plan as plan_rearrangement

SECONDS_PER_DRAG = 4.0      # first guess; calibrate per user from recorded turns
SECONDS_OVERHEAD = 3.0      # reading the advice, pressing "done"


@dataclass
class Step:
    tile: int
    src: Optional[Cell]          # None = from the rack
    dst: Cell
    text: str
    temporary: bool = False      # parked to free a cell, will move again


@dataclass
class MovePlan:
    start: Board
    rack: Counts
    played: Counts
    steps: list[Step]
    boards: list[Board]          # boards[i] = table after i steps
    racks: list[Counts]          # racks[i] = rack after i steps
    rearrangement: Optional[Rearrangement] = None
    notes: list[str] = field(default_factory=list)

    @property
    def final(self) -> Board:
        return self.boards[-1]

    @property
    def drags(self) -> int:
        return len(self.steps)

    def seconds(self, per_drag: float = SECONDS_PER_DRAG, overhead: float = SECONDS_OVERHEAD) -> float:
        return overhead + per_drag * self.drags

    def script(self) -> list[str]:
        return [f"{i + 1}. {s.text}" for i, s in enumerate(self.steps)]


class NoRoom(RuntimeError):
    """The grid has no space left for a new set."""


# ---------------------------------------------------------------------------- geometry

def _run_orderings(tiles: Sequence[int]) -> list[list[int]]:
    """Left-to-right layouts of a run (jokers not filling a gap may sit at either end)."""
    real = sorted((t for t in tiles if t != JOKER), key=value_of)
    nj = len(tiles) - len(real)
    if not real:
        return [list(tiles)]
    vmin, vmax = value_of(real[0]), value_of(real[-1])
    free = nj - ((vmax - vmin + 1) - len(real))
    by_val = {value_of(t): t for t in real}
    out = []
    for k in range(free + 1):
        lo, hi = vmin - k, vmax + (free - k)
        if lo >= 1 and hi <= MAX_VALUE:
            out.append([by_val.get(v, JOKER) for v in range(lo, hi + 1)])
    return out


def _is_run(placed: Sequence[tuple[int, int]]) -> bool:
    reps = [r for _, r in placed]
    return len(reps) > 1 and len({color_of(r) for r in reps}) == 1 and len({value_of(r) for r in reps}) == len(reps)


def _best_block(row: int, placed, piece: dict[int, int], starts: Sequence[int],
                allowed: Callable[[int, int], bool], board: Optional[Board] = None):
    """Best position of a target set in ``row``: (stay, start, left-to-right tiles) or None.

    ``piece`` maps column -> tile for the tiles of the anchor that may stay put.
    """
    tiles = [t for t, _ in placed]
    n = len(tiles)
    best = None

    def consider(stay, s, seq):
        nonlocal best
        empty = 0 if board is None else sum(1 for j in range(n) if board.is_free((row, s + j)))
        key = (stay, empty)
        if best is None or key > best[0]:
            best = (key, s, seq)

    if _is_run(placed):
        for seq in _run_orderings(tiles):
            cand = {col - j for j, t in enumerate(seq) for col, pt in piece.items() if pt == t}
            for s in cand:
                if allowed(s, n):
                    consider(sum(1 for j, t in enumerate(seq) if piece.get(s + j) == t), s, seq)
    else:  # group: any order, so every target tile already inside the block can stay
        for s in starts:
            if not allowed(s, n):
                continue
            rest = list(tiles)
            seq: list[Optional[int]] = []
            for j in range(n):
                t = piece.get(s + j)
                if t is not None and t in rest:
                    rest.remove(t)
                    seq.append(t)
                else:
                    seq.append(None)
            stay = n - len(rest)
            seq = [x if x is not None else rest.pop(0) for x in seq]
            consider(stay, s, seq)
    if best is None:
        return None
    return best[0][0], best[1], best[2]


def _piece(cs: TableSet, lo: int, hi: int) -> dict[int, int]:
    return {cs.col + i: cs.tiles[i] for i in range(lo, hi)}


def board_gain_fn(board: Board, current: list[TableSet]):
    """gain_fn for rearrange.plan: tiles that can stay if a pattern grows from an anchor,
    given the walls of the *current* board (other sets and the one-cell margin)."""
    def span(cs: TableSet, lo: int, hi: int) -> tuple[int, int]:
        r = cs.row
        a, b = cs.col + lo, cs.col + hi
        if lo > 0:            # piece made by a split: the split cell is the gap
            left = a
        else:
            c = a - 1
            while c >= 0 and (r, c) not in board.cells:
                c -= 1
            left = 0 if c < 0 else c + 2
        if hi < len(cs.tiles):
            right = b
        else:
            c = b
            while c < board.cols and (r, c) not in board.cells:
                c += 1
            right = board.cols if c >= board.cols else c - 1
        return left, right

    cache: dict = {}

    def gain(pattern, anchor) -> int:
        key = (pattern.placed, anchor)
        if key not in cache:
            cs = current[anchor.set_index]
            left, right = span(cs, anchor.lo, anchor.hi)
            n = pattern.size
            res = _best_block(cs.row, pattern.placed, _piece(cs, anchor.lo, anchor.hi),
                              range(left, right - n + 1), lambda s, m: left <= s and s + m <= right)
            cache[key] = 0 if res is None else res[0]
        return cache[key]

    return gain


class _Grid:
    def __init__(self, board: Board, reserved=()):
        self.board = board
        self.reserved: dict[Cell, int] = {c: -1 for c in reserved}

    def fits(self, row: int, start: int, n: int) -> bool:
        b = self.board
        if row < 0 or row >= b.rows or start < 0 or start + n > b.cols:
            return False
        for c in range(start - 1, start + n + 1):  # block + one margin cell each side
            if (row, c) in self.reserved:
                return False
        return True

    def reserve(self, row: int, start: int, tiles: Sequence[int]) -> None:
        for i, t in enumerate(tiles):
            self.reserved[(row, start + i)] = t


def _place_targets(board: Board, current: list[TableSet], targets: list[TargetSet],
                   frozen: Sequence[Cell] = ()) -> dict[Cell, int]:
    grid = _Grid(board)
    for c in frozen:
        grid.reserved[c] = board.cells[c]
    order = sorted(range(len(targets)), key=lambda i: (targets[i].anchor is None, -targets[i].kept))
    for i in order:
        tg = targets[i]
        n = len(tg.placed)
        if tg.anchor is not None:
            cs = current[tg.anchor.set_index]
            res = _best_block(cs.row, tg.placed, _piece(cs, tg.anchor.lo, tg.anchor.hi),
                              range(cs.col - n, cs.end_col + 1), lambda s, m: grid.fits(cs.row, s, m), board)
            if res is not None and res[0] > 0:
                grid.reserve(cs.row, res[1], res[2])
                continue
        seq = _run_orderings(tg.tiles)[0] if _is_run(tg.placed) else tg.tiles
        spot = _free_spot(board, grid, n)
        if spot is None:
            raise NoRoom("테이블에 새 묶음을 놓을 빈 곳이 없습니다")
        grid.reserve(spot[0], spot[1], seq)
    return grid.reserved


def _free_spot(board: Board, grid: _Grid, n: int) -> Optional[Cell]:
    """Prefer a spot that is empty right now (no waiting for tiles to leave) and that
    keeps off the outermost columns (half hidden or out of reach on some screens)."""
    best, best_key = None, None
    for r in range(board.rows):
        for s in range(board.cols - n + 1):
            if not grid.fits(r, s, n):
                continue
            empty_now = all(board.is_free((r, c)) for c in range(s - 1, s + n + 1) if 0 <= c < board.cols)
            edge = s == 0 or s + n == board.cols
            key = (not empty_now, edge)
            if best_key is None or key < best_key:
                best, best_key = (r, s), key
                if key == (False, False):
                    return best
    return best


# ---------------------------------------------------------------------------- moves

def _assign_sources(board: Board, final: dict[Cell, int], rack_play: Counts) -> list[tuple[int, Optional[Cell], Cell]]:
    """Which physical tile fills each final cell. Returns moves (tile, src or None=rack, dst)."""
    stay = {c for c, t in final.items() if board.cells.get(c) == t}
    need: dict[int, list[Cell]] = {}
    for c, t in sorted(final.items()):
        if c not in stay:
            need.setdefault(t, []).append(c)
    leaving: dict[int, list[Cell]] = {}
    for c, t in sorted(board.cells.items()):
        if c not in stay:
            leaving.setdefault(t, []).append(c)
    moves = []
    for t, dsts in need.items():
        srcs = list(leaving.get(t, []))
        n_rack = len(dsts) - len(srcs)
        if n_rack != rack_play[t]:
            raise AssertionError(f"tile bookkeeping failed for {tile_ko(t)}")
        # nearest table source first (same row, then column distance); rack fills the rest
        for d in dsts:
            if srcs:
                srcs.sort(key=lambda s: (s[0] != d[0], abs(s[0] - d[0]) + abs(s[1] - d[1])))
                moves.append((t, srcs.pop(0), d))
            else:
                moves.append((t, None, d))
    return moves


def _final_sets(final: dict[Cell, int], rows: int, cols: int) -> list[TableSet]:
    return Board(rows, cols, dict(final)).sets()


def _describe_src(board: Board, tile: int, src: Optional[Cell]) -> str:
    if src is None:
        return f"내 패의 {tile_ko(tile)}"
    s = board.set_at(src)
    if s is None or len(s.tiles) == 1:
        return f"{where_ko(src, board.rows, board.cols)}에 있는 {tile_ko(tile)}"
    return f"'{set_ko(s.tiles)}' 묶음의 {tile_ko(tile)}"


def _describe_dst(board: Board, dst: Cell) -> str:
    r, c = dst
    left = board.cells.get((r, c - 1))
    right = board.cells.get((r, c + 1))
    if left is not None and right is not None:
        return f"{josa(tile_ko(left), '과', '와')} {tile_ko(right)} 사이 빈 칸에 넣으세요"
    if left is not None:
        s = board.set_at((r, c - 1))
        if s is not None and len(s.tiles) > 1:
            return f"'{set_ko(s.tiles)}' 오른쪽 끝에 붙이세요"
        return f"{tile_ko(left)} 오른쪽에 붙이세요"
    if right is not None:
        s = board.set_at((r, c + 1))
        if s is not None and len(s.tiles) > 1:
            return f"'{set_ko(s.tiles)}' 왼쪽 끝에 붙이세요"
        return f"{tile_ko(right)} 왼쪽에 붙이세요"
    return f"빈 곳({where_ko(dst, board.rows, board.cols)})에 놓으세요"


def _has_batchim(word: str) -> bool:
    """Does the last syllable (or the Korean reading of the last digit) end in a consonant?"""
    last = word.strip()[-1]
    if last.isdigit():
        return last in "013678"   # 영 일 삼 육 칠 팔
    code = ord(last) - 0xAC00
    return 0 <= code < 11172 and code % 28 != 0


def josa(word: str, with_batchim: str, without: str) -> str:
    return word + (with_batchim if _has_batchim(word) else without)


def _order_moves(board: Board, moves, final: dict[Cell, int]):
    """Group drags by target set (sets that pull tiles off the table first), keep cells free."""
    fsets = _final_sets(final, board.rows, board.cols)
    set_of = {}
    for k, s in enumerate(fsets):
        for c in s.cells:
            set_of[c] = k
    table_in = {}
    for t, src, dst in moves:
        table_in[set_of[dst]] = table_in.get(set_of[dst], 0) + (src is not None)
    rank = {k: (-table_in.get(k, 0), fsets[k].row, fsets[k].col) for k in range(len(fsets))}
    pending = sorted(moves, key=lambda m: (rank[set_of[m[2]]], m[2][1]))
    b = board.copy()
    out: list[tuple[int, Optional[Cell], Cell, bool]] = []
    current_set = None
    while pending:
        same = [i for i, m in enumerate(pending) if set_of[m[2]] == current_set]
        others = [i for i in range(len(pending)) if i not in same]
        for i in same + others:
            t, src, dst = pending[i]
            if b.is_free(dst):
                current_set = set_of[dst]
                pending.pop(i)
                out.append((t, src, dst, False))
                if src is not None:
                    b.take(src)
                b.put(dst, t)
                break
        else:
            # every remaining drag waits for a cell that a later drag empties: park one tile
            t, src, dst = pending[0]
            blocker_cell = dst
            bi = next(i for i, m in enumerate(pending) if m[1] == blocker_cell)
            bt, _, bdst = pending[bi]
            park = _free_spot(b, _Grid(b, set(final) | set(b.cells)), 1)
            if park is None:
                raise NoRoom("타일을 잠시 옮겨 둘 빈 곳이 없습니다")
            out.append((bt, blocker_cell, park, True))
            b.take(blocker_cell)
            b.put(park, bt)
            pending[bi] = (bt, park, bdst)
    return out


# ---------------------------------------------------------------------------- public API

def make_plan(
    board: Board,
    rack: Sequence[int],
    play: Optional[Sequence[int]] = None,
    *,
    melded: bool = True,
    frozen: Optional[Sequence[Cell]] = None,
    rearrangement: Optional[Rearrangement] = None,
    time_limit: float = 5.0,
) -> Optional[MovePlan]:
    """Single-drag instructions that turn ``board`` into a legal table containing ``play``.

    ``play=None`` lets the planner choose the play (most tiles, fewest drags).
    ``melded=False`` (initial meld): tiles that were on the table when the turn began
    may not be touched; pass them as ``frozen`` cells when re-planning mid-turn
    (default: everything currently on the table).
    Returns None if the play cannot be laid out legally.
    """
    if frozen is None:
        frozen = list(board.cells) if not melded else []
    frozen = [c for c in frozen if c in board.cells]
    fz = set(frozen)
    free_board = Board(board.rows, board.cols, {c: t for c, t in board.cells.items() if c not in fz})
    current = free_board.sets()
    if rearrangement is not None:
        rr = rearrangement
    elif not melded and not current:
        rr = plan_rearrangement([], list(rack), play, melded=False)
    else:
        rr = plan_rearrangement([list(s.tiles) for s in current], list(rack), play,
                                time_limit=time_limit, gain_fn=board_gain_fn(board, current))
    if rr is None:
        return None
    final = _place_targets(board, current, rr.targets, frozen)
    moves = _assign_sources(board, final, rr.played)
    ordered = _order_moves(board, moves, final)

    steps: list[Step] = []
    boards = [board.copy()]
    racks = [list(rack)]
    b = board.copy()
    rk = list(rack)
    for t, src, dst, temp in ordered:
        what = _describe_src(b, t, src)
        if src is not None:
            b.take(src)
        else:
            rk[t] -= 1
        where = _describe_dst(b, dst) if not temp else \
            f"잠시 빈 곳({where_ko(dst, b.rows, b.cols)})에 옮겨 두세요"
        b.put(dst, t)
        what = what[:-len(tile_ko(t))] + josa(tile_ko(t), "을", "를")
        steps.append(Step(t, src, dst, f"{what} {where}", temp))
        boards.append(b.copy())
        racks.append(list(rk))
    if not b.is_valid():
        bad = [set_ko(s.tiles) for s in b.sets() if not s.is_valid]
        raise AssertionError(f"planned table is not valid: {bad}")
    return MovePlan(board.copy(), list(rack), list(rr.played), steps, boards, racks, rr)
