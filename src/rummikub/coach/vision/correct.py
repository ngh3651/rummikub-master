"""Fix doubtful reads with the rules of the game.

Idea from Vandevelde et al., *Enhancing Computer Vision with Knowledge: a Rummikub
Case Study* (arXiv:2411.18172): the recogniser gives a few candidates per tile;
the rules say which combinations are possible.

* every set on the table must be a valid group or run (when it is not my turn - during
  my own turn a half-built set is legitimately invalid, so only *close* alternatives
  are used),
* no tile exists more than twice (jokers: twice) across table + rack.

Only alternatives whose score is within ``margin`` of the best read are considered,
so a confidently read tile is never changed just to make a set valid.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from ...tiles import NUM_TYPES, format_tile
from ..board import is_valid_ordered
from .recognize import ScreenRead, TileRead


@dataclass
class Correction:
    where: str
    before: int
    after: int

    def __str__(self) -> str:
        return f"{self.where}: {format_tile(self.before)} -> {format_tile(self.after)}"


def _alts(tr: TileRead, margin: float) -> list[tuple[int, float]]:
    best = tr.candidates[0][1]
    return [(t, s) for t, s in tr.candidates[:4] if best - s <= margin]


def correct(read: ScreenRead, margin: float = 0.12, max_changes: int = 2) -> list[Correction]:
    """Apply rule-based fixes to ``read`` in place; returns what was changed."""
    fixes: list[Correction] = []
    by_cell = {tr.cell: tr for tr in read.board_tiles}
    for s in read.board.sets():
        if s.is_valid:
            continue
        trs = [by_cell[c] for c in s.cells if c in by_cell]
        if len(trs) != len(s.tiles):
            continue
        options = [_alts(tr, margin) for tr in trs]
        best = None
        doubtful = [i for i, o in enumerate(options) if len(o) > 1]
        for k in range(1, max_changes + 1):
            for idx in itertools.combinations(doubtful, k):
                for choice in itertools.product(*[options[i][1:] for i in idx]):
                    tiles = list(s.tiles)
                    loss = 0.0
                    for i, (t, sc) in zip(idx, choice):
                        tiles[i] = t
                        loss += trs[i].candidates[0][1] - sc
                    if is_valid_ordered(tiles) and (best is None or loss < best[0]):
                        best = (loss, tiles)
            if best is not None:
                break
        if best is None:
            continue
        for cell, tr, t in zip(s.cells, trs, best[1]):
            if t != tr.tile:
                fixes.append(Correction(f"테이블 {cell}", tr.tile, t))
                tr.tile = t
                read.board.cells[cell] = t
    # copy limit: 2 of each tile (and 2 jokers) across table + rack
    everything = read.board_tiles + read.rack_tiles
    counts = [0] * NUM_TYPES
    for tr in everything:
        counts[tr.tile] += 1
    for t in range(NUM_TYPES):
        while counts[t] > 2:
            holders = sorted((tr for tr in everything if tr.tile == t), key=lambda tr: tr.confidence)
            moved = False
            for tr in holders:
                for alt, sc in _alts(tr, margin)[1:]:
                    if counts[alt] < 2:
                        where = "테이블" if tr in read.board_tiles else "내 패"
                        fixes.append(Correction(f"{where} {tr.cell}", t, alt))
                        counts[t] -= 1
                        counts[alt] += 1
                        if tr in read.board_tiles:
                            read.board.cells[tr.cell] = alt
                        else:
                            read.rack[t] -= 1
                            read.rack[alt] += 1
                        tr.tile = alt
                        moved = True
                        break
                if moved:
                    break
            if not moved:
                read.warnings.append(f"{format_tile(t)}가 {counts[t]}장 보입니다 (최대 2장)")
                break
    return fixes
