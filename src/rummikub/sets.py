"""Validity of a single set (group or run).

Two flavours:
* ``is_valid_placed_set`` checks an explicit arrangement where every joker already
  has the tile it represents: a list of ``(tile, represents)`` pairs.
* ``is_valid_set`` checks a list of raw tiles, asking whether *some* joker
  assignment makes it a valid group or run. Useful for parsing real boards.
"""

from __future__ import annotations

from typing import Sequence

from .tiles import JOKER, MAX_VALUE, color_of, value_of

Placed = tuple[int, int]  # (actual tile type, represented normal tile type)


def is_valid_placed_set(placed: Sequence[Placed], min_size: int = 3) -> bool:
    if len(placed) < min_size:
        return False
    reps = []
    for tile, rep in placed:
        if rep == JOKER or not (0 <= rep < JOKER):
            return False
        if tile != JOKER and tile != rep:
            return False
        reps.append(rep)
    if all(t == JOKER for t, _ in placed):
        return False  # a set needs at least one real tile
    values = {value_of(r) for r in reps}
    colors = [color_of(r) for r in reps]
    # group: same value, all colours distinct, size <= 4
    if len(values) == 1 and len(set(colors)) == len(colors) and len(reps) <= 4:
        return True
    # run: same colour, consecutive distinct values
    if len(set(colors)) == 1:
        vs = sorted(value_of(r) for r in reps)
        if all(b == a + 1 for a, b in zip(vs, vs[1:])):
            return True
    return False


def is_valid_set(tiles: Sequence[int], min_size: int = 3) -> bool:
    if len(tiles) < min_size:
        return False
    real = [t for t in tiles if t != JOKER]
    n = len(tiles)
    if not real:
        return False
    # group
    if n <= 4:
        vals = {value_of(t) for t in real}
        cols = [color_of(t) for t in real]
        if len(vals) == 1 and len(set(cols)) == len(cols):
            return True
    # run
    cols = {color_of(t) for t in real}
    if len(cols) == 1 and n <= MAX_VALUE:
        vs = [value_of(t) for t in real]
        if len(set(vs)) == len(vs):
            span = max(vs) - min(vs) + 1
            if span <= n:
                return True  # jokers fill the gaps and extend at an end (n <= 13)
    return False
