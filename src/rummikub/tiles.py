"""Tile encoding.

A tile *type* is an int in [0, 53):
    type = color * 13 + (value - 1)   for normal tiles (color 0..3, value 1..13)
    type = 52                          for the joker

Collections of tiles are stored as *count vectors*: a list/tuple of 53 ints where
entry t is how many copies of tile type t are present. Since the table can be freely
rearranged every turn, a count vector is the full description of the table (the
concrete arrangement into sets is only needed for display).
"""

from __future__ import annotations

from typing import Iterable, Sequence

NUM_COLORS = 4
MAX_VALUE = 13
NUM_NORMAL = NUM_COLORS * MAX_VALUE  # 52
JOKER = NUM_NORMAL  # 52
NUM_TYPES = NUM_NORMAL + 1  # 53

# K = black, R = red, B = blue, Y = yellow/orange
COLOR_NAMES = ("K", "R", "B", "Y")
COLOR_KO = ("검정", "빨강", "파랑", "노랑")

Counts = list[int]


def tile_type(color: int, value: int) -> int:
    if not (0 <= color < NUM_COLORS and 1 <= value <= MAX_VALUE):
        raise ValueError(f"bad tile color={color} value={value}")
    return color * MAX_VALUE + (value - 1)


def color_of(t: int) -> int:
    return t // MAX_VALUE


def value_of(t: int) -> int:
    return t % MAX_VALUE + 1


def is_joker(t: int) -> bool:
    return t == JOKER


def format_tile(t: int) -> str:
    if t == JOKER:
        return "J"
    return f"{COLOR_NAMES[color_of(t)]}{value_of(t)}"


def parse_tile(s: str) -> int:
    s = s.strip().upper()
    if s in ("J", "JK", "JOKER", "*"):
        return JOKER
    if not s or s[0] not in COLOR_NAMES:
        raise ValueError(f"cannot parse tile {s!r}")
    return tile_type(COLOR_NAMES.index(s[0]), int(s[1:]))


def parse_tiles(s: str) -> list[int]:
    """Parse a whitespace/comma separated list like ``"R5 R6 J K13"``."""
    return [parse_tile(x) for x in s.replace(",", " ").split()]


def empty_counts() -> Counts:
    return [0] * NUM_TYPES


def counts_from_tiles(tiles: Iterable[int]) -> Counts:
    c = empty_counts()
    for t in tiles:
        c[t] += 1
    return c


def tiles_from_counts(c: Sequence[int]) -> list[int]:
    out: list[int] = []
    for t, n in enumerate(c):
        out.extend([t] * n)
    return out


def add_counts(a: Sequence[int], b: Sequence[int]) -> Counts:
    return [x + y for x, y in zip(a, b)]


def sub_counts(a: Sequence[int], b: Sequence[int]) -> Counts:
    out = [x - y for x, y in zip(a, b)]
    if min(out) < 0:
        raise ValueError("count subtraction went negative")
    return out


def is_subset(a: Sequence[int], b: Sequence[int]) -> bool:
    """True if multiset a is contained in multiset b."""
    return all(x <= y for x, y in zip(a, b))


def total(c: Sequence[int]) -> int:
    return sum(c)


def format_counts(c: Sequence[int]) -> str:
    return " ".join(format_tile(t) for t in tiles_from_counts(c))


def full_deck(copies: int = 2, jokers: int = 2) -> Counts:
    c = [copies] * NUM_NORMAL + [jokers]
    return c


def rack_value(c: Sequence[int], joker_penalty: int = 30) -> int:
    """Penalty value of tiles left on a rack (face values, jokers = joker_penalty)."""
    v = sum(value_of(t) * c[t] for t in range(NUM_NORMAL))
    return v + joker_penalty * c[JOKER]
