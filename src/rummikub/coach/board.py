"""The table as the app shows it: tiles sitting in the cells of a grid.

The engine only needs the table as a multiset, but a coach that tells a person
"take the yellow 2 out of the 2-2-2-2 group and put it next to the blue 2" needs the
*physical* layout. In the official app (and in most Rummikub apps) tiles snap to a
grid and a set is a horizontal row of adjacent occupied cells; sets are separated
by at least one empty cell. ``Board`` models exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from ..sets import is_valid_set
from ..tiles import COLOR_KO, JOKER, MAX_VALUE, NUM_TYPES, Counts, color_of, value_of

Cell = tuple[int, int]  # (row, col)


@dataclass(frozen=True)
class TableSet:
    """A maximal horizontal run of occupied cells."""

    row: int
    col: int
    tiles: tuple[int, ...]

    @property
    def cells(self) -> list[Cell]:
        return [(self.row, self.col + i) for i in range(len(self.tiles))]

    @property
    def end_col(self) -> int:  # exclusive
        return self.col + len(self.tiles)

    @property
    def is_valid(self) -> bool:
        return is_valid_ordered(self.tiles)


@dataclass
class Board:
    rows: int
    cols: int
    cells: dict[Cell, int] = field(default_factory=dict)

    # ---------------------------------------------------------------- building
    @classmethod
    def from_sets(cls, rows: int, cols: int, sets: Iterable[tuple[int, int, Sequence[int]]]) -> "Board":
        b = cls(rows, cols)
        for r, c, tiles in sets:
            for i, t in enumerate(tiles):
                b.put((r, c + i), t)
        return b

    @classmethod
    def auto_layout(cls, sets: Sequence[Sequence[int]], rows: int = 8, cols: int = 20) -> "Board":
        """Lay sets out left-to-right, top-to-bottom with one empty cell between them."""
        b = cls(rows, cols)
        r, c = 0, 0
        for s in sets:
            if c + len(s) > cols:
                r, c = r + 1, 0
            if r >= rows:
                raise ValueError("sets do not fit on the board")
            for i, t in enumerate(s):
                b.put((r, c + i), t)
            c += len(s) + 1
        return b

    def copy(self) -> "Board":
        return Board(self.rows, self.cols, dict(self.cells))

    # ---------------------------------------------------------------- editing
    def inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols

    def is_free(self, cell: Cell) -> bool:
        return self.inside(cell) and cell not in self.cells

    def put(self, cell: Cell, tile: int) -> None:
        if not self.inside(cell):
            raise ValueError(f"cell {cell} outside the {self.rows}x{self.cols} board")
        if cell in self.cells:
            raise ValueError(f"cell {cell} is occupied")
        self.cells[cell] = tile

    def take(self, cell: Cell) -> int:
        return self.cells.pop(cell)

    # ---------------------------------------------------------------- queries
    def sets(self) -> list[TableSet]:
        out: list[TableSet] = []
        for r in range(self.rows):
            c = 0
            while c < self.cols:
                if (r, c) in self.cells:
                    start = c
                    tiles = []
                    while (r, c) in self.cells:
                        tiles.append(self.cells[(r, c)])
                        c += 1
                    out.append(TableSet(r, start, tuple(tiles)))
                else:
                    c += 1
        return out

    def set_at(self, cell: Cell) -> Optional[TableSet]:
        for s in self.sets():
            if s.row == cell[0] and s.col <= cell[1] < s.end_col:
                return s
        return None

    def counts(self) -> Counts:
        c = [0] * NUM_TYPES
        for t in self.cells.values():
            c[t] += 1
        return c

    def is_valid(self) -> bool:
        return all(s.is_valid for s in self.sets())

    def structure(self) -> list[tuple[int, ...]]:
        """Position-free description: sorted list of sorted set contents."""
        return sorted(tuple(sorted(s.tiles)) for s in self.sets())

    def __str__(self) -> str:
        from ..tiles import format_tile

        lines = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                t = self.cells.get((r, c))
                row.append(" . " if t is None else f"{format_tile(t):>3}")
            lines.append("".join(row).rstrip())
        while lines and not lines[-1].strip(" ."):
            lines.pop()
        return "\n".join(lines)


def is_valid_ordered(tiles: Sequence[int], min_size: int = 3) -> bool:
    """Validity of a set *as laid out*: a run must also be in increasing order."""
    if not is_valid_set(tiles, min_size):
        return False
    real = [(i, t) for i, t in enumerate(tiles) if t != JOKER]
    colors = {color_of(t) for _, t in real}
    values = {value_of(t) for _, t in real}
    if len(values) == 1 and len(tiles) <= 4 and len(colors) == len(real):
        return True  # a group: any order
    if len(colors) != 1:
        return False
    # run laid out left to right: value = base + position for every real tile
    base = {value_of(t) - i for i, t in real}
    if len(base) != 1:
        return False
    b = base.pop()
    return b >= 1 and b + len(tiles) - 1 <= MAX_VALUE


# -------------------------------------------------------------------- Korean text

def tile_ko(t: int) -> str:
    return "조커" if t == JOKER else f"{COLOR_KO[color_of(t)]} {value_of(t)}"


def set_ko(tiles: Sequence[int]) -> str:
    """Short human description of a set's content, e.g. '빨강 3-4-5' or '7 그룹(검정·파랑·조커)'."""
    tiles = list(tiles)
    real = [t for t in tiles if t != JOKER]
    if not real:
        return f"조커 {len(tiles)}장"
    if len(tiles) == 1:
        return tile_ko(tiles[0])
    colors = {color_of(t) for t in real}
    values = [value_of(t) for t in real]
    if len(colors) == 1 and len(set(values)) == len(values):
        parts = ["조커" if t == JOKER else str(value_of(t)) for t in tiles]
        return f"{COLOR_KO[color_of(real[0])]} " + "-".join(parts)
    if len(set(values)) == 1 and len(colors) == len(real):
        names = ["조커" if t == JOKER else COLOR_KO[color_of(t)] for t in tiles]
        return f"{values[0]} 그룹(" + "·".join(names) + ")"
    return ", ".join(tile_ko(t) for t in tiles)


def where_ko(cell: Cell, rows: int, cols: int) -> str:
    r, c = cell
    third = "왼쪽" if c < cols / 3 else ("가운데" if c < 2 * cols / 3 else "오른쪽")
    return f"위에서 {r + 1}번째 줄 {third}"
