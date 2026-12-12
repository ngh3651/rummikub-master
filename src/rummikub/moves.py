"""Turn "table before -> table after" into physical moves a person can follow.

The solver only knows the final arrangement. A person (in the browser beta, or in
the real app with the coach) has to get there by picking tiles up and putting them
down. ``plan_moves`` keeps as many tiles in place as possible (old and new sets are
paired by largest overlap) and then lists each remaining move as
"take these tiles from here, put them there", grouped by source and destination.
Tiles of the same type are interchangeable, so only types are tracked.

This is the light, dependency-free planner the browser beta uses (it runs in Pyodide).
The coach (``coach/rearrange.py`` + ``coach/steps.py``) goes further for the real app:
it chooses, among equally good arrangements, the one needing the fewest drags (an
integer programme solved with HiGHS) and places every tile on the app's grid.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .tiles import COLOR_KO, JOKER, color_of, value_of

RACK = -1


@dataclass
class Move:
    tiles: list[int]                 # tile types moved together
    src: int                         # index of an old set, or RACK
    dst_old: Optional[int] = None    # index of the old set this target grows out of
    dst_new: Optional[int] = None    # number of a brand-new set (0, 1, ...)
    target: int = 0                  # index into the target arrangement (-1 = back to the rack)
    to_rack: bool = False            # put back on the rack (a tile placed this turn that isn't needed)


@dataclass
class Plan:
    moves: list[Move]
    target_of_old: dict = field(default_factory=dict)   # old set index -> target index
    new_sets: list[int] = field(default_factory=list)    # target indices that start empty


def _overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


def plan_moves(old_sets: Sequence[Sequence[int]], target_sets: Sequence[Sequence[int]]) -> Plan:
    """``old_sets``: current table sets; ``target_sets``: final sets.

    The target may need tiles from the rack, and the current table may hold tiles put
    down this turn that the target does not use (they go back to the rack first)."""
    old = [Counter(s) for s in old_sets]
    tgt = [Counter(s) for s in target_sets]
    # pair old and target sets, largest overlap first (identical sets pair first)
    pairs = sorted(((_overlap(o, t), -abs(sum(o.values()) - sum(t.values())), i, j)
                    for i, o in enumerate(old) for j, t in enumerate(tgt)), reverse=True)
    old_to_t: dict[int, int] = {}
    t_to_old: dict[int, int] = {}
    for ov, _, i, j in pairs:
        # a set that keeps a single tile is really a new set: saying "add to the 9-group"
        # when the 9-group becomes a run would only confuse
        if ov < 2 and ov < sum(old[i].values()):
            continue
        if i not in old_to_t and j not in t_to_old:
            old_to_t[i] = j
            t_to_old[j] = i
    # tiles that must leave each old set
    leaving = []
    for i, o in enumerate(old):
        keep = o & tgt[old_to_t[i]] if i in old_to_t else Counter()
        leaving.append(o - keep)
    total_old, total_tgt = sum(old, Counter()), sum(tgt, Counter())
    rack = total_tgt - total_old
    # changed sets that grow out of an old set first (in table order), then new sets
    order = sorted((j for j in range(len(tgt)) if j in t_to_old), key=lambda j: t_to_old[j])
    new_sets = [j for j in range(len(tgt)) if j not in t_to_old]
    new_no = {j: k for k, j in enumerate(new_sets)}
    moves: list[Move] = []
    for j in order + new_sets:
        have = old[t_to_old[j]] & tgt[j] if j in t_to_old else Counter()
        need = tgt[j] - have
        if not need:
            continue
        by_src: dict[int, list[int]] = {}
        for t in sorted(need, key=lambda t: (t == JOKER, t)):
            for _ in range(need[t]):
                src = next((i for i, lv in enumerate(leaving) if lv[t] > 0), RACK)
                if src == RACK:
                    rack[t] -= 1
                else:
                    leaving[src][t] -= 1
                by_src.setdefault(src, []).append(t)
        for src in sorted(by_src, key=lambda s: (s == RACK, s)):
            moves.append(Move(by_src[src], src, t_to_old.get(j), new_no.get(j), j))
    assert all(v == 0 for v in rack.values()), "target is not old tiles + rack tiles"
    back = [Move(sorted(lv.elements()), i, target=-1, to_rack=True) for i, lv in enumerate(leaving) if +lv]
    assert sum((Counter(m.tiles) for m in back), Counter()) == total_old - total_tgt
    return Plan(back + moves, old_to_t, new_sets)


# ---------------------------------------------------------------------- wording (Korean)
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩"


def tile_ko(t: int) -> str:
    return "조커" if t == JOKER else f"{COLOR_KO[color_of(t)]} {value_of(t)}"


def tiles_ko(ts: Sequence[int]) -> str:
    return ", ".join(tile_ko(t) for t in ts)


def set_ko(s: Sequence[int]) -> str:
    """Short name of a set as players say it: "빨강 3~6" or "7 그룹(검정·파랑·노랑)"."""
    if len(s) == 1:
        return tile_ko(s[0])
    real = [t for t in s if t != JOKER]
    nj = len(s) - len(real)
    if not real:
        return "조커 묶음"
    vals = sorted(value_of(t) for t in real)
    cols = {color_of(t) for t in real}
    joker = f" + 조커{nj if nj > 1 else ''}" if nj else ""
    if len(cols) == 1 and len(set(vals)) == len(vals) and (len(vals) > 1 or nj):
        return f"{COLOR_KO[color_of(real[0])]} {vals[0]}~{vals[-1]}{joker}"
    v = vals[0]
    order = sorted(color_of(t) for t in real)
    return f"{v} 그룹({'·'.join(COLOR_KO[c] for c in order)}){joker}"


_NUM_BATCHIM = {1: True, 2: False, 3: True, 4: False, 5: False, 6: True, 7: True, 8: True, 9: False,
                10: True, 11: True, 12: False, 13: True}


def _eul(word: str) -> str:
    """Object particle 을/를 for the last word (Korean reading of numbers)."""
    last = word.rstrip()[-1]
    if last.isdigit():
        n = int(word.rstrip().split()[-1]) if word.rstrip().split()[-1].isdigit() else int(last)
        return "을" if _NUM_BATCHIM.get(n, True) else "를"
    code = ord(last) - 0xAC00
    if 0 <= code < 11172:
        return "을" if code % 28 else "를"
    return "을(를)"


def describe(plan: Plan, old_sets: Sequence[Sequence[int]]) -> list[str]:
    out = []
    for m in plan.moves:
        src = "내 패" if m.src == RACK else f"[{set_ko(old_sets[m.src])}] 묶음"
        if m.to_rack:
            what = tiles_ko(m.tiles)
            out.append(f"{src}에서 {what}{_eul(what)} 빼서 내 패로 돌려놓기")
            continue
        if m.dst_new is not None:
            dst = f"새 묶음 {_CIRCLED[m.dst_new] if m.dst_new < len(_CIRCLED) else m.dst_new + 1}"
        else:
            dst = f"[{set_ko(old_sets[m.dst_old])}] 묶음"
        what = tiles_ko(m.tiles)
        out.append(f"{src}에서 {what}{_eul(what)} 빼서 {dst}에 놓기")
    return out
