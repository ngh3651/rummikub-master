"""Human vs AI session for the browser beta (runs in Pyodide; NumPy-free).

The JavaScript UI keeps the table as a list of sets the human can rearrange tile by
tile. Python is the single source of truth for the rules: it validates every set,
checks the move with the same engine the AI was trained on, plays the AI's turn and
keeps the table layout stable (sets the AI did not touch stay where they were).
All public methods take and return JSON strings.
"""

from __future__ import annotations

import json
import random
from typing import Callable, Optional, Sequence

from . import calibration as _calibration
from . import solver
from .agents import GreedyAgent
from .game import Action, GameState, Rules
from .lite import LiteValueAgent
from .moves import RACK, describe, plan_moves
from .sets import Placed
from .tiles import (
    COLOR_NAMES,
    JOKER,
    MAX_VALUE,
    NUM_TYPES,
    add_counts,
    color_of,
    counts_from_tiles,
    format_tile,
    is_subset,
    sub_counts,
    tile_type,
    total,
    value_of,
)

HUMAN, AI = 0, 1
# the beta AI and its hints: check the opponent's immediate go-out for the 6 best moves in
# 24 dealt worlds, and give the same position the same move (agents/lookahead.py)
THREAT_WORLDS = 24


def _sort_key(p: Placed):
    return (value_of(p[1]), color_of(p[1]))


def place_set(tiles: Sequence[int]) -> Optional[list[Placed]]:
    """Assign jokers and order a set for display; None if it is not a valid set."""
    tiles = list(tiles)
    real = [t for t in tiles if t != JOKER]
    nj = len(tiles) - len(real)
    if len(tiles) < 3 or not real:
        return None
    vals = {value_of(t) for t in real}
    cols = [color_of(t) for t in real]
    # run first (a joker next to a single tile reads more naturally as a run)
    if len(set(cols)) == 1 and len(vals) == len(real) and len(tiles) <= MAX_VALUE:
        c = cols[0]
        lo, hi = min(vals), max(vals)
        gaps = (hi - lo + 1) - len(real)
        if gaps <= nj:
            extra = nj - gaps
            up = min(extra, MAX_VALUE - hi)
            lo -= extra - up
            hi += up
            if lo >= 1:
                out = []
                for v in range(lo, hi + 1):
                    t = tile_type(c, v)
                    out.append((t, t) if v in vals else (JOKER, t))
                return out
    if len(tiles) <= 4 and len(vals) == 1 and len(set(cols)) == len(cols):
        v = next(iter(vals))
        free = [c for c in range(len(COLOR_NAMES)) if c not in cols]
        out = [(t, t) for t in real] + [(JOKER, tile_type(c, v)) for c in free[:nj]]
        return sorted(out, key=_sort_key)
    return None


def set_points(placed: Sequence[Placed]) -> int:
    return sum(value_of(rep) for _, rep in placed)


def keep_layout(old_sets: list[list[Placed]], table: Sequence[int]) -> list[list[Placed]]:
    """New arrangement of ``table`` that keeps as many of ``old_sets`` intact as possible."""
    remaining = list(table)
    kept = []
    for s in old_sets:
        c = counts_from_tiles(t for t, _ in s)
        if is_subset(c, remaining) and solver.can_arrange(sub_counts(remaining, c)):
            kept.append(list(s))
            remaining = sub_counts(remaining, c)
    rest = solver.arrange(remaining) if total(remaining) else []
    return kept + [sorted(s, key=_sort_key) for s in (rest or [])]


def _tile_json(t: int) -> dict:
    return {"t": t, "c": -1 if t == JOKER else color_of(t), "v": 0 if t == JOKER else value_of(t),
            "name": format_tile(t)}


def _placed_json(s: Sequence[Placed]) -> list[dict]:
    return [{**_tile_json(t), "rep": rep, "rv": value_of(rep), "rc": color_of(rep)} for t, rep in s]


def _tiles_of(counts: Sequence[int]) -> list[int]:
    return [t for t in range(NUM_TYPES) for _ in range(counts[t])]


def _steps_json(old_sets, plan) -> list[dict]:
    return [{"tiles": m.tiles, "src": m.src, "dst_old": m.dst_old, "dst_new": m.dst_new,
             "to_rack": m.to_rack, "text": text} for m, text in zip(plan.moves, describe(plan, old_sets))]


class Session:
    def __init__(self, predict: Optional[Callable] = None, opponent: str = "value",
                 seed: Optional[int] = None, human_first: Optional[bool] = None,
                 calibration: Optional[dict] = None):
        self.rng = random.Random(seed)
        # per-opponent display correction of the network's estimate (rummikub.calibration)
        self.calibration = calibration or {}
        if human_first is None:
            human_first = self.rng.random() < 0.5
        self.rules = Rules(num_players=2)
        self.g = GameState.new(self.rules, seed=self.rng.randrange(2**31),
                               first_player=HUMAN if human_first else AI)
        self.predict = predict
        if opponent == "value" and predict is not None:
            self.ai = LiteValueAgent(predict, version=2, seed=self.rng.randrange(2**31),
                                     threat_worlds=THREAT_WORLDS, deterministic=True)
            self.opponent = "value"
        else:
            self.ai = GreedyAgent("tiles")
            self.opponent = "greedy"
        self.layout: list[list[Placed]] = []
        self.log: list[dict] = []
        self.last_ai_tiles: list[int] = []
        self.ai_estimate: Optional[float] = None
        self.ai_risk: Optional[float] = None

    # ------------------------------------------------------------------ views
    def state(self) -> str:
        g = self.g
        out = {
            "rack": [_tile_json(t) for t in _tiles_of(g.hands[HUMAN])],
            "table": [_placed_json(s) for s in self.layout],
            "ai_count": total(g.hands[AI]),
            "pool": len(g.pool),
            "melded": list(g.melded),
            "turn": "human" if g.current == HUMAN else "ai",
            "turn_no": g.turn,
            "done": g.done,
            "opponent": self.opponent,
            "log": self.log[-30:],
            "last_ai_tiles": self.last_ai_tiles,
            "ai_estimate": self.ai_estimate if self.opponent == "value" else None,
            "ai_risk": self.ai_risk if self.opponent == "value" else None,
            "initial_meld": self.rules.initial_meld,
        }
        if g.done:
            out["winners"] = ["human" if w == HUMAN else "ai" for w in g.winners]
            out["scores"] = g.scores()
            out["ai_rack"] = [_tile_json(t) for t in _tiles_of(g.hands[AI])]
        return json.dumps(out)

    def check(self, sets_json: str) -> str:
        """Validate a work-in-progress table: per-set validity/order and whether it can be submitted."""
        sets = json.loads(sets_json)
        placed = [place_set(s) for s in sets]
        res = {"sets": [None if p is None else _placed_json(p) for p in placed]}
        ok, msg, S, pts = self._validate(sets, placed)
        res.update(ok=ok, message=msg, played=sum(S) if S else 0, meld_points=pts)
        return json.dumps(res)

    def _validate(self, sets, placed):
        g = self.g
        if g.done or g.current != HUMAN:
            return False, "내 차례가 아니에요", None, 0
        newc = counts_from_tiles(t for s in sets for t in s)
        S = sub_counts(newc, g.table) if is_subset(g.table, newc) else None
        if S is None:
            return False, "테이블에 있던 타일은 내 패로 가져올 수 없어요", None, 0
        if not is_subset(S, g.hands[HUMAN]):
            return False, "내 패에 없는 타일이 있어요", None, 0
        pts = 0
        if not g.melded[HUMAN]:
            old = sorted(tuple(sorted(t for t, _ in s)) for s in self.layout)
            new = [tuple(sorted(s)) for s in sets]
            for o in old:
                if o in new:
                    new.remove(o)
                else:
                    return False, "등록 전에는 테이블의 묶음을 건드릴 수 없어요", S, 0
            pts = sum(set_points(p) for s, p in zip(sets, placed)
                      if p is not None and tuple(sorted(s)) in new)
        if total(S) == 0:
            return False, "내 패에서 한 장 이상 내야 해요", S, pts
        if any(p is None for p in placed):
            return False, "올바르지 않은 묶음이 있어요 (빨간 테두리)", S, pts
        if not g.melded[HUMAN] and pts < self.rules.initial_meld:
            return False, f"첫 등록은 내 타일로만 {self.rules.initial_meld}점 이상이어야 해요 (지금 {pts}점)", S, pts
        if not g.is_legal(Action.put(S), HUMAN):
            return False, "규칙에 맞지 않는 수예요", S, pts
        return True, "", S, pts

    # ------------------------------------------------------------------ moves
    def human_play(self, sets_json: str) -> str:
        sets = json.loads(sets_json)
        placed = [place_set(s) for s in sets]
        ok, msg, S, _ = self._validate(sets, placed)
        if not ok:
            return json.dumps({"ok": False, "message": msg})
        self.g.step(Action.put(S))
        self.layout = [p for p in placed if p]
        self.log.append({"who": "human", "kind": "play", "tiles": [format_tile(t) for t in _tiles_of(S)]})
        self.last_ai_tiles = []
        return json.dumps({"ok": True})

    def human_draw(self) -> str:
        g = self.g
        if g.done or g.current != HUMAN:
            return json.dumps({"ok": False, "message": "내 차례가 아니에요"})
        before = list(g.hands[HUMAN])
        empty = not g.pool
        g.step(Action.draw())
        drawn = [t for t in range(NUM_TYPES) if g.hands[HUMAN][t] > before[t]]
        self.log.append({"who": "human", "kind": "pass" if empty else "draw",
                         "tiles": [format_tile(t) for t in drawn]})
        self.last_ai_tiles = []
        return json.dumps({"ok": True, "drawn": drawn[0] if drawn else None})

    def ai_move(self) -> str:
        g = self.g
        if g.done or g.current != AI:
            return json.dumps({"ok": False})
        obs = g.observation(AI)
        if isinstance(self.ai, LiteValueAgent):
            best = self.ai.analyse(obs, prune=True)[0]
            # same correction as the hints (AI-vs-AI fit), so both numbers tell one story
            self.ai_estimate = self._shown_win(best, "value", total(g.hands[HUMAN]), total(g.hands[AI]))
            self.ai_risk = best.risk
            act = Action.draw() if best.play is None else Action.put(best.play)
        else:
            act = self.ai.act(obs)
        empty = not g.pool
        g.step(act)
        if act.is_draw:
            self.last_ai_tiles = []
            self.log.append({"who": "ai", "kind": "pass" if empty else "draw", "tiles": []})
        else:
            self.layout = keep_layout(self.layout, g.table)
            self.last_ai_tiles = _tiles_of(act.play)
            self.log.append({"who": "ai", "kind": "play",
                             "tiles": [format_tile(t) for t in self.last_ai_tiles]})
        return json.dumps({"ok": True})

    def plan(self, sets_json: str, target_json: str) -> str:
        """Moves from the table as it is on screen now to a target arrangement (re-planned
        after every move the person makes, so the guide can follow along)."""
        cur = [list(s) for s in json.loads(sets_json) if s]
        tgt = [list(s) for s in json.loads(target_json) if s]
        try:
            plan = plan_moves(cur, tgt)
        except AssertionError:  # a table tile went missing: cannot reach the target from here
            return json.dumps({"ok": False, "steps": []})
        return json.dumps({"ok": True, "steps": _steps_json(cur, plan)})

    def _shown_win(self, option, opponent: str, opp_tiles: int, mine: int) -> float:
        """The win estimate shown to a person: exactly 1 for a move that empties the rack,
        else the agent's score with the per-opponent display correction."""
        if option.wins:
            return 1.0
        coef = self.calibration.get(opponent)
        return _calibration.apply(coef, option.score, opp_tiles, mine) if coef else option.score

    def hint(self) -> str:
        """The value network's view of the human's options: top plays with win estimates,
        and for each the chance that the opponent could go out right after it."""
        g = self.g
        if self.predict is None or g.done or g.current != HUMAN:
            return json.dumps({"ok": False, "options": []})
        agent = LiteValueAgent(self.predict, version=2, seed=g.turn, threat_worlds=THREAT_WORLDS,
                               deterministic=True)
        analysed = agent.analyse(g.observation(HUMAN))
        options = []
        coef = self.calibration.get(self.opponent)
        opp_tiles, mine = total(g.hands[AI]), total(g.hands[HUMAN])
        for o in analysed[:4]:
            S = o.play
            win = self._shown_win(o, self.opponent, opp_tiles, mine)
            item = {"win": win, "raw": o.score, "value": o.value, "risk": o.risk, "wins": o.wins,
                    "calibrated": bool(coef) and not o.wins, "draw": S is None}
            if S is not None:
                item["tiles"] = [_tile_json(t) for t in _tiles_of(S)]
                if g.melded[HUMAN]:
                    arr = keep_layout(self.layout, add_counts(g.table, S))
                else:
                    arr = self.layout + [sorted(s, key=_sort_key) for s in solver.arrange(S) or []]
                item["table"] = [_placed_json(s) for s in arr]
                old = [[t for t, _ in s] for s in self.layout]
                plan = plan_moves(old, [[t for t, _ in s] for s in arr])
                item["steps"] = _steps_json(old, plan)
            options.append(item)
        return json.dumps({"ok": True, "options": options})
