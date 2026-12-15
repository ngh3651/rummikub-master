"""Nightly training on GitHub Actions (PLAN_V2 stage 3).

The workflow ``.github/workflows/train-nightly.yml`` runs one job per variant of
``configs/nightly.json``: it restores the variant's checkpoint from the
``training-nightly`` pre-release, trains for a fixed time, saves the checkpoint back,
measures the model the way the beta plays (threat check on, same position -> same move)
and publishes the numbers. The same commands work locally:

    python scripts/nightly.py plan                          # for the workflow: variants, minutes, deals
    python scripts/nightly.py restore --variant signal --archive signal.tar.gz
    python scripts/nightly.py train --variant signal --minutes 5
    python scripts/nightly.py eval --variant signal --deals 20 --out eval/signal.json
    python scripts/nightly.py eval --reference --deals 20 --out eval/m5.json
    python scripts/nightly.py report --evals eval --history history.csv --out report.md

``generation`` in the config marks one series of nights: a checkpoint or a history row
from another generation is ignored, so bumping it starts every variant over. Every
variant is measured on the same deals (fixed seeds), so two variants can be
compared deal by deal. The 2-player matches use the duplicate format (every deal twice,
racks swapped); the 4-player match is plain games with the first seat rotating.

The result of every game is kept (``results``, one character per game, see
``encode_scores``), and the report compares every variant with the reference model
on the same deals: the mean of the per-deal differences and its 95% interval. With
split draws each seat gets the same tiles whatever the other seat does, so two
similar models facing the same deal mostly end the same way, and the paired
difference is far less noisy than two separate win rates.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time

# Self-play runs one process per core; tiny matrix products are fastest single-threaded.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rummikub.arena import run_duplicate_parallel, run_match_parallel, wilson  # noqa: E402
from rummikub.game import Rules  # noqa: E402
from rummikub.train import TrainConfig, Trainer  # noqa: E402

CONFIG = ROOT / "configs" / "nightly.json"
KST = dt.timezone(dt.timedelta(hours=9))   # the night starts at 00:23 in Korea, 15:23 UTC the day before


def today() -> str:
    """The date of the night, as the person reading the results counts it."""
    return dt.datetime.now(KST).date().isoformat()
PR_MINUTES, PR_DEALS = 2, 2          # a pull request only checks that every step works
NIGHT_MINUTES, NIGHT_DEALS = 270, 300
MAX_MINUTES = 290


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text())


def train_config(name: str, minutes: float, conf: dict, runs: str = "runs") -> TrainConfig:
    if name not in conf["variants"]:
        raise SystemExit(f"unknown variant {name!r}; configs/nightly.json has {sorted(conf['variants'])}")
    opts = {**conf["defaults"], **conf["variants"][name]}
    known = TrainConfig.__dataclass_fields__
    bad = sorted(set(opts) - set(known))
    if bad:
        raise SystemExit(f"unknown training options {bad}")
    opts = {k: tuple(v) if isinstance(v, list) else v for k, v in opts.items()}
    if opts.get("init_weights") and not Path(opts["init_weights"]).is_absolute():
        opts["init_weights"] = str(ROOT / opts["init_weights"])
    return TrainConfig(out=f"{runs}/{name}", minutes=minutes, **opts)


def plan(env: dict, conf: dict) -> dict:
    """What tonight's run does: ``EVENT`` (pull_request = a short check of every step) and,
    for a manual run, ``ONLY`` (comma-separated variants), ``MINUTES`` and ``DEALS``."""
    names = list(conf["variants"])
    only = [v.strip() for v in env.get("ONLY", "").split(",") if v.strip()]
    if only:
        unknown = [v for v in only if v not in names]
        if unknown:
            raise SystemExit(f"unknown variants {unknown}")
        names = only
    if env.get("EVENT") == "pull_request":
        minutes, deals = PR_MINUTES, PR_DEALS
    else:
        # a job may run 6 hours: setup, training, measuring and uploads must all fit
        minutes = min(MAX_MINUTES, float(env.get("MINUTES") or NIGHT_MINUTES))
        deals = int(env.get("DEALS") or NIGHT_DEALS)
    return {"variants": json.dumps(names), "minutes": f"{minutes:g}", "deals": str(deals),
            "train_timeout": str(int(minutes) + 15)}


def cmd_plan(a) -> None:
    for k, v in plan(dict(os.environ), load_config(a.config)).items():
        print(f"{k}={v}")


def cmd_key(a) -> None:
    print(eval_key(load_config(a.config), a.deals))


def generation(conf: dict) -> str:
    return str(conf.get("generation", ""))


def restore(variant: str, archive: Path, conf: dict, runs: str = "runs") -> bool:
    """Unpack a variant's checkpoint into ``runs/<variant>`` if it belongs to the current
    generation; otherwise leave nothing behind, so training starts from the configured
    weights. Returns whether it was restored."""
    import shutil
    import tarfile

    target = Path(runs) / variant
    shutil.rmtree(target, ignore_errors=True)
    Path(runs).mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        names = tf.getnames()
        if any(n != variant and not n.startswith(variant + "/") for n in names):
            raise SystemExit(f"{archive} holds files outside {variant}/")
        tf.extractall(runs, filter="data")
    mark = target / "generation"
    if not mark.exists() or mark.read_text().strip() != generation(conf):
        shutil.rmtree(target, ignore_errors=True)
        return False
    return True


def cmd_restore(a) -> None:
    conf = load_config(a.config)
    if restore(a.variant, Path(a.archive), conf, a.runs):
        with open(Path(a.runs) / a.variant / "state.pkl", "rb") as f:
            print(f"{a.variant}: continuing after {pickle.load(f)['games']} games")
    else:
        print(f"{a.variant}: the checkpoint is from another generation; starting from the configured weights")


def cmd_train(a) -> None:
    conf = load_config(a.config)
    cfg = train_config(a.variant, a.minutes, conf, a.runs)
    tr = Trainer(cfg)
    (Path(cfg.out) / "generation").write_text(generation(conf))
    before, t0 = tr.games, time.time()
    tr.run()
    night = {"date": today(), "games_before": before, "games_after": tr.games,
             "minutes": round((time.time() - t0) / 60, 1)}
    (Path(cfg.out) / "night.json").write_text(json.dumps(night))
    print(f"{a.variant}: {tr.games - before} games in {night['minutes']} min "
          f"({(tr.games - before) / max(1e-9, night['minutes'] / 60):.0f}/hour), {tr.games} in total", flush=True)


EVAL_FORMAT = 2       # 2: every game's result is stored (a cached reference without them is measured again)
SCORE_CHARS = "0123456789abc"   # a game's result for the measured model in twelfths: ties split 1/2, 1/3, 1/4


def encode_scores(xs) -> str:
    return "".join(SCORE_CHARS[round(x * 12)] for x in xs)


def decode_scores(s: str) -> list[float]:
    return [SCORE_CHARS.index(c) / 12 for c in s]


def eval_key(conf: dict, deals: int) -> str:
    return hashlib.sha256(json.dumps([conf["eval"], deals, EVAL_FORMAT], sort_keys=True).encode()).hexdigest()[:12]


def measure(agent: str, conf: dict, deals: int, workers=None) -> dict:
    ev = conf["eval"]
    out = {"two_player": {}, "four_player": {}}
    for k, opp in enumerate(ev["two_player"]):
        r = run_duplicate_parallel([agent, opp], deals, seed=ev["seed"] + k * 1_000_000, workers=workers)
        lo, hi = r.interval()
        out["two_player"][opp] = {"deals": deals, "win": round(r.win_rate, 4), "lo": round(lo, 4),
                                  "hi": round(hi, 4), "turns": round(r.mean_turns, 1),
                                  "results": encode_scores(r.game_scores)}
    opp = ev["four_player"]
    games = 2 * deals
    r = run_match_parallel([agent, opp, opp, opp], games, Rules(num_players=4),
                           seed=ev["seed"] + 50_000_000, workers=workers)
    lo, hi = wilson(r.wins[0], games)
    out["four_player"] = {"opponent": opp, "games": games, "win": round(r.wins[0] / games, 4),
                          "lo": round(lo, 4), "hi": round(hi, 4), "turns": round(r.mean_turns, 1),
                          "results": encode_scores(r.game_scores)}
    return out


def cmd_eval(a) -> None:
    conf = load_config(a.config)
    t0 = time.time()
    if a.reference:
        name, model = Path(conf["eval"]["reference"]).stem, str(ROOT / conf["eval"]["reference"])
        info = {}
    else:
        name, run = a.variant, Path(a.runs) / a.variant
        model = str(run / "value.npz")
        if not Path(model).exists():
            raise SystemExit(f"{model} does not exist: nothing was trained")
        with open(run / "state.pkl", "rb") as f:
            st = pickle.load(f)
        gb = st.get("games_by_n", {})
        info = {"games": st["games"], "iteration": st["iteration"],
                "games_2p": gb.get(2, 0), "games_3p": gb.get(3, 0), "games_4p": gb.get(4, 0)}
        night = run / "night.json"
        if night.exists():
            nt = json.loads(night.read_text())
            g = nt["games_after"] - nt["games_before"]
            info["night"] = {"games": g, "minutes": nt["minutes"],
                             "games_per_hour": round(g / max(1e-9, nt["minutes"] / 60))}
    agent = conf["eval"]["agent"].format(model=model)
    res = {"name": name, "agent": agent, "key": eval_key(conf, a.deals), "date": today(),
           "commit": _commit(), **info, **measure(agent, conf, a.deals, a.workers)}
    res["seconds"] = round(time.time() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def _commit() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


# ------------------------------------------------------------------ report
LABELS = {"greedy-tiles": "greedy 2인", "tactician": "tactician 2인", "hoarder99": "참는 봇 2인"}
HISTORY_FIELDS = ["date", "generation", "name", "games", "night_games", "games_per_hour", "commit"]


def _label(opp: str) -> str:
    if opp in LABELS:
        return LABELS[opp]
    if opp.startswith("value:"):
        return Path(opp.split(":", 1)[1].split("?")[0]).stem + "와 2인"
    return opp + " 2인"


def _cell(r: dict) -> str:
    return f"{r['win']:.1%} ({r['lo']:.1%}~{r['hi']:.1%})"


def paired_difference(a: dict, b: dict, per_deal: int) -> tuple[float, float, float] | None:
    """Mean of ``a`` minus ``b`` over the same deals and its 95% interval, from the stored
    results; ``per_deal`` games make one unit (2 for the duplicate format). None when
    the two were not measured on the same games."""
    ra, rb = a.get("results"), b.get("results")
    if not ra or not rb or len(ra) != len(rb) or len(ra) < 2 * per_deal:
        return None
    xa, xb = decode_scores(ra), decode_scores(rb)
    d = [(sum(xa[i:i + per_deal]) - sum(xb[i:i + per_deal])) / per_deal for i in range(0, len(xa), per_deal)]
    n = len(d)
    m = sum(d) / n
    half = 1.96 * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
    return m, m - half, m + half


def _diff_cell(p) -> str:
    if p is None:
        return "-"
    m, lo, hi = p
    text = f"{100 * m:+.1f}%p ({100 * lo:+.1f}~{100 * hi:+.1f})"
    return f"**{text}**" if lo > 0 or hi < 0 else text


def report(evals: list[dict], date: str) -> str:
    """A markdown page (Korean, it is shown on the release) with one row per model."""
    if not evals:
        return f"# 밤 학습 결과 ({date})\n\n측정 결과가 없습니다. 실행 기록을 확인해 주세요.\n"
    opps = list(evals[0]["two_player"])
    four = evals[0]["four_player"]
    head = ["모델", "누적 학습 판", "오늘 학습 (시간당)"] + [_label(o) for o in opps] + [f"{four['opponent']} 셋과 4인"]
    lines = [f"# 밤 학습 결과 ({date})", "",
             "GitHub Actions에서 변형마다 러너 1개로 학습하고, 끝난 뒤 모두 같은 판으로 쟀습니다. "
             "잴 때는 베타와 같은 설정(위협 계산, 같은 국면 같은 수)으로 둡니다.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in evals:
        night = e.get("night")
        row = [f"**{e['name']}**", f"{e['games']:,}" if "games" in e else "기준",
               f"{night['games']:,}판 ({night['games_per_hour']:,}/시간)" if night else "-"]
        row += [_cell(e["two_player"][o]) if o in e["two_player"] else "-" for o in opps]
        row.append(_cell(e["four_player"]))
        lines.append("| " + " | ".join(row) + " |")
    d = evals[0]["two_player"][opps[0]]["deals"]
    lines += ["", f"2인은 같은 패를 자리 바꿔 두 번 두는 방식으로 {d}패({2 * d}판), "
              f"4인은 {four['games']}판입니다. 괄호는 95% 신뢰구간입니다. "
              "모델 파일과 체크포인트는 이 릴리스의 첨부 파일에 있습니다.", ""]
    ref = next((e for e in evals if "games" not in e), None)
    others = [e for e in evals if "games" in e]
    if ref is not None and others:
        lines += [f"## {ref['name']}와 같은 패로 비교", "",
                  f"각 모델의 결과에서 같은 패, 같은 뽑기 순서로 둔 {ref['name']}의 결과를 패마다 빼고 평균했습니다. "
                  f"+는 {ref['name']}보다 낫다는 뜻입니다. 괄호는 95% 구간이고, "
                  "굵은 칸은 구간에 0이 들어가지 않아 차이가 확실한 칸입니다.", "",
                  "| " + " | ".join(["모델"] + [_label(o) for o in opps] + [f"{four['opponent']} 셋과 4인"]) + " |",
                  "|" + "---|" * (len(opps) + 2)]
        for e in others:
            same = e.get("key") == ref.get("key")
            row = [f"**{e['name']}**"]
            row += [_diff_cell(paired_difference(e["two_player"][o], ref["two_player"][o], 2)
                               if same and o in e["two_player"] and o in ref["two_player"] else None) for o in opps]
            row.append(_diff_cell(paired_difference(e["four_player"], ref["four_player"], 1) if same else None))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def history_rows(evals: list[dict], date: str, gen: str = "") -> list[dict]:
    rows = []
    for e in evals:
        night = e.get("night") or {}
        row = {"date": date, "generation": gen, "name": e["name"], "games": e.get("games", ""),
               "night_games": night.get("games", ""),
               "games_per_hour": night.get("games_per_hour", ""), "commit": e.get("commit", "")}
        for opp, r in e["two_player"].items():
            row[_label(opp)] = r["win"]
        row[f"{e['four_player']['opponent']} 4p"] = e["four_player"]["win"]
        rows.append(row)
    return rows


def cmd_report(a) -> None:
    evals = [json.loads(p.read_text()) for p in sorted(Path(a.evals).rglob("*.json"))]
    ref = [e for e in evals if "games" not in e]
    evals = ref + sorted((e for e in evals if "games" in e), key=lambda e: e["name"])
    date = a.date or today()
    Path(a.out).write_text(report(evals, date))
    if a.history:
        path = Path(a.history)
        gen = generation(load_config(a.config))
        old = [r for r in csv.DictReader(path.open()) if r.get("generation", "") == gen] if path.exists() else []
        new = history_rows([e for e in evals if "games" in e], date, gen)
        fields = list(HISTORY_FIELDS)
        for r in old + new:
            fields += [k for k in r if k not in fields]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(old + new)
    print(Path(a.out).read_text())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    k = sub.add_parser("key", help="fingerprint of the measuring setup (reuse a reference result)")
    k.add_argument("--deals", type=int, default=NIGHT_DEALS)
    rs = sub.add_parser("restore", help="unpack a checkpoint if it is from the current generation")
    rs.add_argument("--variant", required=True)
    rs.add_argument("--archive", required=True)
    rs.add_argument("--runs", default="runs")
    t = sub.add_parser("train")
    t.add_argument("--variant", required=True)
    t.add_argument("--minutes", type=float, default=NIGHT_MINUTES)
    t.add_argument("--runs", default="runs")
    e = sub.add_parser("eval")
    e.add_argument("--variant")
    e.add_argument("--reference", action="store_true", help="measure the reference model (m5) instead")
    e.add_argument("--deals", type=int, default=NIGHT_DEALS)
    e.add_argument("--runs", default="runs")
    e.add_argument("--workers", type=int, default=None)
    e.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--evals", required=True, help="folder with the eval JSON files")
    r.add_argument("--history", default="", help="CSV to append tonight's rows to")
    r.add_argument("--date", default="")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "eval" and not (a.reference or a.variant):
        ap.error("eval needs --variant or --reference")
    {"plan": cmd_plan, "key": cmd_key, "restore": cmd_restore, "train": cmd_train, "eval": cmd_eval,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
