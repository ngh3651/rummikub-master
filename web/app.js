// UI for the browser beta. Tiles move by drag and drop (finger or mouse), or by
// tapping tiles and then a "+" slot. All rules are checked by the Python engine in
// worker.js (single source of truth); this file only keeps the layout on screen.

const $ = (id) => document.getElementById(id);
const COLOR_KO = ["검정", "빨강", "파랑", "노랑"];
const COLOR_EN = ["K", "R", "B", "Y"];
const CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩";

// ---------------------------------------------------------------- worker RPC
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let seq = 0;
const pending = new Map();
let engineReady = false;
let loadingText = "엔진 불러오는 중…";

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "reply") {
    const p = pending.get(m.id);
    pending.delete(m.id);
    if (m.ok) p.res(m.result);
    else p.rej(new Error(m.error));
  } else if (m.type === "progress") {
    loadingText = m.text;
    if (!engineReady) showStart();
  } else if (m.type === "ready") {
    engineReady = true;
    showStart();
  } else if (m.type === "fatal") {
    showFatal(m.text);
  }
};
worker.onerror = (e) => showFatal(e.message || "worker error");

function call(cmd, args = {}) {
  return new Promise((res, rej) => {
    const id = ++seq;
    pending.set(id, { res, rej });
    worker.postMessage({ id, cmd, args });
  });
}

// ---------------------------------------------------------------- state
let S = null; // last engine state
let work = null; // { sets: [[tile]], rack: [tile] } while it's my turn (sets may be empty arrays)
let start = null; // snapshot of work at the start of my turn
let selected = new Set();
let lastCheck = null;
let busy = false;
let sortMode = "num";
let nextId = 1;
let guide = null; // step-by-step replay of an AI recommendation
const opts = { opponent: "value", first: "random" };

function tileObj(j, fromRack) {
  return { id: nextId++, t: j.t, c: j.c, v: j.v, fromRack, rep: j.t === 52 ? j.rv && COLOR_EN[j.rc] + j.rv : null };
}

function fromState() {
  work = {
    sets: S.table.map((s) => s.map((j) => tileObj(j, false))),
    rack: S.rack.map((j) => tileObj(j, true)),
  };
  const fresh = [...S.last_ai_tiles]; // highlight the tiles the AI just played
  for (const s of work.sets)
    for (const t of s) {
      const k = fresh.indexOf(t.t);
      if (k >= 0) {
        t.fresh = true;
        fresh.splice(k, 1);
      }
    }
  start = clone(work);
  selected.clear();
  lastCheck = null;
  guide = null;
}

const clone = (w) => ({
  sets: w.sets.map((s) => s.map((t) => ({ ...t, hl: null }))),
  rack: w.rack.map((t) => ({ ...t, hl: null })),
});
const myTurn = () => S && !S.done && S.turn === "human" && !busy;
const liveSets = () => (work ? work.sets.filter((s) => s.length) : []);
const sig = (w) => JSON.stringify({ s: w.sets.filter((s) => s.length).map((s) => s.map((t) => t.id)), r: w.rack.map((t) => t.id).sort() });
const changed = () => work && start && sig(work) !== sig(start);
const sortKey = (t) => (t.t === 52 ? 1e6 + t.id : sortMode === "num" ? t.v * 10 + t.c : t.c * 100 + t.v);
const tileName = (t) => (t.t === 52 ? "조커" : `${COLOR_KO[t.c]} ${t.v}`);

// ---------------------------------------------------------------- rendering
function tileEl(t, where) {
  const el = document.createElement("div");
  el.className = "tile " + (t.t === 52 ? "joker" : "c" + t.c);
  el.dataset.id = t.id;
  el.textContent = t.t === 52 ? "☺" : t.v;
  el.title = tileName(t);
  if (t.t === 52 && t.rep) {
    const r = document.createElement("span");
    r.className = "rep";
    r.textContent = "=" + t.rep;
    el.appendChild(r);
  }
  if (selected.has(t.id)) el.classList.add("sel");
  if (t.fresh) el.classList.add("fresh");
  if (t.hl) el.classList.add("hl-" + t.hl);
  if (where === "table" && t.fromRack) el.classList.add("mine");
  if (where === "table" && S && !S.melded[0] && !t.fromRack) el.classList.add("locked");
  if (where === "table" || where === "rack") el.addEventListener("pointerdown", (e) => onPointerDown(e, t, where, el));
  return el;
}

function slotEl(label, cls, onClick) {
  const el = document.createElement("div");
  el.className = "slot " + (cls || "");
  el.textContent = label;
  el.addEventListener("click", (e) => {
    e.stopPropagation();
    onClick();
  });
  return el;
}

function render() {
  const table = $("table");
  table.innerHTML = "";
  const picking = myTurn() && selected.size > 0;
  table.classList.toggle("picking", picking);
  const sets = work ? work.sets : [];
  sets.forEach((s, i) => {
    if (!s.length) return;
    const d = document.createElement("div");
    d.className = "set";
    d.dataset.idx = i;
    if (s.bad) d.classList.add("bad");
    if (s.hlDest) d.classList.add("dest");
    if (s.newNo != null) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = CIRCLED[s.newNo] || s.newNo + 1;
      d.appendChild(tag);
    }
    s.forEach((t) => d.appendChild(tileEl(t, "table")));
    if (picking && canTouchSet(i)) d.appendChild(slotEl("+", "", () => moveTiles([...selected], { kind: "set", idx: i })));
    table.appendChild(d);
  });
  // the "new set" drop zone sticks to the bottom of the table area so it is always reachable
  const nz = $("newzone");
  nz.hidden = !myTurn();
  nz.classList.toggle("dest", !!(guide && guide.newDest));
  nz.textContent = guide && guide.newDest ? `여기에 놓으면 새 묶음 ${guide.newDest}` : "+ 여기에 놓으면 새 묶음";
  if (!liveSets().length && !myTurn()) {
    const p = document.createElement("p");
    p.style.opacity = ".7";
    p.textContent = "테이블이 비어 있어요. 첫 등록은 내 타일로만 30점 이상.";
    table.appendChild(p);
  }

  const rack = $("rack");
  rack.innerHTML = "";
  rack.classList.toggle("picking", picking);
  const tiles = work ? [...work.rack].sort((a, b) => sortKey(a) - sortKey(b)) : [];
  tiles.forEach((t) => rack.appendChild(tileEl(t, "rack")));
  if (picking && [...selected].every((id) => findTile(id).tile.fromRack) && [...selected].some((id) => findTile(id).where !== "rack"))
    rack.appendChild(slotEl("↩", "", () => moveTiles([...selected], { kind: "rack" })));
  $("rackCount").textContent = tiles.length;

  if (S) {
    $("oppName").textContent = S.opponent === "value" ? "학습한 AI" : "그리디 봇";
    $("oppName").className = "chip" + (S.turn === "ai" && !S.done ? " turn" : "");
    $("oppCount").textContent = `패 ${S.ai_count}장`;
    $("poolCount").textContent = `더미 ${S.pool}장`;
    const est = $("aiEst");
    est.hidden = S.ai_estimate == null;
    if (S.ai_estimate != null)
      est.textContent = `AI가 보는 AI 승률 ${(S.ai_estimate * 100).toFixed(0)}%` +
        (S.ai_risk != null ? ` · 내가 곧바로 끝낼 확률(AI 추정) ${Math.round(S.ai_risk * 100)}%` : "");
    $("meldInfo").textContent = S.melded[0] ? "" : `등록 전 · ${lastCheck ? lastCheck.meld_points : 0}/${S.initial_meld}점`;
  }
  const ch = changed();
  $("btnDone").disabled = !(myTurn() && lastCheck && lastCheck.ok && ch);
  $("btnDraw").disabled = !myTurn() || ch;
  $("btnDraw").textContent = S && S.pool === 0 ? "패스" : "먹기";
  $("btnUndo").disabled = !myTurn() || (!ch && selected.size === 0);
  $("btnHint").disabled = !myTurn();
  renderGuide();
}

function setStatus(text, err = false, spin = false) {
  const st = $("status");
  st.className = "status" + (err ? " err" : "");
  st.innerHTML = (spin ? '<span class="spinner"></span>' : "") + escapeHtml(text || "");
}
const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---------------------------------------------------------------- moving tiles
function findTile(id) {
  for (let i = 0; i < work.sets.length; i++) {
    const k = work.sets[i].findIndex((t) => t.id === id);
    if (k >= 0) return { where: i, index: k, tile: work.sets[i][k] };
  }
  const k = work.rack.findIndex((t) => t.id === id);
  return { where: "rack", index: k, tile: work.rack[k] };
}

function canTouchSet(i) {
  // before the initial meld only sets made of my own tiles this turn may change
  return S.melded[0] || work.sets[i].every((t) => t.fromRack);
}

function movable(t, where) {
  return where === "rack" || S.melded[0] || t.fromRack;
}

function onTile(t, where) {
  if (!myTurn()) return;
  if (!movable(t, where)) {
    setStatus("등록 전에는 테이블에 있던 타일을 옮길 수 없어요.", true);
    return;
  }
  if (selected.has(t.id)) selected.delete(t.id);
  else selected.add(t.id);
  if (selected.size) setStatus("끌어다 놓거나, 옮길 곳의 + 를 누르세요.");
  render();
}

/** dest: {kind: "set", idx, at?} | {kind: "new"} | {kind: "rack"} */
function moveTiles(ids, dest) {
  const moving = ids.map((id) => findTile(id)).filter((m) => m.tile);
  if (dest.kind === "rack" && moving.some((m) => !m.tile.fromRack)) {
    setStatus("테이블에 있던 타일은 내 패로 가져올 수 없어요.", true);
    return false;
  }
  if (dest.kind === "set" && !canTouchSet(dest.idx)) {
    setStatus("등록 전에는 테이블의 묶음을 건드릴 수 없어요.", true);
    return false;
  }
  if (guide) snapshot();
  let target;
  if (dest.kind === "new") {
    target = [];
    work.sets.push(target);
  } else if (dest.kind === "rack") target = work.rack;
  else target = work.sets[dest.idx];
  let at = dest.at == null ? target.length : dest.at;
  for (const m of moving) {
    const src = m.where === "rack" ? work.rack : work.sets[m.where];
    const k = src.indexOf(m.tile);
    if (src === target && k < at) at--;
    src.splice(k, 1);
  }
  target.splice(at, 0, ...moving.map((m) => m.tile));
  work.sets = work.sets.filter((s) => s.length);
  selected.clear();
  if (guide) {
    for (const t of work.sets.flat().concat(work.rack)) if (t.hl === "dst") t.hl = null;
    for (const m of moving) m.tile.hl = "dst";
    replan(moving.length);
  } else check();
  return true;
}

async function check() {
  render();
  const live = liveSets();
  const res = await call("check", { sets: live.map((s) => s.map((t) => t.t)) });
  lastCheck = res;
  // show each valid set in its natural order, with what the jokers stand for
  res.sets.forEach((placed, i) => {
    const s = live[i];
    s.bad = placed === null;
    if (!placed) return;
    const pool = [...s];
    const ordered = placed.map((p) => {
      const t = pool.splice(pool.findIndex((x) => x.t === p.t), 1)[0];
      if (t.t === 52) t.rep = COLOR_EN[p.rc] + p.rv;
      return t;
    });
    s.splice(0, s.length, ...ordered);
  });
  if (!guide) {
    if (!changed()) setStatus("내 차례예요. 타일을 끌어다 놓으세요.");
    else if (res.ok) setStatus(`${res.played}장을 낼 수 있어요. 완료를 누르세요.`);
    else setStatus(res.message, res.played > 0);
  }
  render();
}

$("newzone").addEventListener("click", () => {
  if (!myTurn()) return;
  if (selected.size) moveTiles([...selected], { kind: "new" });
  else setStatus("타일을 끌어다 놓거나, 눌러서 고른 뒤 여기를 누르세요.");
});

// ---------------------------------------------------------------- drag and drop
let drag = null;

function onPointerDown(e, t, where, el) {
  if (!myTurn() || e.button > 0) return;
  e.preventDefault();
  drag = { t, where, el, x0: e.clientX, y0: e.clientY, active: false, pointerId: e.pointerId, target: null };
}

function startDrag(e) {
  const { t, where } = drag;
  if (!movable(t, where)) {
    setStatus("등록 전에는 테이블에 있던 타일을 옮길 수 없어요.", true);
    drag = null;
    return;
  }
  // dragging a selected tile carries the whole selection along
  let ids = selected.has(t.id) ? [...selected] : [t.id];
  ids = ids.filter((id) => {
    const f = findTile(id);
    return f.tile && movable(f.tile, f.where);
  });
  drag.ids = ids;
  drag.active = true;
  const ghost = document.createElement("div");
  ghost.id = "ghost";
  for (const id of ids) {
    const src = document.querySelector(`.tile[data-id="${id}"]`);
    if (src) {
      ghost.appendChild(src.cloneNode(true));
      src.classList.add("dragging");
    }
  }
  document.body.appendChild(ghost);
  drag.ghost = ghost;
  drag.touch = e.pointerType === "touch";
  moveGhost(e);
}

function moveGhost(e) {
  const g = drag.ghost;
  const lift = drag.touch ? 70 : 20; // keep the tile visible above the finger
  g.style.left = e.clientX - 20 + "px";
  g.style.top = e.clientY - lift - 30 + "px";
}

function hitTarget(x, y, ids) {
  const el = document.elementFromPoint(x, y);
  if (!el) return null;
  const setEl = el.closest(".set");
  if (setEl && setEl.classList.contains("newzone")) return { kind: "new", el: setEl };
  if (setEl && setEl.dataset.idx != null) {
    const idx = Number(setEl.dataset.idx);
    if (!canTouchSet(idx)) return { kind: "none" };
    let at = work.sets[idx].length;
    const tiles = [...setEl.querySelectorAll(".tile:not(.dragging)")];
    for (let k = 0; k < tiles.length; k++) {
      const r = tiles[k].getBoundingClientRect();
      if (y < r.bottom && x < r.left + r.width / 2) {
        at = work.sets[idx].findIndex((t) => t.id === Number(tiles[k].dataset.id));
        break;
      }
    }
    return { kind: "set", idx, at, el: setEl };
  }
  if (el.closest("#rack")) {
    const ok = ids.every((id) => findTile(id).tile.fromRack);
    return ok ? { kind: "rack", el: $("rack") } : { kind: "none" };
  }
  if (el.closest("main")) return { kind: "new", el: $("newzone") };
  return null;
}

window.addEventListener("pointermove", (e) => {
  if (!drag || e.pointerId !== drag.pointerId) return;
  if (!drag.active) {
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 6) return;
    startDrag(e);
    if (!drag) return;
  }
  e.preventDefault();
  moveGhost(e);
  drag.lx = e.clientX;
  drag.ly = e.clientY;
  updateTarget();
  edgeScroll();
}, { passive: false });

function updateTarget() {
  const tgt = hitTarget(drag.lx, drag.ly, drag.ids);
  if (drag.target && drag.target.el) drag.target.el.classList.remove("drop-ok");
  drag.target = tgt;
  if (tgt && tgt.el) tgt.el.classList.add("drop-ok");
}

/** the visible part of the table: <main> minus the sticky "new set" bar at its bottom */
function tableView() {
  const r = document.querySelector("main").getBoundingClientRect();
  const nz = $("newzone");
  const bottom = nz.hidden ? r.bottom : Math.min(r.bottom, nz.getBoundingClientRect().top);
  return { top: r.top, bottom };
}

/** keep scrolling the table while a dragged tile is held near its top or bottom edge */
function edgeScroll() {
  if (!drag || !drag.active || drag.scrolling) return;
  const main = document.querySelector("main");
  const speed = () => {
    if (!drag || !drag.active) return 0;
    const v = tableView(), y = drag.ly, zone = 44;
    if (y < v.top + zone) return -Math.min(14, Math.ceil((v.top + zone - y) / 3));
    if (y > v.bottom - zone && y < v.bottom) return Math.min(14, Math.ceil((y - (v.bottom - zone)) / 3));
    return 0;
  };
  if (!speed()) return;
  drag.scrolling = true;
  const step = () => {
    const sp = speed();
    const before = main.scrollTop;
    if (sp) main.scrollTop += sp;
    if (!sp || main.scrollTop === before) {
      if (drag) drag.scrolling = false;
      return;
    }
    updateTarget();
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/** scroll so the next step's tiles and their destination are both on screen (source first if both don't fit) */
function revealStep() {
  const els = [document.querySelector("#table .tile.hl-src"), document.querySelector("#table .set.dest")].filter(Boolean);
  if (!els.length) return;
  const v = tableView(), pad = 8;
  const rects = els.map((el) => el.getBoundingClientRect());
  const top = Math.min(...rects.map((r) => r.top)), bottom = Math.max(...rects.map((r) => r.bottom));
  if (top >= v.top + pad && bottom <= v.bottom - pad) return;
  let delta;
  if (bottom - top <= v.bottom - v.top - 2 * pad) delta = top < v.top + pad ? top - v.top - pad : bottom - v.bottom + pad;
  else delta = rects[0].top - v.top - pad;
  document.querySelector("main").scrollBy({ top: delta, behavior: "smooth" });
}

function endDrag(e, cancelled) {
  if (!drag || e.pointerId !== drag.pointerId) return;
  const d = drag;
  drag = null;
  if (!d.active) {
    if (!cancelled) onTile(d.t, d.where); // a tap selects
    return;
  }
  d.ghost.remove();
  if (d.target && d.target.el) d.target.el.classList.remove("drop-ok");
  const tgt = !cancelled && hitTarget(e.clientX, e.clientY, d.ids);
  if (tgt && tgt.kind !== "none") {
    const { el, ...dest } = tgt;
    if (moveTiles(d.ids, dest)) return;
  }
  render();
}
window.addEventListener("pointerup", (e) => endDrag(e, false));
window.addEventListener("pointercancel", (e) => endDrag(e, true));

// ---------------------------------------------------------------- turn actions
async function onDone() {
  if (!myTurn()) return;
  busy = true;
  render();
  const res = await call("play", { sets: liveSets().map((s) => s.map((t) => t.t)) });
  busy = false;
  if (!res.ok) {
    setStatus(res.message, true);
    render();
    return;
  }
  await afterHuman();
}

async function onDraw() {
  if (!myTurn()) return;
  busy = true;
  render();
  const res = await call("draw");
  busy = false;
  await afterHuman(res.drawn);
}

async function afterHuman(drawn) {
  S = await call("state");
  fromState();
  if (drawn != null) {
    const j = S.rack.find((x) => x.t === drawn);
    if (j) setStatus(`${j.t === 52 ? "조커" : COLOR_KO[j.c] + " " + j.v}을(를) 먹었어요.`);
  }
  render();
  await loop();
}

async function loop() {
  while (S && !S.done && S.turn === "ai") {
    busy = true;
    setStatus("AI가 생각 중…", false, true);
    render();
    const t0 = performance.now();
    await call("ai");
    const ms = performance.now() - t0;
    S = await call("state");
    busy = false;
    fromState();
    const last = S.log[S.log.length - 1];
    let msg = last.kind === "play" ? `AI가 ${last.tiles.length}장을 냈어요 (하늘색 테두리).` : last.kind === "draw" ? "AI가 한 장 먹었어요." : "AI가 패스했어요.";
    msg += ` · ${(ms / 1000).toFixed(1)}초`;
    setStatus(msg + (S.done ? "" : " 내 차례예요."));
    render();
  }
  if (S && S.done) showEnd();
  else if (S && S.turn === "human" && S.log.length === 0) setStatus("내가 먼저예요. 타일을 끌어다 놓으세요.");
}

function onUndo() {
  if (!myTurn()) return;
  work = clone(start);
  selected.clear();
  if (guide) {
    guide.history = [];
    guide.rem = null;
    replan();
  } else check();
}

// ---------------------------------------------------------------- AI hint + step-by-step guide
async function onHint() {
  if (!myTurn()) return;
  busy = true;
  setStatus("AI가 내 자리에서 생각 중…", false, true);
  render();
  const res = await call("hint");
  busy = false;
  setStatus("");
  render();
  const card = $("modalCard");
  const calibrated = res.options.some((o) => o.calibrated);
  const anyRisk = res.options.some((o) => o.risk != null);
  card.innerHTML = "<h2>AI 추천</h2><p class='muted'>학습한 AI가 내 자리라면 어떻게 할지와 내 예상 승률이에요. " +
    (calibrated
      ? "승률은 지금 상대와 실제로 수백 판 둬 본 결과로 보정했고, 추천대로 계속 둔다고 가정한 값이에요 (탐색 없이 한 수만 본 값이라 대략적이에요). "
      : "AI끼리 둔다고 가정한 값이라 대략적이에요. ") +
    "패를 다 내서 끝나는 수는 규칙상 승리라 100%예요." +
    (anyRisk ? " \"상대가 바로 끝낼 확률\"은 안 보이는 타일을 상대 패로 여러 번 나눠 보고, 이 수 다음 차례에 상대가 패를 다 낼 수 있는 경우를 센 값이에요." : "") +
    "</p>";
  res.options.forEach((o, i) => {
    const d = document.createElement("div");
    d.className = "opt";
    const what = o.wins
      ? `${o.tiles.length}장 내고 끝내기 (승리) · ${o.steps.length}단계`
      : o.draw ? (S.pool ? "한 장 먹기" : "패스") : `${o.tiles.length}장 내기 · ${o.steps.length}단계`;
    const risk = o.risk != null && !o.wins ? ` · 상대가 바로 끝낼 확률 ${Math.round(o.risk * 100)}%` : "";
    const pct = o.wins ? "100%" : `${(o.win * 100).toFixed(1)}%`;
    d.innerHTML = `<div><span class="win">${pct}</span> · ${i === 0 ? "최선 · " : ""}${what}<span class="muted">${risk}</span></div>`;
    if (!o.draw) {
      const ts = document.createElement("div");
      ts.className = "tiles";
      o.tiles.forEach((j) => ts.appendChild(tileEl(tileObj(j, true), "hint")));
      d.appendChild(ts);
      const row = document.createElement("div");
      row.className = "row";
      const b1 = document.createElement("button");
      b1.className = "on";
      b1.textContent = "단계별로 보기";
      b1.onclick = () => {
        closeModal();
        startGuide(o);
      };
      const b2 = document.createElement("button");
      b2.textContent = "한 번에 놓기";
      b2.onclick = () => {
        closeModal();
        startGuide(o, true);
      };
      row.append(b1, b2);
      d.appendChild(row);
    }
    card.appendChild(d);
  });
  const close = document.createElement("button");
  close.className = "go";
  close.textContent = "닫기";
  close.onclick = closeModal;
  card.appendChild(close);
  $("modal").hidden = false;
}

// The guide follows the person: after every move (theirs or "다음") it re-plans from the
// table as it is now to the recommended table, so it never has to close.
async function startGuide(option, all = false) {
  work = clone(start);
  selected.clear();
  guide = { target: option.table.map((s) => s.map((j) => j.t)), win: option.win, steps: [], history: [], rem: null, msg: "", seq: 0 };
  await replan();
  if (all) await guideAll();
}

const stepTiles = (steps) => steps.reduce((n, st) => n + st.tiles.length, 0);

async function replan(moved = 0) {
  if (!guide) return;
  const g = guide;
  const seq = ++g.seq;
  const live = liveSets();
  const res = await call("plan", { sets: live.map((s) => s.map((t) => t.t)), target: g.target });
  if (guide !== g || seq !== g.seq) return; // a newer move already re-planned
  g.steps = res.ok ? res.steps : [];
  g.live = live;
  const rem = stepTiles(g.steps);
  if (!res.ok) g.msg = "추천 배치로 갈 수 없는 상태예요. 되돌리기를 눌러 주세요.";
  else if (moved && g.rem != null) g.msg = rem === g.rem - moved ? "좋아요! 👍" : rem < g.rem ? "좋아요, 계속 가요." : "다르게 옮겼네요. 지금 테이블에서 다시 계산했어요.";
  else g.msg = "";
  g.rem = rem;
  markStep();
  await check();
  revealStep();
}

function clearMarks() {
  for (const s of work.sets) {
    s.hlDest = false;
    for (const t of s) if (t.hl === "src") t.hl = null;
  }
  for (const t of work.rack) if (t.hl === "src") t.hl = null;
  $("rack").classList.remove("dest");
  if (guide) guide.newDest = null;
}

function clearAllMarks() {
  for (const s of work.sets) for (const t of s) t.hl = null;
  for (const t of work.rack) t.hl = null;
}

/** highlight the tiles of the next step (yellow) and where they go (dashed outline) */
function markStep() {
  clearMarks();
  const step = guide.steps[0];
  if (!step) return;
  const live = guide.live;
  const src = step.src === -1 ? work.rack : live[step.src];
  const pool = [...src];
  guide.pick = step.tiles.map((tt) => pool.splice(pool.findIndex((x) => x.t === tt), 1)[0]).filter(Boolean);
  for (const t of guide.pick) t.hl = "src";
  if (step.to_rack) $("rack").classList.add("dest");
  else if (step.dst_new != null) guide.newDest = CIRCLED[step.dst_new] || step.dst_new + 1;
  else live[step.dst_old].hlDest = true;
}

function snapshot() {
  guide.history.push(clone(work));
}

function applyFirstStep() {
  const step = guide.steps[0];
  const live = guide.live;
  const src = step.src === -1 ? work.rack : live[step.src];
  let dst;
  if (step.to_rack) dst = work.rack;
  else if (step.dst_new != null) {
    dst = [];
    work.sets.push(dst);
  } else dst = live[step.dst_old];
  for (const t of work.sets.flat().concat(work.rack)) if (t.hl === "dst") t.hl = null;
  for (const t of guide.pick) {
    src.splice(src.indexOf(t), 1);
    t.hl = "dst";
  }
  dst.push(...guide.pick);
  work.sets = work.sets.filter((x) => x.length);
  return guide.pick.length;
}

async function guideNext() {
  if (!guide || !guide.steps.length) return;
  snapshot();
  const n = applyFirstStep();
  await replan(n);
}

async function guidePrev() {
  if (!guide || !guide.history.length) return;
  work = guide.history.pop();
  guide.rem = null;
  await replan();
  guide.msg = "한 단계 되돌렸어요.";
  renderGuide();
}

async function guideAll() {
  if (!guide) return;
  while (guide && guide.steps.length) {
    snapshot();
    applyFirstStep();
    await replan();
  }
}

function exitGuide() {
  if (!guide) return;
  clearMarks();
  clearAllMarks();
  guide = null;
}

function renderGuide() {
  const box = $("guide");
  if (!guide || !myTurn()) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const left = guide.steps.length;
  const done = left === 0;
  const winText = guide.win >= 1 ? "끝내기 (승리)" : `예상 승률 ${(guide.win * 100).toFixed(1)}%`;
  $("guideTitle").textContent = `AI 추천 따라 놓기 · ${done ? "완성" : "남은 단계 " + left} · ${winText}` + (guide.msg ? " · " + guide.msg : "");
  $("guideText").textContent = done
    ? "다 놓았어요. 완료를 누르면 이 수로 둡니다."
    : guide.steps[0].text + " (직접 끌어 옮기거나 다음을 누르세요)";
  $("guidePrev").disabled = !guide.history.length;
  $("guideNext").disabled = done;
  $("guideAll").disabled = done;
}

// ---------------------------------------------------------------- modals
function closeModal() {
  $("modal").hidden = true;
}

function logLines() {
  return S.log.map((e) => {
    const who = e.who === "human" ? "나" : "AI";
    if (e.kind === "play") return `${who}: ${e.tiles.join(" ")} 냄`;
    if (e.kind === "draw") return `${who}: 한 장 먹음${e.tiles.length ? " (" + e.tiles.join(" ") + ")" : ""}`;
    return `${who}: 패스`;
  });
}

function showLog() {
  if (!S) return;
  const card = $("modalCard");
  card.innerHTML = "<h2>기록</h2><p class='muted'>최근 30수 (색: K 검정, R 빨강, B 파랑, Y 노랑, J 조커)</p>";
  const ol = document.createElement("ol");
  logLines().forEach((l) => {
    const li = document.createElement("li");
    li.textContent = l;
    ol.appendChild(li);
  });
  card.appendChild(ol);
  const close = document.createElement("button");
  close.className = "go";
  close.textContent = "닫기";
  close.onclick = closeModal;
  card.appendChild(close);
  $("modal").hidden = false;
}

function showStart() {
  const card = $("modalCard");
  card.innerHTML = `
    <h2>AI와 루미큐브 (베타)</h2>
    <p>규칙만 알고 자기대국으로 학습한 AI와 1:1로 둡니다. 106장, 조커 2장, 첫 등록 30점.</p>
    <p class="muted">타일을 <b>끌어다</b> 묶음·빈 테이블·내 패에 놓으세요. 눌러서 여러 장 고른 뒤 함께 끌거나, 옮길 곳의 <b>+</b>를 눌러도 됩니다. 테이블 묶음을 쪼개고 다시 붙이는 재배치도 됩니다.</p>
    <div><b>상대</b></div>
    <div class="row" id="optOpp">
      <button data-v="value">학습한 AI</button><button data-v="greedy">그리디 봇 (쉬움)</button>
    </div>
    <div><b>선공</b></div>
    <div class="row" id="optFirst">
      <button data-v="random">무작위</button><button data-v="human">내가 먼저</button><button data-v="ai">AI 먼저</button>
    </div>
    <button class="go" id="go" ${engineReady ? "" : "disabled"}>${engineReady ? "시작" : '<span class="spinner"></span>' + escapeHtml(loadingText)}</button>
    <p class="muted">처음 한 번은 브라우저에서 돌아가는 파이썬 엔진(약 13MB)을 내려받아요. AI는 서버 없이 이 기기에서 계산합니다.</p>`;
  const bind = (rowId, keyName) => {
    for (const b of card.querySelectorAll(`#${rowId} button`)) {
      b.classList.toggle("on", b.dataset.v === opts[keyName]);
      b.onclick = () => {
        opts[keyName] = b.dataset.v;
        showStart();
      };
    }
  };
  bind("optOpp", "opponent");
  bind("optFirst", "first");
  $("go").onclick = newGame;
  $("modal").hidden = false;
}

async function newGame() {
  closeModal();
  busy = true;
  setStatus("새 게임 준비 중…", false, true);
  const humanFirst = opts.first === "random" ? null : opts.first === "human";
  S = await call("new", { opponent: opts.opponent, seed: Math.floor(Math.random() * 2 ** 31), humanFirst });
  busy = false;
  fromState();
  setStatus(S.turn === "human" ? "내가 먼저예요. 타일을 끌어다 놓으세요." : "");
  render();
  await loop();
}

function showEnd() {
  const card = $("modalCard");
  const won = S.winners.includes("human");
  const tie = S.winners.length > 1;
  card.innerHTML = `<h2>${tie ? "무승부" : won ? "이겼어요! 🎉" : "AI가 이겼어요"}</h2>
    <p>점수: 나 ${S.scores[0]} · AI ${S.scores[1]}</p>
    <p class="muted">AI에게 남은 패 (${S.ai_rack.length}장)</p><div class="tiles" id="aiRack"></div>
    <button class="go" id="again">새 게임</button>`;
  S.ai_rack.forEach((j) => $("aiRack").appendChild(tileEl(tileObj(j, false), "hint")));
  $("again").onclick = showStart;
  $("modal").hidden = false;
}

function showFatal(text) {
  $("modalCard").innerHTML = `<h2>엔진을 불러오지 못했어요</h2><p>${escapeHtml(text)}</p><p class="muted">최신 Chrome·Safari·Samsung Internet에서 열어 주세요.</p>`;
  $("modal").hidden = false;
}

// ---------------------------------------------------------------- wiring
$("btnDone").onclick = onDone;
$("btnDraw").onclick = onDraw;
$("btnUndo").onclick = onUndo;
$("btnHint").onclick = onHint;
$("btnLog").onclick = showLog;
$("guidePrev").onclick = guidePrev;
$("guideNext").onclick = guideNext;
$("guideAll").onclick = guideAll;
$("guideExit").onclick = () => {
  exitGuide();
  render();
};
$("sortNum").onclick = () => {
  sortMode = "num";
  render();
};
$("sortColor").onclick = () => {
  sortMode = "color";
  render();
};
$("modal").addEventListener("click", (e) => {
  if (e.target === $("modal") && S && !S.done) closeModal();
});
showStart();
render();
