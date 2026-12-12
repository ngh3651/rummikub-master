// UI for the browser beta: tap tiles to select, tap a "+" slot to move them.
// All rules are checked by the Python engine in worker.js (single source of truth).

const $ = (id) => document.getElementById(id);
const COLOR_KO = ["검정", "빨강", "파랑", "노랑"];
const COLOR_EN = ["K", "R", "B", "Y"];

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
let work = null; // { sets: [[tile]], rack: [tile] } while it's my turn
let start = null; // snapshot of work at the start of my turn
let selected = new Set();
let lastCheck = null;
let busy = false;
let sortMode = "num";
let nextId = 1;
const opts = { opponent: "value", first: "random" };

function tileObj(j, fromRack) {
  return { id: nextId++, t: j.t, c: j.c, v: j.v, fromRack, rep: j.t === 52 ? j.rv && COLOR_EN[j.rc] + j.rv : null };
}

function fromState() {
  work = {
    sets: S.table.map((s) => s.map((j) => tileObj(j, false))),
    rack: S.rack.map((j) => tileObj(j, true)),
  };
  // highlight the tiles the AI just played
  const fresh = [...S.last_ai_tiles];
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
}

const clone = (w) => ({ sets: w.sets.map((s) => s.map((t) => ({ ...t }))), rack: w.rack.map((t) => ({ ...t })) });
const myTurn = () => S && !S.done && S.turn === "human" && !busy;

// ---------------------------------------------------------------- rendering
function tileEl(t, where) {
  const el = document.createElement("div");
  el.className = "tile " + (t.t === 52 ? "joker" : "c" + t.c);
  el.dataset.id = t.id;
  el.textContent = t.t === 52 ? "☺" : t.v;
  el.title = t.t === 52 ? "조커" : `${COLOR_KO[t.c]} ${t.v}`;
  if (t.t === 52 && t.rep) {
    const r = document.createElement("span");
    r.className = "rep";
    r.textContent = "=" + t.rep;
    el.appendChild(r);
  }
  if (selected.has(t.id)) el.classList.add("sel");
  if (t.fresh) el.classList.add("fresh");
  if (where === "table" && t.fromRack) el.classList.add("mine");
  if (where === "table" && S && !S.melded[0] && !t.fromRack) el.classList.add("locked");
  el.addEventListener("click", (e) => {
    e.stopPropagation();
    onTile(t, where);
  });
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
    const d = document.createElement("div");
    d.className = "set";
    if (lastCheck && lastCheck.sets[i] === null) d.classList.add("bad");
    s.forEach((t) => d.appendChild(tileEl(t, "table")));
    if (picking && canTouchSet(i)) d.appendChild(slotEl("+", "", () => moveSelected(i)));
    table.appendChild(d);
  });
  if (picking) {
    const d = document.createElement("div");
    d.className = "set";
    d.appendChild(slotEl("+ 새 묶음", "newset", () => moveSelected("new")));
    table.appendChild(d);
  }
  if (!sets.length && !picking) {
    const p = document.createElement("p");
    p.style.opacity = ".7";
    p.textContent = "테이블이 비어 있어요. 첫 등록은 내 타일로만 30점 이상.";
    table.appendChild(p);
  }

  const rack = $("rack");
  rack.innerHTML = "";
  rack.classList.toggle("picking", picking);
  const tiles = work ? [...work.rack] : [];
  tiles.sort((a, b) => sortKey(a) - sortKey(b));
  tiles.forEach((t) => rack.appendChild(tileEl(t, "rack")));
  if (picking && [...selected].every((id) => findTile(id).tile.fromRack) && [...selected].some((id) => findTile(id).where !== "rack"))
    rack.appendChild(slotEl("↩", "", () => moveSelected("rack")));
  $("rackCount").textContent = tiles.length;

  if (S) {
    $("oppName").textContent = S.opponent === "value" ? "학습한 AI" : "그리디 봇";
    $("oppName").className = "chip" + (S.turn === "ai" && !S.done ? " turn" : "");
    $("oppCount").textContent = `패 ${S.ai_count}장`;
    $("poolCount").textContent = `더미 ${S.pool}장`;
    const est = $("aiEst");
    est.hidden = S.ai_estimate == null;
    if (S.ai_estimate != null) est.textContent = `AI가 보는 AI 승률 ${(S.ai_estimate * 100).toFixed(0)}%`;
    $("meldInfo").textContent = S.melded[0] ? "" : `등록 전 · ${lastCheck ? lastCheck.meld_points : 0}/${S.initial_meld}점`;
  }
  const changed = work && JSON.stringify(sig(work)) !== JSON.stringify(sig(start));
  $("btnDone").disabled = !(myTurn() && lastCheck && lastCheck.ok && changed);
  $("btnDraw").disabled = !myTurn() || changed;
  $("btnDraw").textContent = S && S.pool === 0 ? "패스" : "먹기";
  $("btnUndo").disabled = !myTurn() || (!changed && selected.size === 0);
  $("btnHint").disabled = !myTurn();
}

const sortKey = (t) => (t.t === 52 ? 1e6 + t.id : sortMode === "num" ? t.v * 10 + t.c : t.c * 100 + t.v);
const sig = (w) => ({ s: w.sets.map((s) => s.map((t) => t.id)), r: w.rack.map((t) => t.id).sort() });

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

function setStatus(text, err = false, spin = false) {
  const st = $("status");
  st.className = "status" + (err ? " err" : "");
  st.innerHTML = (spin ? '<span class="spinner"></span>' : "") + escapeHtml(text || "");
}
const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// ---------------------------------------------------------------- interaction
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

function onTile(t, where) {
  if (!myTurn()) return;
  if (where === "table" && !S.melded[0] && !t.fromRack) {
    setStatus("등록 전에는 테이블에 있던 타일을 옮길 수 없어요.", true);
    return;
  }
  if (selected.has(t.id)) selected.delete(t.id);
  else selected.add(t.id);
  if (selected.size) setStatus("옮길 곳의 + 를 누르세요. (여러 장을 골라 한 번에 옮길 수 있어요)");
  render();
}

function moveSelected(dest) {
  const moving = [...selected].map((id) => findTile(id));
  if (dest === "rack" && moving.some((m) => !m.tile.fromRack)) return;
  let target;
  if (dest === "new") {
    target = [];
    work.sets.push(target);
  } else if (dest === "rack") target = work.rack;
  else target = work.sets[dest];
  for (const m of moving) {
    const src = m.where === "rack" ? work.rack : work.sets[m.where];
    src.splice(src.indexOf(m.tile), 1);
  }
  for (const m of moving) target.push(m.tile);
  work.sets = work.sets.filter((s) => s.length);
  selected.clear();
  check();
}

async function check() {
  render();
  const sets = work.sets.map((s) => s.map((t) => t.t));
  const res = await call("check", { sets });
  lastCheck = res;
  // show each valid set in its natural order, with what the jokers stand for
  res.sets.forEach((placed, i) => {
    if (!placed) return;
    const pool = [...work.sets[i]];
    work.sets[i] = placed.map((p) => {
      const k = pool.findIndex((t) => t.t === p.t);
      const t = pool.splice(k, 1)[0];
      if (t.t === 52) t.rep = COLOR_EN[p.rc] + p.rv;
      return t;
    });
  });
  const changed = JSON.stringify(sig(work)) !== JSON.stringify(sig(start));
  if (!changed) setStatus("내 차례예요. 타일을 눌러 고르세요.");
  else if (res.ok) setStatus(`${res.played}장을 낼 수 있어요. 완료를 누르세요.`);
  else setStatus(res.message, res.played > 0);
  render();
}

async function onDone() {
  if (!myTurn()) return;
  busy = true;
  render();
  const res = await call("play", { sets: work.sets.map((s) => s.map((t) => t.t)) });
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
    const t = S.rack.find((j) => j.t === drawn);
    if (t) setStatus(`${t.t === 52 ? "조커" : COLOR_KO[t.c] + " " + t.v}을(를) 먹었어요.`);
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
  else if (S && S.turn === "human" && S.log.length === 0) setStatus("내가 먼저예요. 타일을 눌러 고르세요.");
}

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
  card.innerHTML = "<h2>AI 추천</h2><p class='muted'>학습한 AI가 내 자리라면 어떻게 할지와, AI가 보는 내 예상 승률이에요 (탐색 없이 한 수만 본 값이라 대략적이에요).</p>";
  res.options.forEach((o, i) => {
    const d = document.createElement("div");
    d.className = "opt";
    d.innerHTML = `<div><span class="win">${(o.win * 100).toFixed(1)}%</span> · ${i === 0 ? "최선 · " : ""}${o.draw ? (S.pool ? "한 장 먹기" : "패스") : o.tiles.length + "장 내기"}</div>`;
    if (!o.draw) {
      const ts = document.createElement("div");
      ts.className = "tiles";
      o.tiles.forEach((j) => ts.appendChild(tileEl(tileObj(j, true), "hint")));
      d.appendChild(ts);
      const b = document.createElement("button");
      b.textContent = "이대로 놓아 보기";
      b.onclick = () => {
        closeModal();
        applyArrangement(o.table);
      };
      d.appendChild(b);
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

function applyArrangement(table) {
  const fromTable = start.sets.flat().map((t) => ({ ...t }));
  const fromRack = start.rack.map((t) => ({ ...t }));
  const take = (tt) => {
    let k = fromTable.findIndex((t) => t.t === tt);
    if (k >= 0) return fromTable.splice(k, 1)[0];
    k = fromRack.findIndex((t) => t.t === tt);
    return fromRack.splice(k, 1)[0];
  };
  work = { sets: table.map((s) => s.map((j) => take(j.t))), rack: fromRack };
  selected.clear();
  check();
}

function onUndo() {
  if (!myTurn()) return;
  work = clone(start);
  selected.clear();
  check();
}

// ---------------------------------------------------------------- modals
function closeModal() {
  $("modal").hidden = true;
}

function showStart() {
  const card = $("modalCard");
  card.innerHTML = `
    <h2>AI와 루미큐브 (베타)</h2>
    <p>규칙만 알고 자기대국으로 학습한 AI와 1:1로 둡니다. 106장, 조커 2장, 첫 등록 30점.</p>
    <p class="muted">타일을 눌러 고르고(여러 장 가능), 옮길 곳의 <b>+</b>를 누르세요. 테이블 묶음을 쪼개고 다시 붙이는 재배치도 됩니다.</p>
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
  setStatus(S.turn === "human" ? "내가 먼저예요. 타일을 눌러 고르세요." : "");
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
