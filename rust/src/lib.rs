//! Fast exact Rummikub arrangement solver.
//!
//! This is a line-by-line port of the dynamic programme in `rummikub/solver.py`
//! (van Rijn, Takes & Vis 2015, extended with jokers, the table constraint, a
//! minimum-points constraint and arbitrary per-copy weights). The Python module
//! stays the reference: the test-suite checks that both give identical answers.
//!
//! The DP visits values 1..=13; for each value it handles the four colours one
//! layer at a time and then a "group stage". Per colour the state counts open runs
//! of length 1, 2 and >= 3. The memo key is packed into a u64.

#[cfg(feature = "python")]
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

const NUM_COLORS: usize = 4;
const MAX_VALUE: usize = 13;
const JOKER: usize = 52;
const NUM_TYPES: usize = 53;
const NEG: f64 = f64::NEG_INFINITY;

#[derive(Clone, Copy)]
enum Choice {
    None,
    Color { u: u8, e3: u8, s: u8, r: u8, j: u8, g: u8, next: u64 },
    Group { jg: u8, k: u8, next: u64 },
}

/// Fields of the memo key. `state` holds 4 colours x (n1, n2, n3), 3 bits each.
#[derive(Clone, Copy)]
struct Key {
    v: u32,
    c: u32,
    state: u64,
    jused: u32,
    pts: u32,
    r_tot: u32,
    maxg: u32,
}

impl Key {
    #[inline]
    fn pack(&self) -> u64 {
        (self.v as u64)
            | ((self.c as u64) << 4)
            | (self.state << 7)
            | ((self.jused as u64) << 43)
            | ((self.pts as u64) << 46)
            | ((self.r_tot as u64) << 53)
            | ((self.maxg as u64) << 58)
    }
    #[inline]
    fn unpack(x: u64) -> Key {
        Key {
            v: (x & 0xF) as u32,
            c: ((x >> 4) & 0x7) as u32,
            state: (x >> 7) & ((1u64 << 36) - 1),
            jused: ((x >> 43) & 0x7) as u32,
            pts: ((x >> 46) & 0x7F) as u32,
            r_tot: ((x >> 53) & 0x1F) as u32,
            maxg: ((x >> 58) & 0x3) as u32,
        }
    }
}

#[inline]
fn get_n(state: u64, c: usize, which: usize) -> u32 {
    ((state >> (9 * c + 3 * which)) & 0x7) as u32
}

#[inline]
fn set_color(state: u64, c: usize, n1: u32, n2: u32, n3: u32) -> u64 {
    let mask = 0x1FFu64 << (9 * c);
    let val = (n1 as u64) | ((n2 as u64) << 3) | ((n3 as u64) << 6);
    (state & !mask) | (val << (9 * c))
}

/// Number of groups k for R real tiles (max `maxg` of one colour) plus `jg` jokers, or -1.
#[inline]
fn groups_feasible(r: u32, maxg: u32, jg: u32) -> i32 {
    if r == 0 {
        return if jg == 0 { 0 } else { -1 };
    }
    let g = r + jg;
    let mut k = maxg.max(1);
    while k <= r {
        if 3 * k <= g && g <= 4 * k {
            return k as i32;
        }
        if 3 * k > g {
            break;
        }
        k += 1;
    }
    -1
}

/// ub[v][c]: max weight still obtainable from layer (v, c) (c = 4: group stage).
/// Same float operations, in the same order, as `_upper_bounds` in solver.py.
fn upper_bounds(wpre: &[Vec<f64>]) -> Vec<[f64; NUM_COLORS + 1]> {
    let mut pos = [0.0f64; NUM_TYPES];
    for t in 0..NUM_TYPES {
        let pre = &wpre[t];
        let mut acc = 0.0f64;
        for k in 0..pre.len().saturating_sub(1) {
            let d = pre[k + 1] - pre[k];
            if d > 0.0 {
                acc += d;
            }
        }
        pos[t] = acc;
    }
    let mut joker_ub = f64::NEG_INFINITY;
    for &x in &wpre[JOKER] {
        if x > joker_ub {
            joker_ub = x;
        }
    }
    let mut ub = vec![[0.0f64; NUM_COLORS + 1]; MAX_VALUE + 2];
    let mut nxt = joker_ub;
    for v in (1..=MAX_VALUE).rev() {
        ub[v][NUM_COLORS] = nxt;
        for c in (0..NUM_COLORS).rev() {
            nxt += pos[c * MAX_VALUE + v - 1];
            ub[v][c] = nxt;
        }
    }
    ub
}

/// A memo entry: the value of a key, and for a solve also the choice that reaches it.
trait Entry: Copy {
    fn make(val: f64, choice: Choice) -> Self;
    fn val(&self) -> f64;
}

impl Entry for (f64, Choice) {
    #[inline]
    fn make(val: f64, choice: Choice) -> Self {
        (val, choice)
    }
    #[inline]
    fn val(&self) -> f64 {
        self.0
    }
}

/// Values only, where no path is recovered (the draws): half the memory per key.
impl Entry for f64 {
    #[inline]
    fn make(val: f64, _choice: Choice) -> Self {
        val
    }
    #[inline]
    fn val(&self) -> f64 {
        *self
    }
}

struct Solver<E: Entry> {
    mand: [u32; NUM_TYPES],
    opt: [u32; NUM_TYPES],
    wpre: Vec<Vec<f64>>,
    min_points: u32,
    use_pts: bool,
    ub: Vec<[f64; NUM_COLORS + 1]>,
    jm: u32,
    jt: u32,
    cap: [[u32; MAX_VALUE + 3]; NUM_COLORS],
    memo: FxHashMap<u64, E>,
}

impl<E: Entry> Solver<E> {
    fn f(&mut self, key: Key) -> f64 {
        if key.v as usize > MAX_VALUE {
            for cc in 0..NUM_COLORS {
                if get_n(key.state, cc, 0) != 0 || get_n(key.state, cc, 1) != 0 {
                    return NEG;
                }
            }
            if key.pts < self.min_points || key.jused < self.jm {
                return NEG;
            }
            return self.wpre[JOKER][(key.jused - self.jm) as usize];
        }
        let packed = key.pack();
        if let Some(e) = self.memo.get(&packed) {
            return e.val();
        }
        let mut best = NEG;
        let mut best_choice = Choice::None;
        let jrem = self.jt - key.jused;
        let v = key.v;
        let ubv = self.ub[v as usize][key.c as usize];
        if key.c as usize == NUM_COLORS {
            for jg in 0..=jrem {
                let k = groups_feasible(key.r_tot, key.maxg, jg);
                if k < 0 {
                    continue;
                }
                let npts = if self.use_pts { self.min_points.min(key.pts + v * jg) } else { 0 };
                let nkey = Key { v: v + 1, c: 0, state: key.state, jused: key.jused + jg, pts: npts, r_tot: 0, maxg: 0 };
                let val = self.f(nkey);
                if val > best {
                    best = val;
                    best_choice = Choice::Group { jg: jg as u8, k: k as u8, next: nkey.pack() };
                    if best >= ubv {
                        break;
                    }
                }
            }
        } else {
            let c = key.c as usize;
            let t = c * MAX_VALUE + (v as usize - 1);
            let m = self.mand[t];
            let o = self.opt[t];
            let n1 = get_n(key.state, c, 0) as i32;
            let n2 = get_n(key.state, c, 1) as i32;
            let n3 = get_n(key.state, c, 2) as i32;
            let forced = n1 + n2;
            let cap1 = self.cap[c][v as usize + 1] as i32;
            let cap2 = self.cap[c][v as usize + 2] as i32;
            let jrem_i = jrem as i32;
            'u_loop: for u in m..=m + o {
                let u_i = u as i32;
                if forced > u_i + jrem_i {
                    continue;
                }
                let wgain = self.wpre[t][(u - m) as usize];
                for e3 in 0..=n3 {
                    let base = forced + e3;
                    let smax = if v as usize >= MAX_VALUE - 1 { 0 } else { u_i + jrem_i - base };
                    let mut s = 0;
                    while s <= smax {
                        let cons = base + s;
                        let nstate = set_color(key.state, c, s as u32, n1 as u32, (n2 + e3) as u32);
                        let r_lo = 0.max(cons - jrem_i);
                        let r_hi = u_i.min(cons);
                        let mut r = r_lo;
                        while r <= r_hi {
                            let j = cons - r;
                            let jleft = jrem_i - j;
                            if s + n1 > cap1 + jleft || s > cap2 + jleft {
                                r += 1;
                                continue;
                            }
                            let g = u_i - r;
                            let npts = if self.use_pts {
                                self.min_points.min(key.pts + v * (u + j as u32))
                            } else {
                                0
                            };
                            let nkey = Key {
                                v,
                                c: key.c + 1,
                                state: nstate,
                                jused: key.jused + j as u32,
                                pts: npts,
                                r_tot: key.r_tot + g as u32,
                                maxg: key.maxg.max(g as u32),
                            };
                            let val = wgain + self.f(nkey);
                            if val > best {
                                best = val;
                                best_choice = Choice::Color {
                                    u: u as u8,
                                    e3: e3 as u8,
                                    s: s as u8,
                                    r: r as u8,
                                    j: j as u8,
                                    g: g as u8,
                                    next: nkey.pack(),
                                };
                                if best >= ubv {
                                    break;
                                }
                            }
                            r += 1;
                        }
                        if best >= ubv {
                            break 'u_loop;
                        }
                        s += 1;
                    }
                }
            }
        }
        self.memo.insert(packed, E::make(best, best_choice));
        best
    }
}

/// One DP step for Python: (v, c, kind, a, b, c2, d, e, f)
/// kind 0 = colour layer (u, e3, s, r, j, g); kind 1 = group stage (jg, k, 0, 0, 0, 0).
pub type Step = (u8, u8, u8, u8, u8, u8, u8, u8, u8);

/// Solve the max-weight play. `wpre[t]` are prefix sums of per-copy weights of the
/// optional tiles of type t (length optional[t] + 1). Returns None if infeasible,
/// else (best weight, jokers used, steps of the optimal path).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (mandatory, optional, wpre, min_points=0))]
fn solve_steps(
    mandatory: Vec<u32>,
    optional: Vec<u32>,
    wpre: Vec<Vec<f64>>,
    min_points: u32,
) -> PyResult<Option<(f64, u32, Vec<Step>)>> {
    if mandatory.len() != NUM_TYPES || optional.len() != NUM_TYPES || wpre.len() != NUM_TYPES {
        return Err(pyo3::exceptions::PyValueError::new_err("vectors must have length 53"));
    }
    if min_points > 127 {
        return Err(pyo3::exceptions::PyValueError::new_err("min_points must be <= 127"));
    }
    Ok(solve_core(&mandatory, &optional, wpre, min_points))
}

pub fn solve_core(
    mandatory: &[u32],
    optional: &[u32],
    wpre: Vec<Vec<f64>>,
    min_points: u32,
) -> Option<(f64, u32, Vec<Step>)> {
    let mut solver = Solver::<(f64, Choice)>::new(mandatory, optional, wpre, min_points, 0);
    let start = Key { v: 1, c: 0, state: 0, jused: 0, pts: 0, r_tot: 0, maxg: 0 };
    let best = solver.f(start);
    if best == NEG {
        return None;
    }
    let mut steps: Vec<Step> = Vec::with_capacity(13 * 5);
    let mut key = start;
    while key.v as usize <= MAX_VALUE {
        let (_, ch) = solver.memo[&key.pack()];
        match ch {
            Choice::Color { u, e3, s, r, j, g, next } => {
                steps.push((key.v as u8, key.c as u8, 0, u, e3, s, r, j, g));
                key = Key::unpack(next);
            }
            Choice::Group { jg, k, next } => {
                steps.push((key.v as u8, key.c as u8, 1, jg, k, 0, 0, 0, 0));
                key = Key::unpack(next);
            }
            Choice::None => unreachable!("feasible state without a choice"),
        }
    }
    Some((best, key.jused, steps))
}

// ---------------------------------------------------------------------------
// Every draw at once: the exact mobility of hand + one tile, for many tile types
// ---------------------------------------------------------------------------
//
// The value agent's draw expectation needs, for every tile type t that could be drawn,
// the largest number of rack tiles that could then be placed. Solving each of those ~50
// problems from scratch was ~70% of a decision. They differ from the base problem
// (the rack as it is) in one optional copy only, which the DP meets at one layer (v*, c*).
// The run look-ahead caps also read that count, but the caps only prune states that can
// never be completed, so relaxing every cap by one tile changes no value. With relaxed
// caps everything before (v*, c*) is shared by all problems and everything after it is
// the base problem's own memo, so
//     best(t) = max over keys K entering (v*, c*) of  G(K) + f_t(K),
// where G is the best prefix weight (one forward pass over all reachable keys) and f_t
// evaluates layer (v*, c*) with the extra copy, then continues in the shared memo.
// A drawn joker changes every layer (jokers left), so it gets a solve of its own.

fn layer_index(v: u32, c: u32) -> usize {
    (v as usize - 1) * (NUM_COLORS + 1) + c as usize
}

fn unit_prefix(optional: &[u32]) -> Vec<Vec<f64>> {
    optional.iter().map(|&n| (0..=n).map(|k| k as f64).collect()).collect()
}

impl<E: Entry> Solver<E> {
    fn new(mandatory: &[u32], optional: &[u32], wpre: Vec<Vec<f64>>, min_points: u32, cap_extra: u32) -> Self {
        let mut mand = [0u32; NUM_TYPES];
        let mut opt = [0u32; NUM_TYPES];
        mand.copy_from_slice(mandatory);
        opt.copy_from_slice(optional);
        let mut cap = [[0u32; MAX_VALUE + 3]; NUM_COLORS];
        for c in 0..NUM_COLORS {
            for v in 1..=MAX_VALUE {
                let t = c * MAX_VALUE + v - 1;
                cap[c][v] = mand[t] + opt[t] + cap_extra;
            }
        }
        let ub = upper_bounds(&wpre);
        Solver {
            jm: mand[JOKER],
            jt: mand[JOKER] + opt[JOKER],
            mand,
            opt,
            wpre,
            min_points,
            use_pts: min_points > 0,
            ub,
            cap,
            memo: FxHashMap::default(),
        }
    }

    /// All transitions leaving `key` (no bound pruning), in the order `f` tries them, as
    /// (weight gained, optional copies placed, next key). With `extra = Some((t, w))`
    /// the layer of type t has one more optional copy, with prefix weights `w`, and only the
    /// transitions that place that extra copy are listed: every other one is a move of the
    /// base problem, which cannot beat the base optimum.
    fn transitions(&self, key: Key, extra: Option<(usize, &[f64])>, out: &mut Vec<(f64, u32, Key)>) {
        out.clear();
        let jrem = self.jt - key.jused;
        let v = key.v;
        if key.c as usize == NUM_COLORS {
            for jg in 0..=jrem {
                if groups_feasible(key.r_tot, key.maxg, jg) < 0 {
                    continue;
                }
                let npts = if self.use_pts { self.min_points.min(key.pts + v * jg) } else { 0 };
                out.push((0.0, 0, Key { v: v + 1, c: 0, state: key.state, jused: key.jused + jg, pts: npts, r_tot: 0, maxg: 0 }));
            }
            return;
        }
        let c = key.c as usize;
        let t = c * MAX_VALUE + (v as usize - 1);
        let m = self.mand[t];
        let (o, wt, u_min): (u32, &[f64], u32) = match extra {
            Some((tx, w)) if tx == t => (self.opt[t] + 1, w, m + self.opt[t] + 1),
            _ => (self.opt[t], &self.wpre[t][..], m),
        };
        let n1 = get_n(key.state, c, 0) as i32;
        let n2 = get_n(key.state, c, 1) as i32;
        let n3 = get_n(key.state, c, 2) as i32;
        let forced = n1 + n2;
        let cap1 = self.cap[c][v as usize + 1] as i32;
        let cap2 = self.cap[c][v as usize + 2] as i32;
        let jrem_i = jrem as i32;
        for u in u_min..=m + o {
            let u_i = u as i32;
            if forced > u_i + jrem_i {
                continue;
            }
            let wgain = wt[(u - m) as usize];
            for e3 in 0..=n3 {
                let base = forced + e3;
                let smax = if v as usize >= MAX_VALUE - 1 { 0 } else { u_i + jrem_i - base };
                let mut s = 0;
                while s <= smax {
                    let cons = base + s;
                    let nstate = set_color(key.state, c, s as u32, n1 as u32, (n2 + e3) as u32);
                    let mut r = 0.max(cons - jrem_i);
                    while r <= u_i.min(cons) {
                        let j = cons - r;
                        let jleft = jrem_i - j;
                        if !(s + n1 > cap1 + jleft || s > cap2 + jleft) {
                            let g = u_i - r;
                            let npts = if self.use_pts { self.min_points.min(key.pts + v * (u + j as u32)) } else { 0 };
                            out.push((wgain, u - m, Key {
                                v,
                                c: key.c + 1,
                                state: nstate,
                                jused: key.jused + j as u32,
                                pts: npts,
                                r_tot: key.r_tot + g as u32,
                                maxg: key.maxg.max(g as u32),
                            }));
                        }
                        r += 1;
                    }
                    s += 1;
                }
            }
        }
    }
}

/// For each type in `types`: the best weight with one more optional copy of it, all
/// weights 1 (= the number of optional tiles placed), or None if nothing is feasible.
pub fn mobility_draws_core(mandatory: &[u32], optional: &[u32], types: &[usize], min_points: u32,
                           known_base: Option<f64>) -> Vec<Option<f64>> {
    let mut solver = Solver::<f64>::new(mandatory, optional, unit_prefix(optional), min_points, 1);
    // The memo here grows to some 10^4 to 10^5 keys, and growing a table through every size
    // on the way cost ~12% of the call: start from the last call's table (emptied), at least
    // DRAW_MEMO keys large. A much bigger one is not kept, as it would spread small problems
    // over too much memory.
    solver.memo = DRAW_MEMO_TABLE.with(|m| std::mem::take(&mut *m.borrow_mut()));
    solver.memo.clear();
    solver.memo.reserve(DRAW_MEMO);
    let out = draws_with(&mut solver, mandatory, optional, types, known_base);
    if solver.memo.capacity() <= 2 * DRAW_MEMO {
        DRAW_MEMO_TABLE.with(|m| *m.borrow_mut() = std::mem::take(&mut solver.memo));
    }
    out
}

const DRAW_MEMO: usize = 1 << 16;

thread_local! {
    static DRAW_MEMO_TABLE: std::cell::RefCell<FxHashMap<u64, f64>> =
        std::cell::RefCell::new(FxHashMap::default());
}

fn draws_with(solver: &mut Solver<f64>, mandatory: &[u32], optional: &[u32], types: &[usize],
              known_base: Option<f64>) -> Vec<Option<f64>> {
    let min_points = solver.min_points;
    let start = Key { v: 1, c: 0, state: 0, jused: 0, pts: 0, r_tot: 0, maxg: 0 };
    // forward pass: best prefix weight of every reachable key, layer by layer
    let n_layers = MAX_VALUE * (NUM_COLORS + 1);
    let mut g: Vec<FxHashMap<u64, f64>> = (0..n_layers).map(|_| FxHashMap::default()).collect();
    let mut wanted = [false; MAX_VALUE * (NUM_COLORS + 1)];
    for &t in types {
        if t != JOKER {
            wanted[layer_index((t % MAX_VALUE + 1) as u32, (t / MAX_VALUE) as u32)] = true;
        }
    }
    let last = (0..n_layers).filter(|&li| wanted[li]).max();
    // An extra optional tile never lowers the optimum, so the base optimum is a lower bound
    // for every draw. A key whose prefix plus the bound of what is still obtainable (one
    // more for the extra copy) cannot beat it is not expanded, nor used below.
    // (`known_base`: the same optimum from an earlier call, e.g. `best_plays` with all weights 1)
    let base = known_base.unwrap_or_else(|| solver.f(start));
    g[0].insert(start.pack(), 0.0);
    let mut buf: Vec<(f64, u32, Key)> = Vec::new();
    if let Some(last) = last {
        for li in 0..last {
            let cur: Vec<(u64, f64)> = g[li].iter().map(|(&k, &x)| (k, x)).collect();
            for (pk, gv) in cur {
                let key = Key::unpack(pk);
                if gv + solver.ub[key.v as usize][key.c as usize] + 1.0 <= base {
                    continue;
                }
                solver.transitions(key, None, &mut buf);
                for &(gain, _, nk) in &buf {
                    let e = g[layer_index(nk.v, nk.c)].entry(nk.pack()).or_insert(NEG);
                    if gv + gain > *e {
                        *e = gv + gain;
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(types.len());
    for &t in types {
        if t == JOKER {
            let mut opt2 = [0u32; NUM_TYPES];
            opt2.copy_from_slice(optional);
            opt2[JOKER] += 1;
            out.push(solve_core(mandatory, &opt2, unit_prefix(&opt2), min_points).map(|r| r.0));
            continue;
        }
        let c = t / MAX_VALUE;
        let v = t % MAX_VALUE + 1;
        let li = layer_index(v as u32, c as u32);
        let mut keys: Vec<(u64, f64)> = g[li].iter().map(|(&k, &x)| (k, x)).collect();
        // best prefix first, so the bound below stops early; ties in a fixed order
        keys.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        let mut wt = solver.wpre[t].clone();
        wt.push(wt[wt.len() - 1] + 1.0);
        let ub_t = solver.ub[v][c] + 1.0;
        let mut best = base;
        for (pk, gv) in keys {
            if gv + ub_t <= best {
                break;
            }
            solver.transitions(Key::unpack(pk), Some((t, &wt)), &mut buf);
            let mut loc = NEG;
            for &(gain, _, nk) in &buf {
                let val = gain + solver.f(nk);
                if val > loc {
                    loc = val;
                    if loc >= ub_t {
                        break;
                    }
                }
            }
            if loc > NEG && gv + loc > best {
                best = gv + loc;
            }
        }
        out.push(if best == NEG { None } else { Some(best) });
    }
    out
}

/// Python: [best weight or None] for each type in `types` (see `mobility_draws_core`).
/// `base`: the optimum without a draw if already known (-inf if infeasible).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (mandatory, optional, types, min_points=0, base=None))]
fn mobility_draws(mandatory: Vec<u32>, optional: Vec<u32>, types: Vec<usize>, min_points: u32,
                  base: Option<f64>) -> PyResult<Vec<Option<f64>>> {
    if mandatory.len() != NUM_TYPES || optional.len() != NUM_TYPES {
        return Err(pyo3::exceptions::PyValueError::new_err("vectors must have length 53"));
    }
    if min_points > 127 {
        return Err(pyo3::exceptions::PyValueError::new_err("min_points must be <= 127"));
    }
    if types.iter().any(|&t| t >= NUM_TYPES || mandatory[t] + optional[t] >= 7) {
        return Err(pyo3::exceptions::PyValueError::new_err("bad tile type or too many copies"));
    }
    Ok(mobility_draws_core(&mandatory, &optional, &types, min_points, base))
}

// ---------------------------------------------------------------------------
// One problem, many weight vectors: the graph of reachable keys
// ---------------------------------------------------------------------------
//
// A value agent asks one (mandatory, optional) problem under many weight vectors: about
// a dozen candidate plays from random weights, then the next-turn mobility after each
// candidate S, which is the most tiles placeable with S forced (weight k for k >= S[t]
// copies of type t, -inf below). Keys and transitions do not depend on the weights, so
// the keys reachable from the start are listed once, layer by layer, and one backward
// pass over arrays answers all the weight vectors (each node's transitions read once for
// all of them). Transitions keep `f`'s order and the pass keeps the first strictly better
// one, as `f` does, so every answer equals `solve_core`'s.
// The graph lacks `f`'s bound pruning; when it outgrows `max_nodes` the queries fall back
// to one `solve_core` each.

const DEAD_END: i8 = -1;

struct Graph {
    /// first node of each layer (v, c) in order, then of the complete arrangements, then
    /// the node count; a layer's nodes all decide the same tile type (or the groups of v)
    layer_start: Vec<u32>,
    edge_start: Vec<u32>,
    /// next node << 3 | optional copies placed (at most 6)
    edges: Vec<u32>,
    /// for the complete arrangements (from layer_start[N_LAYERS] on): DEAD_END, or the rack
    /// jokers they place
    term: Vec<i8>,
}

const N_LAYERS: usize = MAX_VALUE * (NUM_COLORS + 1);

impl Graph {
    fn build(mandatory: &[u32], optional: &[u32], min_points: u32, max_nodes: usize) -> Option<Graph> {
        let solver = Solver::<f64>::new(mandatory, optional, unit_prefix(optional), min_points, 0);
        let start = Key { v: 1, c: 0, state: 0, jused: 0, pts: 0, r_tot: 0, maxg: 0 };
        // Every transition goes to the next layer, so discovery order is layer order, and
        // only the layer being discovered needs a lookup table (small, so it stays in cache).
        let mut keys: Vec<u64> = vec![start.pack()];
        let mut index: FxHashMap<u64, u32> = FxHashMap::default();
        let mut layer_start: Vec<u32> = vec![0];
        let mut edge_start: Vec<u32> = Vec::new();
        let mut edges: Vec<u32> = Vec::new();
        let mut term: Vec<i8> = Vec::new();
        let mut buf: Vec<(f64, u32, Key)> = Vec::new();
        let mut i = 0;
        while i < keys.len() {
            let key = Key::unpack(keys[i]);
            let li = if key.v as usize > MAX_VALUE { N_LAYERS } else { layer_index(key.v, key.c) };
            while layer_start.len() <= li {
                // the first node of a new layer: earlier layers' lookups are no longer needed
                layer_start.push(i as u32);
                index.clear();
            }
            edge_start.push(edges.len() as u32);
            if li == N_LAYERS {
                term.push(solver.complete(key));
            } else {
                solver.transitions(key, None, &mut buf);
                for &(_, du, nk) in &buf {
                    let p = nk.pack();
                    let next = match index.get(&p) {
                        Some(&id) => id,
                        None => {
                            let id = keys.len() as u32;
                            keys.push(p);
                            index.insert(p, id);
                            id
                        }
                    };
                    edges.push(next << 3 | du);
                }
                if keys.len() > max_nodes {
                    return None;
                }
            }
            i += 1;
        }
        while layer_start.len() <= N_LAYERS + 1 {
            layer_start.push(keys.len() as u32);
        }
        edge_start.push(edges.len() as u32);
        Some(Graph { layer_start, edge_start, edges, term })
    }

    /// Best weight from every node and the transition that gets it, for several weight
    /// vectors at once: `val[i * k + j]` and `arg[i * k + j]` are node i's for `wpres[j]`
    /// (k = wpres.len()). Each node's transitions are read once for all k. Per vector this
    /// is `f`'s computation: the same sums, and the first strictly better transition kept.
    fn pass_many(&self, wpres: &[&[Vec<f64>]], val: &mut Vec<f64>, arg: &mut Vec<u32>) {
        let k = wpres.len();
        let n = self.edge_start.len() - 1;
        val.clear();
        val.resize(n * k, NEG);
        arg.clear();
        arg.resize(n * k, u32::MAX);
        let first_term = self.layer_start[N_LAYERS] as usize;
        for (x, &tj) in self.term.iter().enumerate() {
            if tj != DEAD_END {
                for j in 0..k {
                    val[(first_term + x) * k + j] = wpres[j][JOKER][tj as usize];
                }
            }
        }
        // w[du * k + j]: weight of placing du copies of the layer's type under wpres[j]
        let mut w = vec![0.0f64; 8 * k];
        let mut best = vec![NEG; k];
        let mut a = vec![u32::MAX; k];
        for li in (0..N_LAYERS).rev() {
            let c = li % (NUM_COLORS + 1);
            if c == NUM_COLORS {
                w.fill(0.0);  // the groups of a value place no tile of their own
            } else {
                let t = c * MAX_VALUE + li / (NUM_COLORS + 1);
                for j in 0..k {
                    for (du, &x) in wpres[j][t].iter().enumerate() {
                        w[du * k + j] = x;
                    }
                }
            }
            for i in (self.layer_start[li] as usize..self.layer_start[li + 1] as usize).rev() {
                best.fill(NEG);
                a.fill(u32::MAX);
                for e in self.edge_start[i]..self.edge_start[i + 1] {
                    let x = self.edges[e as usize];
                    let du = (x & 7) as usize;
                    let nx = (x >> 3) as usize;
                    let vn = &val[nx * k..nx * k + k];
                    let wd = &w[du * k..du * k + k];
                    for j in 0..k {
                        let y = wd[j] + vn[j];
                        if y > best[j] {
                            best[j] = y;
                            a[j] = e;
                        }
                    }
                }
                val[i * k..i * k + k].copy_from_slice(&best);
                arg[i * k..i * k + k].copy_from_slice(&a);
            }
        }
    }

    /// How many weight vectors one `pass_many` takes on this graph: all of them, unless
    /// that would need more than some 2^22 values (~50 MB with the choices).
    fn batch(&self, k: usize) -> usize {
        let n = self.edge_start.len().max(1);
        k.min((1usize << 22) / n).max(1)
    }

    /// For each play s: the most optional tiles placeable with all of s among them, minus
    /// |s| (None if s cannot be placed), from weight j for j >= s[t] copies of type t and
    /// -inf below.
    fn forced_many(&self, optional: &[u32], plays: &[&[u32]], val: &mut Vec<f64>, arg: &mut Vec<u32>) -> Vec<Option<u32>> {
        let ws: Vec<Vec<Vec<f64>>> = plays
            .iter()
            .map(|s| {
                (0..NUM_TYPES)
                    .map(|t| (0..=optional[t]).map(|j| if j >= s[t] { j as f64 } else { NEG }).collect())
                    .collect()
            })
            .collect();
        let mut out = Vec::with_capacity(plays.len());
        for (chunk, ps) in ws.chunks(self.batch(ws.len())).zip(plays.chunks(self.batch(ws.len()))) {
            let refs: Vec<&[Vec<f64>]> = chunk.iter().map(|w| &w[..]).collect();
            self.pass_many(&refs, val, arg);
            for (j, s) in ps.iter().enumerate() {
                out.push(if val[j] == NEG { None } else { Some(val[j] as u32 - s.iter().sum::<u32>()) });
            }
        }
        out
    }

    /// Optional copies of each type on the best path for weight vector j of the last
    /// `pass_many` over k vectors.
    fn used(&self, arg: &[u32], k: usize, j: usize) -> Vec<u32> {
        let mut used = vec![0u32; NUM_TYPES];
        let first_term = self.layer_start[N_LAYERS] as usize;
        let mut i = 0usize;
        for li in 0..N_LAYERS {
            let x = self.edges[arg[i * k + j] as usize];
            let c = li % (NUM_COLORS + 1);
            if c != NUM_COLORS {
                used[c * MAX_VALUE + li / (NUM_COLORS + 1)] = x & 7;
            }
            i = (x >> 3) as usize;
        }
        used[JOKER] = self.term[i - first_term] as u32;
        used
    }
}

impl<E: Entry> Solver<E> {
    /// For a key past the last value: DEAD_END, or the rack jokers placed (as `f`).
    fn complete(&self, key: Key) -> i8 {
        for cc in 0..NUM_COLORS {
            if get_n(key.state, cc, 0) != 0 || get_n(key.state, cc, 1) != 0 {
                return DEAD_END;
            }
        }
        if key.pts < self.min_points || key.jused < self.jm {
            return DEAD_END;
        }
        (key.jused - self.jm) as i8
    }
}

fn used_of_steps(mandatory: &[u32], jused: u32, steps: &[Step]) -> Vec<u32> {
    let mut used = vec![0u32; NUM_TYPES];
    for &(v, c, kind, u, ..) in steps {
        if kind == 0 {
            let t = c as usize * MAX_VALUE + v as usize - 1;
            used[t] = u as u32 - mandatory[t];
        }
    }
    used[JOKER] = jused - mandatory[JOKER];
    used
}

/// For each weight vector (prefix sums per type, as in `solve_core`): None if infeasible,
/// else (best weight, optional copies of each type placed), the same as `solve_core`.
pub fn best_plays_core(mandatory: &[u32], optional: &[u32], wpres: &[Vec<Vec<f64>>], min_points: u32,
                       max_nodes: usize) -> Vec<Option<(f64, Vec<u32>)>> {
    best_plays_with_mobility(mandatory, optional, wpres, min_points, max_nodes, false).0
}

/// `best_plays_core`, and with `mobility` (only for min_points 0, where it is the same
/// graph) also `forced_mobility_core` for each play found, from the same list of states.
/// The second list is empty when the states were too many to list.
pub fn best_plays_with_mobility(mandatory: &[u32], optional: &[u32], wpres: &[Vec<Vec<f64>>], min_points: u32,
                                max_nodes: usize, mobility: bool) -> (Vec<Option<(f64, Vec<u32>)>>, Vec<Option<u32>>) {
    match Graph::build(mandatory, optional, min_points, max_nodes) {
        Some(g) => {
            let (mut val, mut arg) = (Vec::new(), Vec::new());
            let mut plays: Vec<Option<(f64, Vec<u32>)>> = Vec::with_capacity(wpres.len());
            for chunk in wpres.chunks(g.batch(wpres.len())) {
                let refs: Vec<&[Vec<f64>]> = chunk.iter().map(|w| &w[..]).collect();
                g.pass_many(&refs, &mut val, &mut arg);
                for j in 0..chunk.len() {
                    plays.push(if val[j] == NEG { None } else { Some((val[j], g.used(&arg, chunk.len(), j))) });
                }
            }
            let mut after = Vec::new();
            if mobility && min_points == 0 {
                let found: Vec<&[u32]> = plays.iter().flatten().map(|(_, s)| &s[..]).collect();
                let mut forced = g.forced_many(optional, &found, &mut val, &mut arg).into_iter();
                after = plays.iter().map(|p| p.as_ref().and_then(|_| forced.next().unwrap())).collect();
            }
            (plays, after)
        }
        None => (wpres.iter().map(|w| {
            solve_core(mandatory, optional, w.clone(), min_points)
                .map(|(best, jused, steps)| (best, used_of_steps(mandatory, jused, &steps)))
        }).collect(), Vec::new()),
    }
}

/// For each play S (S[t] <= optional[t]): None if mandatory + S cannot be arranged, else
/// the most tiles of optional - S that can then be placed as well, which is
/// `solve_core(mandatory + S, optional - S)` with unit weights: the mobility after S.
pub fn forced_mobility_core(mandatory: &[u32], optional: &[u32], plays: &[Vec<u32>], max_nodes: usize) -> Vec<Option<u32>> {
    match Graph::build(mandatory, optional, 0, max_nodes) {
        Some(g) => {
            let (mut val, mut arg) = (Vec::new(), Vec::new());
            let refs: Vec<&[u32]> = plays.iter().map(|s| &s[..]).collect();
            g.forced_many(optional, &refs, &mut val, &mut arg)
        }
        None => plays.iter().map(|s| {
            let m2: Vec<u32> = mandatory.iter().zip(s).map(|(a, b)| a + b).collect();
            let o2: Vec<u32> = optional.iter().zip(s).map(|(a, b)| a - b).collect();
            solve_core(&m2, &o2, unit_prefix(&o2), 0).map(|r| r.0 as u32)
        }).collect(),
    }
}

#[cfg(feature = "python")]
fn check_vectors(mandatory: &[u32], optional: &[u32], min_points: u32) -> PyResult<()> {
    if mandatory.len() != NUM_TYPES || optional.len() != NUM_TYPES {
        return Err(pyo3::exceptions::PyValueError::new_err("vectors must have length 53"));
    }
    if min_points > 127 {
        return Err(pyo3::exceptions::PyValueError::new_err("min_points must be <= 127"));
    }
    if mandatory.iter().zip(optional).any(|(a, b)| a + b >= 7) {
        return Err(pyo3::exceptions::PyValueError::new_err("too many copies of a tile type"));
    }
    Ok(())
}

/// Python: ([None or (best weight, used)] for each weight vector, [mobility after each play
/// found, if `mobility` and min_points is 0]) (see `best_plays_with_mobility`).
/// `weights[i][t]` is the weight of every copy of type t, summed in order as the Python
/// `_prefix_weights` does, so the prefix sums are the same numbers.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (mandatory, optional, weights, min_points=0, max_nodes=1_000_000, mobility=false))]
fn best_plays(mandatory: Vec<u32>, optional: Vec<u32>, weights: Vec<Vec<f64>>, min_points: u32,
              max_nodes: usize, mobility: bool) -> PyResult<(Vec<Option<(f64, Vec<u32>)>>, Vec<Option<u32>>)> {
    check_vectors(&mandatory, &optional, min_points)?;
    if weights.iter().any(|w| w.len() != NUM_TYPES) {
        return Err(pyo3::exceptions::PyValueError::new_err("each weight vector must have length 53"));
    }
    let wpres: Vec<Vec<Vec<f64>>> = weights
        .iter()
        .map(|w| {
            (0..NUM_TYPES)
                .map(|t| {
                    let mut acc = 0.0f64;
                    let mut pre = vec![0.0f64];
                    for _ in 0..optional[t] {
                        acc += w[t];
                        pre.push(acc);
                    }
                    pre
                })
                .collect()
        })
        .collect();
    Ok(best_plays_with_mobility(&mandatory, &optional, &wpres, min_points, max_nodes, mobility))
}

/// Python: [None or mobility] for each play (see `forced_mobility_core`).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (mandatory, optional, plays, max_nodes=1_000_000))]
fn forced_mobility(mandatory: Vec<u32>, optional: Vec<u32>, plays: Vec<Vec<u32>>, max_nodes: usize) -> PyResult<Vec<Option<u32>>> {
    check_vectors(&mandatory, &optional, 0)?;
    if plays.iter().any(|s| s.len() != NUM_TYPES || s.iter().zip(&optional).any(|(a, b)| a > b)) {
        return Err(pyo3::exceptions::PyValueError::new_err("a play must be a count vector within optional"));
    }
    Ok(forced_mobility_core(&mandatory, &optional, &plays, max_nodes))
}

// ---------------------------------------------------------------- can every tile be arranged?
// The threat check asks this for every dealt world: can the table plus an opponent's whole
// rack be laid out? Most answers are "no", and proving a "no" means exhausting every state of
// the DP, which with jokers on a big table takes long from one end of the values and often
// little from the other (the infeasible spot is found early or late). So the same DP, reduced
// to yes/no, runs from both ends in turns, with a node budget that doubles, until one finishes.

struct Feasible {
    mand: [u32; NUM_TYPES],
    jt: u32,
    cap: [[u32; MAX_VALUE + 3]; NUM_COLORS],
    fail: FxHashSet<u64>,
    nodes: usize,
    budget: usize,
    aborted: bool,
}

impl Feasible {
    fn new(m: &[u32]) -> Self {
        let mut mand = [0u32; NUM_TYPES];
        mand.copy_from_slice(&m[..NUM_TYPES]);
        let mut cap = [[0u32; MAX_VALUE + 3]; NUM_COLORS];
        for c in 0..NUM_COLORS {
            for v in 1..=MAX_VALUE {
                cap[c][v] = mand[c * MAX_VALUE + v - 1];
            }
        }
        Feasible { mand, jt: mand[JOKER], cap, fail: FxHashSet::default(), nodes: 0, budget: 0, aborted: false }
    }

    /// Same states and moves as `Solver::f` with no optional tiles. A failed key is final;
    /// a key left by an abort is not stored, so the search can resume with a larger budget.
    fn f(&mut self, key: Key) -> bool {
        if key.v as usize > MAX_VALUE {
            for cc in 0..NUM_COLORS {
                if get_n(key.state, cc, 0) != 0 || get_n(key.state, cc, 1) != 0 {
                    return false;
                }
            }
            return key.jused == self.jt;
        }
        let packed = key.pack();
        if self.fail.contains(&packed) {
            return false;
        }
        self.nodes += 1;
        if self.nodes > self.budget {
            self.aborted = true;
            return false;
        }
        let jrem = self.jt - key.jused;
        let v = key.v;
        if key.c as usize == NUM_COLORS {
            for jg in 0..=jrem {
                if groups_feasible(key.r_tot, key.maxg, jg) < 0 {
                    continue;
                }
                let nkey = Key { v: v + 1, c: 0, state: key.state, jused: key.jused + jg, pts: 0, r_tot: 0, maxg: 0 };
                if self.f(nkey) {
                    return true;
                }
                if self.aborted {
                    return false;
                }
            }
        } else {
            let c = key.c as usize;
            let u_i = self.mand[c * MAX_VALUE + (v as usize - 1)] as i32;
            let n1 = get_n(key.state, c, 0) as i32;
            let n2 = get_n(key.state, c, 1) as i32;
            let n3 = get_n(key.state, c, 2) as i32;
            let forced = n1 + n2;
            let cap1 = self.cap[c][v as usize + 1] as i32;
            let cap2 = self.cap[c][v as usize + 2] as i32;
            let jrem_i = jrem as i32;
            if forced <= u_i + jrem_i {
                for e3 in 0..=n3 {
                    let base = forced + e3;
                    let smax = if v as usize >= MAX_VALUE - 1 { 0 } else { u_i + jrem_i - base };
                    let mut s = 0;
                    while s <= smax {
                        let cons = base + s;
                        let nstate = set_color(key.state, c, s as u32, n1 as u32, (n2 + e3) as u32);
                        let mut r = 0.max(cons - jrem_i);
                        while r <= u_i.min(cons) {
                            let j = cons - r;
                            let jleft = jrem_i - j;
                            if !(s + n1 > cap1 + jleft || s > cap2 + jleft) {
                                let g = (u_i - r) as u32;
                                let nkey = Key {
                                    v,
                                    c: key.c + 1,
                                    state: nstate,
                                    jused: key.jused + j as u32,
                                    pts: 0,
                                    r_tot: key.r_tot + g,
                                    maxg: key.maxg.max(g),
                                };
                                if self.f(nkey) {
                                    return true;
                                }
                                if self.aborted {
                                    return false;
                                }
                            }
                            r += 1;
                        }
                        s += 1;
                    }
                }
            }
        }
        self.fail.insert(packed);
        false
    }

    /// Search on with `budget` more nodes: Some(answer), or None if the budget ran out.
    fn run(&mut self, budget: usize) -> Option<bool> {
        self.budget = self.nodes + budget;
        self.aborted = false;
        let ok = self.f(Key { v: 1, c: 0, state: 0, jused: 0, pts: 0, r_tot: 0, maxg: 0 });
        if self.aborted {
            None
        } else {
            Some(ok)
        }
    }
}

/// The tiles with every value v turned into 14 - v: runs read the other way, groups stay.
fn reversed_values(m: &[u32]) -> Vec<u32> {
    let mut out = vec![0u32; NUM_TYPES];
    for c in 0..NUM_COLORS {
        for v in 0..MAX_VALUE {
            out[c * MAX_VALUE + (MAX_VALUE - 1 - v)] = m[c * MAX_VALUE + v];
        }
    }
    out[JOKER] = m[JOKER];
    out
}

/// Can *all* of these tiles be partitioned into valid sets? (`solve` with nothing optional.)
pub fn can_arrange_core(m: &[u32]) -> bool {
    if m.iter().all(|&x| x == 0) {
        return true;
    }
    let rev = reversed_values(m);
    let mut fwd = Feasible::new(m);
    let mut bwd = Feasible::new(&rev);
    let mut budget = 64usize;
    loop {
        if let Some(ok) = fwd.run(budget) {
            return ok;
        }
        if let Some(ok) = bwd.run(budget) {
            return ok;
        }
        budget *= 2;
    }
}

#[cfg(feature = "python")]
#[pyfunction]
fn can_arrange(tiles: Vec<u32>) -> PyResult<bool> {
    if tiles.len() != NUM_TYPES {
        return Err(pyo3::exceptions::PyValueError::new_err("vectors must have length 53"));
    }
    Ok(can_arrange_core(&tiles))
}

// ---------------------------------------------------------------- dealing the threat check's worlds
// CPython's Mersenne Twister and `random.shuffle`, step for step, so that a native agent
// deals exactly the worlds the pure-Python code (the browser beta) deals from the same
// `random.Random` state. Python hands over its state and takes back the advanced one.

const MT_N: usize = 624;
const MT_M: usize = 397;

struct Mt {
    mt: Vec<u32>,
    index: usize,
}

impl Mt {
    fn next_u32(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0x0, 0x9908_b0df];
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        if self.index >= MT_N {
            let mt = &mut self.mt;
            for kk in 0..MT_N - MT_M {
                let y = (mt[kk] & UPPER) | (mt[kk + 1] & LOWER);
                mt[kk] = mt[kk + MT_M] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            for kk in MT_N - MT_M..MT_N - 1 {
                let y = (mt[kk] & UPPER) | (mt[kk + 1] & LOWER);
                mt[kk] = mt[kk + MT_M - MT_N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            let y = (mt[MT_N - 1] & UPPER) | (mt[0] & LOWER);
            mt[MT_N - 1] = mt[MT_M - 1] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `Random._randbelow_with_getrandbits(n)` for 1 <= n < 2**32.
    fn below(&mut self, n: u32) -> u32 {
        let k = 32 - n.leading_zeros();
        loop {
            let r = self.next_u32() >> (32 - k);
            if r < n {
                return r;
            }
        }
    }

    /// `Random.shuffle(x)`.
    fn shuffle(&mut self, x: &mut [u32]) {
        for i in (1..x.len()).rev() {
            let j = self.below(i as u32 + 1) as usize;
            x.swap(i, j);
        }
    }
}

/// `worlds` deals of `unseen` (tile types, shuffled in place one deal after another) into
/// racks of `sizes` tiles, plus for each rack whether it is an initial meld by itself
/// (asked only where `unmelded`). Returns the advanced state and index too.
pub fn deal_worlds_core(state: Vec<u32>, index: usize, unseen: &[u32], sizes: &[usize], worlds: usize,
                        unmelded: &[bool], initial_meld: u32)
                        -> (Vec<u32>, usize, Vec<Vec<Vec<u32>>>, Vec<Vec<bool>>) {
    let mut rng = Mt { mt: state, index };
    let mut tiles = unseen.to_vec();
    let zero = vec![0u32; NUM_TYPES];
    let mut hands = Vec::with_capacity(worlds);
    let mut alone = Vec::with_capacity(worlds);
    for _ in 0..worlds {
        rng.shuffle(&mut tiles);
        let mut racks = Vec::with_capacity(sizes.len());
        let mut meld = Vec::with_capacity(sizes.len());
        let mut k = 0;
        for (i, &s) in sizes.iter().enumerate() {
            let mut c = vec![0u32; NUM_TYPES];
            for &t in &tiles[k..k + s] {
                c[t as usize] += 1;
            }
            k += s;
            meld.push(unmelded[i] && c.iter().any(|&x| x > 0) && {
                let wpre: Vec<Vec<f64>> = vec![vec![0.0]; NUM_TYPES];
                solve_core(&c, &zero, wpre, initial_meld).is_some()
            });
            racks.push(c);
        }
        hands.push(racks);
        alone.push(meld);
    }
    (rng.mt, rng.index, hands, alone)
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::type_complexity)]
fn deal_worlds(state: Vec<u32>, index: usize, unseen: Vec<u32>, sizes: Vec<usize>, worlds: usize,
               unmelded: Vec<bool>, initial_meld: u32)
               -> PyResult<(Vec<u32>, usize, Vec<Vec<Vec<u32>>>, Vec<Vec<bool>>)> {
    if state.len() != MT_N || index > MT_N || sizes.len() != unmelded.len()
        || sizes.iter().sum::<usize>() > unseen.len() || unseen.iter().any(|&t| t as usize >= NUM_TYPES)
        || initial_meld > 127
    {
        return Err(pyo3::exceptions::PyValueError::new_err("bad state, sizes or tiles"));
    }
    Ok(deal_worlds_core(state, index, &unseen, &sizes, worlds, &unmelded, initial_meld))
}

#[cfg(feature = "python")]
#[pymodule]
fn rummikub_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_steps, m)?)?;
    m.add_function(wrap_pyfunction!(mobility_draws, m)?)?;
    m.add_function(wrap_pyfunction!(best_plays, m)?)?;
    m.add_function(wrap_pyfunction!(forced_mobility, m)?)?;
    m.add_function(wrap_pyfunction!(can_arrange, m)?)?;
    m.add_function(wrap_pyfunction!(deal_worlds, m)?)?;
    Ok(())
}
