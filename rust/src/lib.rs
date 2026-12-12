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
use rustc_hash::FxHashMap;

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

struct Solver {
    mand: [u32; NUM_TYPES],
    opt: [u32; NUM_TYPES],
    wpre: Vec<Vec<f64>>,
    min_points: u32,
    use_pts: bool,
    ub: Vec<[f64; NUM_COLORS + 1]>,
    jm: u32,
    jt: u32,
    cap: [[u32; MAX_VALUE + 3]; NUM_COLORS],
    memo: FxHashMap<u64, (f64, Choice)>,
}

impl Solver {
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
        if let Some(&(val, _)) = self.memo.get(&packed) {
            return val;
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
        self.memo.insert(packed, (best, best_choice));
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
    let mut mand = [0u32; NUM_TYPES];
    let mut opt = [0u32; NUM_TYPES];
    mand.copy_from_slice(mandatory);
    opt.copy_from_slice(optional);
    let mut cap = [[0u32; MAX_VALUE + 3]; NUM_COLORS];
    for c in 0..NUM_COLORS {
        for v in 1..=MAX_VALUE {
            let t = c * MAX_VALUE + v - 1;
            cap[c][v] = mand[t] + opt[t];
        }
    }
    let ub = upper_bounds(&wpre);
    let mut solver = Solver {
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
    };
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

#[cfg(feature = "python")]
#[pymodule]
fn rummikub_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_steps, m)?)?;
    Ok(())
}
