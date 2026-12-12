//! WebAssembly entry point for the exact solver (same code as the Python extension).
//!
//! No bindings generator: JavaScript writes the inputs as f64 into `IN`, calls
//! `solve()`, and reads `OUT`. Layout of `IN`:
//!   [0..53)    mandatory counts      [53..106)  optional counts
//!   [106]      min_points            [107..)    prefix weights, optional[t] + 1 per type
//! Layout of `OUT` when `solve()` returns 1:
//!   [best weight, jokers used, number of steps, then 9 numbers per step]
//! (the same tuple `rummikub_core.solve_steps` returns to Python).

use rummikub_core::solve_core;

const NUM_TYPES: usize = 53;
const IN_LEN: usize = 2 * NUM_TYPES + 1 + NUM_TYPES * 9;
const OUT_LEN: usize = 3 + 9 * 13 * 5;

static mut IN: [f64; IN_LEN] = [0.0; IN_LEN];
static mut OUT: [f64; OUT_LEN] = [0.0; OUT_LEN];

#[no_mangle]
pub extern "C" fn input_ptr() -> *mut f64 {
    core::ptr::addr_of_mut!(IN) as *mut f64
}

#[no_mangle]
pub extern "C" fn output_ptr() -> *const f64 {
    core::ptr::addr_of!(OUT) as *const f64
}

#[no_mangle]
pub extern "C" fn input_len() -> usize {
    IN_LEN
}

/// 1 = feasible (OUT filled), 0 = infeasible, -1 = bad input.
#[no_mangle]
pub extern "C" fn solve() -> i32 {
    let inp: &[f64; IN_LEN] = unsafe { &*core::ptr::addr_of!(IN) };
    let mut mand = [0u32; NUM_TYPES];
    let mut opt = [0u32; NUM_TYPES];
    for t in 0..NUM_TYPES {
        mand[t] = inp[t] as u32;
        opt[t] = inp[NUM_TYPES + t] as u32;
        if opt[t] > 8 {
            return -1;
        }
    }
    let min_points = inp[2 * NUM_TYPES] as u32;
    if min_points > 127 {
        return -1;
    }
    let mut k = 2 * NUM_TYPES + 1;
    let mut wpre = Vec::with_capacity(NUM_TYPES);
    for t in 0..NUM_TYPES {
        let n = opt[t] as usize + 1;
        wpre.push(inp[k..k + n].to_vec());
        k += n;
    }
    match solve_core(&mand, &opt, wpre, min_points) {
        None => 0,
        Some((best, jused, steps)) => {
            let out: &mut [f64; OUT_LEN] = unsafe { &mut *core::ptr::addr_of_mut!(OUT) };
            if 3 + 9 * steps.len() > OUT_LEN {
                return -1;
            }
            out[0] = best;
            out[1] = jused as f64;
            out[2] = steps.len() as f64;
            for (i, s) in steps.iter().enumerate() {
                let b = 3 + 9 * i;
                let vals = [s.0, s.1, s.2, s.3, s.4, s.5, s.6, s.7, s.8];
                for (j, v) in vals.iter().enumerate() {
                    out[b + j] = *v as f64;
                }
            }
            1
        }
    }
}
