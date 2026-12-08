//! Every op and the tiny models against the CPU reference
//! (`ltx_model::check::run_all`). macOS only; on Linux the stub path is
//! exercised instead (see `stub_errors_on_non_macos`).
//!
//! On a Mac:
//!
//! ```text
//! cargo test -p ltx-metal
//! ```
//!
//! Tolerance 2e-3 (relative to the output's max magnitude): weights are
//! stored as f16 pairs, which is ~5e-4 per weight and accumulates to ~1e-3
//! over a long reduction; the dequantized-int formats are exact.

#[cfg(target_os = "macos")]
fn open() -> Option<ltx_metal::Metal> {
    match ltx_metal::Metal::new() {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_matches_cpu_reference() {
    let Some(be) = open() else { return };
    eprintln!("{}", ltx_core::Backend::name(&be));
    let results = ltx_model::check::run_all(&be, 2e-3);
    let mut bad = Vec::new();
    for r in &results {
        eprintln!(
            "{:<56} rel {:.2e} {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
        if !r.ok {
            bad.push(r.name.clone());
        }
    }
    assert!(bad.is_empty(), "failed: {bad:?}");
}

/// The row-chunked GEMM / head_split paths that a > 2 GiB activation takes
/// on a real card, forced here by a 64 KiB binding cap.
#[cfg(target_os = "macos")]
#[test]
fn metal_chunked_bindings_match_cpu_reference() {
    let mut opts = ltx_metal::MetalOptions::from_env();
    opts.max_binding = Some(65536);
    let be = match ltx_metal::Metal::with_options(opts) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    let results = ltx_model::check::run_all(&be, 2e-3);
    let bad: Vec<_> = results
        .iter()
        .filter(|r| !r.ok)
        .map(|r| r.name.clone())
        .collect();
    assert!(bad.is_empty(), "failed: {bad:?}");
}

/// linear4 sums every output over k in linear3's order with the same fma:
/// the two kernels agree bit for bit (f32 and int4 weights, a bias, GELU,
/// ragged edges in every dimension).
#[cfg(target_os = "macos")]
#[test]
fn metal_linear4_equals_linear3_exactly() {
    use ltx_core::{Backend, backend::Act, quant::Q4, rng::Rng};
    let open = |linear: u32| {
        let mut opts = ltx_metal::MetalOptions::from_env();
        opts.linear = linear;
        ltx_metal::Metal::with_options(opts)
    };
    let (Ok(a), Ok(b)) = (open(3), open(4)) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let (m, k, n) = (300, 200, 261);
    let mut r = Rng::new(11);
    let x = r.normal(m * k);
    let w = r.uniform(n * k, 0.3);
    let bias = r.normal(n);
    let q4 = Q4::quantize(&w, n, k, 64, false);
    let run = |be: &ltx_metal::Metal, quant: bool| {
        let wd = if quant {
            be.weight_q4(&q4)
        } else {
            be.weight(&w, n, k)
        };
        let (xd, bd, yd) = (be.upload(&x), be.upload(&bias), be.alloc(m * n));
        be.linear(&xd, 0, m, &wd, Some(&bd), Act::GeluTanh, &yd, 0);
        be.download(&yd)
    };
    for quant in [false, true] {
        let (ya, yb) = (run(&a, quant), run(&b, quant));
        let diff = ya
            .iter()
            .zip(&yb)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(
            diff, 0,
            "linear4 differs from linear3 in {diff} outputs (int4: {quant})"
        );
    }
}

/// On non-macOS targets `Metal::new` must fail with a clear message instead
/// of linking Metal frameworks.
#[cfg(not(target_os = "macos"))]
#[test]
fn stub_errors_on_non_macos() {
    let e = match ltx_metal::Metal::new() {
        Ok(_) => panic!("Metal::new must fail off macOS"),
        Err(e) => e,
    };
    assert!(e.to_string().contains("macOS"), "unexpected error: {e}");
}
