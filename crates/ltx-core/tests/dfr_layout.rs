//! `ltx_core::dfr` against diffusers 0.43.0's `dfr_layout.py` (and the DFR
//! temporal pipeline's audio window) on the reference numbers written by
//! `scripts/reference/fixtures_dfr_layout.py`. Integers must match exactly;
//! masks, blend weights and coordinates bit for bit (f32), the audio
//! window to f32 rounding.

use ltx_core::dfr::*;
use serde_json::Value;

fn fixture() -> Value {
    let p =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dfr_layout.json");
    serde_json::from_str(
        &std::fs::read_to_string(&p).expect("run scripts/reference/fixtures_dfr_layout.py"),
    )
    .unwrap()
}

fn u(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}
fn us(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(u).collect()
}
fn fs(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}
fn is_err(v: &Value) -> bool {
    v.as_str() == Some("error")
}
fn ivs(v: &[Interval]) -> Vec<Vec<usize>> {
    v.iter()
        .map(|i| vec![i.start, i.end, i.left_ramp, i.right_ramp])
        .collect()
}
fn want_ivs(v: &Value) -> Vec<Vec<usize>> {
    v.as_array().unwrap().iter().map(us).collect()
}
fn exact(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}[{i}]: {x} vs {y}");
    }
}

#[test]
fn canvas() {
    let f = fixture();
    let cases = f["canvas"].as_array().unwrap();
    for c in cases {
        let (n, tcr) = (u(&c["num_frames"]), u(&c["tcr"]));
        if !c["segment_choice"].is_null() {
            assert_eq!(
                choose_segment_length(n - 1, tcr),
                u(&c["segment_choice"]),
                "segment {n} {tcr}"
            );
        }
        match resolve_canvas(n, tcr) {
            Err(_) => assert!(is_err(&c["result"]), "resolve_canvas({n}, {tcr}) failed"),
            Ok(r) => {
                let w = c["result"]
                    .as_array()
                    .unwrap_or_else(|| panic!("resolve_canvas({n}, {tcr}) should fail"));
                assert_eq!(
                    (r.frames, r.segment, r.positions),
                    (u(&w[0]), u(&w[1]), us(&w[2])),
                    "{n} {tcr}"
                );
            }
        }
    }
    eprintln!("{} canvases", cases.len());
}

#[test]
fn seams_and_counts() {
    let f = fixture();
    for c in f["seams"].as_array().unwrap() {
        let r = split_canvas_at_seams(
            &us(&c["seams"]),
            u(&c["num_tiles"]),
            u(&c["overlap"]),
            u(&c["dim"]),
        );
        match r {
            Err(_) => assert!(is_err(&c["result"]), "{c}"),
            Ok(v) => assert_eq!(ivs(&v), want_ivs(&c["result"]), "{c}"),
        }
    }
    for c in f["count"].as_array().unwrap() {
        match split_by_count(u(&c["dim"]), u(&c["num_tiles"]), u(&c["overlap"])) {
            Err(_) => assert!(is_err(&c["result"]), "{c}"),
            Ok(v) => assert_eq!(ivs(&v), want_ivs(&c["result"]), "{c}"),
        }
    }
}

#[test]
fn temporal_tiles() {
    let f = fixture();
    let cases = f["temporal"].as_array().unwrap();
    for c in cases {
        let r = temporal_tile_plan(&us(&c["seams"]), u(&c["num_frames"]), u(&c["num_tiles"]), 8);
        match r {
            Err(_) => assert!(is_err(&c["result"]), "{c}"),
            Ok(tiles) => {
                let w = c["result"].as_array().unwrap();
                assert_eq!(tiles.len(), w.len());
                for (t, w) in tiles.iter().zip(w) {
                    assert_eq!(ivs(&[t.interval])[0], us(&w["interval"]));
                    assert_eq!(
                        (t.pixel_start, t.pixel_end),
                        (u(&w["pixel_start"]), u(&w["pixel_end"]))
                    );
                    assert_eq!(t.anchors, us(&w["anchors"]));
                    assert_eq!(t.slots, us(&w["slots"]));
                }
            }
        }
    }
    eprintln!("{} temporal plans", cases.len());
}

#[test]
fn masks() {
    let f = fixture();
    for c in f["trapezoid"].as_array().unwrap() {
        let m = trapezoidal_mask_1d(u(&c["length"]), u(&c["left"]), u(&c["right"]));
        exact(&format!("trapezoid {c:.40}"), &m, &fs(&c["mask"]));
    }
    for c in f["rectangle"].as_array().unwrap() {
        exact(
            "rectangle",
            &rectangular_mask_1d(u(&c["length"]), u(&c["left"])),
            &fs(&c["mask"]),
        );
    }
}

fn shape3(v: &Value) -> (usize, usize, usize) {
    let s = us(v);
    (s[0], s[1], s[2])
}

#[test]
fn epilogue() {
    let f = fixture();
    for c in f["epilogue"].as_array().unwrap() {
        let r = epilogue_tiles(shape3(&c["shape"]), u(&c["frame_tiles"]), &us(&c["seams"]));
        match r {
            Err(_) => assert!(is_err(&c["result"]), "{}", c["shape"]),
            Ok(tiles) => {
                let w = c["result"].as_array().unwrap();
                assert_eq!(tiles.len(), w.len(), "{}", c["shape"]);
                for (t, w) in tiles.iter().zip(w) {
                    let r = |r: &std::ops::Range<usize>| vec![r.start, r.end];
                    assert_eq!(r(&t.frames), us(&w["frames"]));
                    assert_eq!(r(&t.heights), us(&w["heights"]));
                    assert_eq!(r(&t.widths), us(&w["widths"]));
                    exact("blend weight", &t.blend_weight(), &fs(&w["blend_weight"]));
                }
            }
        }
    }
}

#[test]
fn token_plans() {
    let f = fixture();
    for c in f["token_plan"].as_array().unwrap() {
        let (lf, lh, lw) = shape3(&c["latent"]);
        let t = c["tiles"].as_array().unwrap();
        let tiles = epilogue_tiles(shape3(&t[0]), u(&t[1]), &us(&t[2])).unwrap();
        let coords = fs(&c["coords"]);
        match video_tile_plan(&tiles, &coords, lf, lh, lw) {
            Err(e) => assert!(is_err(&c["result"]), "{e}"),
            Ok(plan) => {
                let w = c["result"].as_array().unwrap();
                assert_eq!(plan.len(), w.len());
                for (p, w) in plan.iter().zip(w) {
                    assert_eq!(p.keep, us(&w["keep"]));
                    exact("weights", &p.weights, &fs(&w["weights"]));
                    exact("coords", &p.coords, &fs(&w["coords"]));
                }
                eprintln!(
                    "plan {lf}x{lh}x{lw}: {} tiles, {} tokens",
                    plan.len(),
                    coords.len() / 6
                );
            }
        }
    }
}

#[test]
fn audio_windows() {
    let f = fixture();
    for c in f["audio_window"].as_array().unwrap() {
        let d = u(&c["d"]);
        let (w, n) = audio_window_for_tile(
            &fs(&c["audio"]),
            d,
            u(&c["pixel_start"]),
            u(&c["tile_frames"]),
            c["playback_fps"].as_f64().unwrap() as f32,
            c["source_seconds"].as_f64().unwrap(),
            c["conditioning_fps"].as_f64().unwrap() as f32,
            25.0,
        );
        assert_eq!(n, u(&c["frames"]));
        let want = fs(&c["window"]);
        let e = w
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(e < 1e-5, "audio window off by {e}");
    }
}

#[test]
fn pillow_lanczos() {
    let f = fixture();
    for c in f["lanczos"].as_array().unwrap() {
        let src: Vec<u8> = us(&c["src"]).into_iter().map(|v| v as u8).collect();
        let out = pil_lanczos_rgb8(&src, u(&c["w"]), u(&c["h"]), u(&c["ow"]), u(&c["oh"]));
        let want: Vec<u8> = us(&c["out"]).into_iter().map(|v| v as u8).collect();
        assert_eq!(
            out, want,
            "{}x{} -> {}x{}",
            c["w"], c["h"], c["ow"], c["oh"]
        );
    }
}
