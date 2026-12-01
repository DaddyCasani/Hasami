//! Memory behavior of the edge decontamination, measured with the peak resident set of this
//! process (Linux only: it reads `/proc/self`). Everything lives in ONE test because the peak is
//! per process; it is also why this is an integration test with its own binary.

use hasami_core::pipeline::cut::{
    DECONTAMINATE_PLANES, DEFAULT_MAX_MEMORY, decontaminate_memory, decontaminate_with_limit,
};
use image::{Rgba, RgbaImage};

/// Peak resident memory (bytes) since the last [`reset_peak`].
fn peak_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// Resets the peak to the current resident size (`/proc/self/clear_refs`, value 5).
fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// A subject (soft-edged ellipse) over a contaminated edge, cheap to generate at any size.
fn synthetic(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let dx = (f64::from(x) / f64::from(w) - 0.5) / 0.4;
        let dy = (f64::from(y) / f64::from(h) - 0.5) / 0.4;
        let a = ((1.0 - dx.hypot(dy)) * 40.0).clamp(0.0, 1.0);
        let mix = |fg: f64, bg: f64| (a * fg + (1.0 - a) * bg).round() as u8;
        Rgba([
            mix(210.0, 10.0),
            mix(70.0, 220.0),
            mix(90.0, 40.0),
            (a * 255.0) as u8,
        ])
    })
}

#[test]
fn peak_memory_stays_under_the_limit_on_a_24_megapixel_image() {
    if !reset_peak() {
        eprintln!("cannot reset the peak resident size here: skipping");
        return;
    }

    // 1) 24 MP under the default 1.5 GiB limit: it needs bands, and the process peak (the
    //    image included) stays below the limit.
    let (w, h) = (6000, 4000);
    assert!(decontaminate_memory(w, h) > DEFAULT_MAX_MEMORY);
    reset_peak();
    let mut big = synthetic(w, h);
    let bands = decontaminate_with_limit(&mut big, DEFAULT_MAX_MEMORY);
    let peak = peak_rss().unwrap();
    eprintln!(
        "24 MP: {bands} bands, process peak {:.0} MiB, limit {:.0} MiB, whole-image estimate {:.0} MiB",
        peak as f64 / 1048576.0,
        DEFAULT_MAX_MEMORY as f64 / 1048576.0,
        decontaminate_memory(w, h) as f64 / 1048576.0
    );
    assert!(bands > 1);
    assert!(
        peak < DEFAULT_MAX_MEMORY,
        "peak {peak} >= limit {DEFAULT_MAX_MEMORY}"
    );

    // The edge really was repaired (green leaked in before; the red subject color after).
    let before = synthetic(w, h);
    let changed = before
        .pixels()
        .zip(big.pixels())
        .filter(|(a, b)| a != b)
        .count();
    assert!(changed > 1000, "decontamination changed {changed} pixels");
    drop(big);
    drop(before);

    // 2) Calibration on a 6 MP image, whole: the estimate must not be lower than reality.
    //    (After the big case, which needs a process with no leftover heap.)
    let mut small = synthetic(3000, 2000);
    let base = {
        reset_peak();
        peak_rss().unwrap()
    };
    assert_eq!(decontaminate_with_limit(&mut small, u64::MAX), 1);
    let used = peak_rss().unwrap() - base;
    let plane = 3000u64 * 2000 * 4;
    eprintln!(
        "whole 3000x2000: {:.1} planes measured, {DECONTAMINATE_PLANES} budgeted",
        used as f64 / plane as f64
    );
    assert!(
        used <= plane * DECONTAMINATE_PLANES,
        "measured {used} bytes, estimate {} bytes",
        plane * DECONTAMINATE_PLANES
    );
    drop(small);
}
