//! `orr bench`: how long a scene's frames take, and which passes take it.

use std::time::Instant;

use orr::scene::FrameStats;
use orr_examples::perf::{frame_gpu_ms, frame_to_frame_ms, pass_times, percentile};
use serde_json::{Map, json};

use crate::args::Bench;
use crate::look::Picture;
use crate::scene::Scene;
use crate::session::{Session, Shot};
use crate::{Result, print, print_json};

/// Frames rendered first, which load and compile.
const SETTLE: u32 = 60;
/// s of the scene from one frame to the next.
const STEP: f64 = 1.0 / 60.0;
/// The passes that a table lists.
const PASSES: usize = 24;

pub(crate) fn bench(args: &Bench) -> Result<()> {
    let motion = &args.look.motion;
    let scene = Scene::open(&args.source, motion.clip.as_deref())?;
    let picture = Picture::new(&scene, &args.look, None, false)?;
    let mut session = Session::new(&scene, &args.look, &picture, true)?;
    let image = session.image(picture.size)?;
    let shot = |i: u32| Shot {
        target: Some(&image),
        ..Shot::of(
            &picture,
            f64::from(i) * STEP * f64::from(motion.speed),
            STEP as f32,
        )
    };
    session.settle(SETTLE, |_| shot(0), |_| Ok(()))?;
    let mut stats: Vec<FrameStats> = Vec::new();
    let mut first = None;
    // The figures of a frame arrive with a later one.
    let count = args.frames + session.frames_in_flight;
    let started = Instant::now();
    for i in 0..count {
        let id = session.frame(None, shot(i), |_, _| Ok(()))?;
        let first = *first.get_or_insert(id);
        let timed = first..first + u64::from(args.frames);
        let done = session.renderer.completed_stats().iter();
        stats.extend(done.filter(|s| timed.contains(&s.frame)).cloned());
    }
    let wall_ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(count);
    if stats.is_empty() {
        return Err("no frame's figures arrived".into());
    }
    let cpu: Vec<f64> = (stats.iter())
        .map(|s| s.cpu_work().as_secs_f64() * 1e3)
        .collect();
    let mut passes: Vec<(&str, [f64; 2])> = (pass_times(stats.iter()).iter())
        .map(|(name, ms)| (*name, spread(ms)))
        .collect();
    passes.sort_by(|a, b| b.1[0].total_cmp(&a.1[0]));
    let figures = [
        ("gpu", spread(&frame_gpu_ms(stats.iter()))),
        ("gpu_interval", spread(&frame_to_frame_ms(stats.iter()))),
        ("cpu", spread(&cpu)),
    ];
    let [w, h] = picture.size;
    let gpu = &session.gpu.caps().device_name;
    if args.json {
        let ms = |[p50, p90]: [f64; 2]| json!({"p50_ms": p50, "p90_ms": p90});
        let mut report = Map::new();
        report.insert("gpu_name".into(), json!(gpu));
        report.insert("size".into(), json!([w, h]));
        report.insert("frames".into(), json!(stats.len()));
        report.insert("wall_ms".into(), json!(wall_ms));
        for (name, figure) in figures {
            report.insert(name.into(), ms(figure));
        }
        let passes = passes.iter().map(|(name, t)| ((*name).to_owned(), ms(*t)));
        report.insert("passes".into(), passes.collect::<Map<_, _>>().into());
        return print_json(&report.into());
    }
    let mut text = format!(
        "{gpu}, {w} x {h}, {} frames, {wall_ms:.2} ms each on the clock\n\n  median     90%\n",
        stats.len()
    );
    let line = |name: &str, [p50, p90]: [f64; 2]| format!("{p50:8.2}{p90:8.2} ms  {name}\n");
    let names = [
        "GPU at work",
        "GPU from one frame's end to the next's",
        "render thread",
    ];
    for (name, (_, figure)) in names.into_iter().zip(figures) {
        text += &line(name, figure);
    }
    text.push('\n');
    for (name, ms) in passes.iter().take(PASSES) {
        text += &line(name, *ms);
    }
    print(text.trim_end())
}

/// The median and the 90th percentile.
fn spread(ms: &[f64]) -> [f64; 2] {
    [0.5, 0.9].map(|p| percentile(ms, p))
}
