//! An offscreen display through `orr::Renderer`: every frame's image comes out once and in order,
//! as the display encodes it, however slowly they are taken, and the renderer gives each frame's
//! figures once. And a recording of such a display.

use std::time::Duration;

use orr::output::{
    CalibrationPattern, Display, DisplayImage, DisplayRequest, Recording, RecordingDesc,
};
use orr::scene::FrameTime;
use orr::{FrameDesc, Renderer};
use orr_gpu::OutputFormat;
use tests::gpu::{assert_clean, device, wait};
use tests::renderer::renderer_desc;

const FRAMES: u64 = 12;
const EXTENT: [u32; 2] = [322, 182];

/// The patch frame `id` shows, in nits.
fn patch(id: u64) -> f32 {
    10.0 * id as f32
}

/// The level of the center of `image`, 1.0 at paper white.
fn center(image: &DisplayImage) -> [f32; 3] {
    let shot = image.screenshot();
    let [w, h] = image.size.map(|n| n as usize);
    let at = 4 * ((h / 2) * w + w / 2);
    [shot.rgba[at], shot.rgba[at + 1], shot.rgba[at + 2]]
}

#[test]
fn offscreen_images_come_out_whole_and_in_order() {
    let gpu = device();
    let desc = renderer_desc();
    let mut renderer = Renderer::new(gpu, desc).unwrap();
    // Relative steps of an 8-bit sRGB code, a 10-bit PQ code and the half floats of two images, which
    // a store may truncate, at these levels.
    for (encoding, tolerance) in [
        (OutputFormat::Sdr, 0.02),
        (OutputFormat::Hdr10Pq, 0.01),
        (OutputFormat::ScRgb, 0.002),
    ] {
        let request = DisplayRequest {
            encoding: Some(encoding),
            ..DisplayRequest::default()
        };
        let (mut display, images) =
            Display::offscreen(gpu, EXTENT, &request, desc.frames_in_flight, 2).unwrap();
        let slow = std::thread::spawn(move || {
            let taken = images.iter().map(|image| {
                std::thread::sleep(Duration::from_millis(3));
                assert_eq!((image.size, image.display.encoding), (EXTENT, encoding));
                let want = patch(image.frame) / image.display.paper_white_nits;
                for c in center(&image) {
                    let off = (c / want - 1.0).abs();
                    assert!(off < tolerance, "{encoding:?}: {c} for {want}");
                }
                if encoding == OutputFormat::Sdr {
                    assert!(image.srgb8() == image.screenshot().srgb8());
                }
                image.frame
            });
            taken.collect::<Vec<u64>>()
        });
        let (mut ids, mut figures) = (Vec::new(), Vec::new());
        let mut last = None;
        for i in 0..=FRAMES {
            // The last frame shows nothing: it reads the figures of those before it.
            let shows = i < FRAMES;
            if let Some(point) = last.take_if(|_| !shows) {
                wait(point);
            }
            let mut f = renderer
                .begin_frame(FrameDesc {
                    time: FrameTime::default(),
                    scenes: &[],
                    display: shows.then_some(&mut display),
                })
                .unwrap();
            if shows {
                ids.push(f.id());
                let nits = patch(f.id());
                f.pattern(CalibrationPattern::PaperWhite { nits }).unwrap();
            }
            last = Some(f.end().unwrap());
            figures.extend(renderer.completed_stats().iter().map(|s| s.frame));
        }
        drop(display);
        assert_eq!(slow.join().unwrap(), ids);
        figures.retain(|frame| ids.contains(frame));
        assert_eq!(figures, ids);
        wait(last.unwrap());
    }
    assert_clean();
}

#[test]
fn a_recording_holds_its_frames_and_their_times() {
    let gpu = device();
    let desc = renderer_desc();
    for times_file in [true, false] {
        let mut renderer = Renderer::new(gpu, desc).unwrap();
        let folder = std::env::temp_dir().join(format!("orr-recording-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut recording = Recording::new(RecordingDesc {
            path: folder.join("film.png"),
            rate: 24,
            frames: 3,
            settle: 2,
            hdr: false,
            times_file,
            ffmpeg: "ffmpeg".into(),
            sound: None,
        })
        .unwrap();
        let mut display = (recording.open_display(gpu, EXTENT, desc.frames_in_flight)).unwrap();
        let mut last = None;
        for i in 0.. {
            recording.update(renderer.completed_stats()).unwrap();
            if recording.done() {
                break;
            }
            let mut f = renderer
                .begin_frame(FrameDesc {
                    time: recording.time(i),
                    scenes: &[],
                    display: Some(&mut display),
                })
                .unwrap();
            let nits = patch(i + 1);
            f.pattern(CalibrationPattern::PaperWhite { nits }).unwrap();
            last = Some(f.end().unwrap());
        }
        let film = recording.finish().unwrap();
        wait(last.unwrap());
        drop(display);

        assert_eq!(film.times.len(), 3);
        assert!(film.times.iter().all(|t| t.recording_ms > 0.0));
        assert_eq!(film.times_path.is_some(), times_file);
        if let Some(path) = &film.times_path {
            let rows = std::fs::read_to_string(path).unwrap();
            assert_eq!(rows.lines().count(), 4, "{rows}");
        }
        let mut files: Vec<_> = (std::fs::read_dir(&folder).unwrap())
            .map(|f| f.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        let named = ["film-00000.png", "film-00001.png", "film-00002.png"];
        assert_eq!(files[..3], named);
        let times: &[&str] = if times_file { &["film.times.csv"] } else { &[] };
        assert_eq!(files[3..], *times);
        std::fs::remove_dir_all(&folder).unwrap();
    }
    assert_clean();
}
