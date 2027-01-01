//! `orr doctor`: what this machine can run, and what it lacks.

use orr::Renderer;
use orr::output::{Recording, RecordingDesc};
use orr::scene::RendererDesc;
use orr_examples::linked::KERNELS;
use orr_examples::{enable_reconstruction, try_device};
use serde_json::{Map, json};

use crate::args::Doctor;
use crate::{Result, cook, print, print_json, view};

/// What a check found, or what is wrong.
type Found = Result<String, String>;

pub(crate) fn doctor(args: &Doctor) -> Result<()> {
    let checks = [
        ("gpu", gpu()),
        ("denoising", denoising()),
        ("films", film(args, false)),
        ("hdr_films", film(args, true)),
        ("windows", window()),
        ("cook_cache", Ok(cook::cache().display().to_string())),
    ];
    if args.json {
        let checks = checks.iter().map(|(name, found)| {
            let (Ok(text) | Err(text)) = found;
            let check = json!({"ok": found.is_ok(), "found": text});
            ((*name).to_owned(), check)
        });
        print_json(&checks.collect::<Map<_, _>>().into())?;
    } else {
        for (name, found) in &checks {
            let (mark, text) = match found {
                Ok(text) => ("ok", text),
                Err(text) => ("NO", text),
            };
            print(&format!("{mark}  {}: {text}", name.replace('_', " ")))?;
        }
    }
    match &checks[0].1 {
        Ok(_) => Ok(()),
        Err(_) => Err("orr renders nothing on this machine without a GPU it can use".into()),
    }
}

fn gpu() -> Found {
    let caps = try_device().map_err(ToString::to_string)?.caps();
    let kind = if caps.cpu { ", which is the CPU" } else { "" };
    Ok(format!(
        "{}, driver {}{kind}",
        caps.device_name, caps.driver
    ))
}

fn denoising() -> Found {
    let gpu = try_device().map_err(|_| "it needs the GPU")?;
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut renderer = Renderer::new(gpu, desc).map_err(|e| e.to_string())?;
    match enable_reconstruction(&mut renderer) {
        true => Ok("real time is denoised".into()),
        false => Err("real time shows its noise; --quality reference needs no denoising".into()),
    }
}

fn film(args: &Doctor, hdr: bool) -> Found {
    let desc = RecordingDesc {
        // Nothing is written until frames are.
        path: std::env::temp_dir().join("orr-doctor.mp4"),
        rate: 30,
        frames: 1,
        settle: 0,
        hdr,
        times_file: false,
        ffmpeg: args.ffmpeg.clone(),
        sound: None,
    };
    match Recording::new(desc) {
        Ok(_) => Ok(format!("{} encodes them", args.ffmpeg.display())),
        Err(orr::output::Error::Recording { problem, .. }) => Err(problem),
        Err(e) => Err(e.to_string()),
    }
}

fn window() -> Found {
    view::open([64, 64]).map(|_| "they open".into())
}
