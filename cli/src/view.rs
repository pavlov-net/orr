//! `orr view`: plays a scene in a window.

use orr::output::{DisplayRequest, Reconstruction, UiPass};
use orr::scene::Light;
use orr_examples::overlay::Overlay;
use orr_examples::window::{KeyCode, Window};

use crate::Result;
use crate::args::{Level, View};
use crate::look::{Picture, REFERENCE_SETTLE};
use crate::panel::{Panel, Playback, Settings};
use crate::scene::Scene;
use crate::session::{Session, Shot, gpu, sun_ids};
use crate::sound::Sound;

/// Opens a window, or says why none opens.
pub(crate) fn open([w, h]: [u32; 2]) -> Result<Window, String> {
    // winit's errors start with a line of its source.
    Window::try_new("orr", w, h).map_err(|e| match e.to_string().rsplit_once(": ") {
        Some((_, problem)) => problem.to_owned(),
        None => e.to_string(),
    })
}

pub(crate) fn view(args: &View) -> Result<()> {
    let look = &args.look;
    look.quality.check()?;
    gpu()?;
    let scene = Scene::open(&args.source, look.motion.clip.as_deref())?;
    // What the panel switches between.
    let mut picture = Picture::real_time(&scene, look, false)?;
    let mut reference = picture.reference(look);
    let [w, h] = picture.size;
    let mut window = open([w, h])
        .map_err(|e| format!("no window opens here: {e}"))?
        .lock_on_click();
    let mut session = Session::new(&scene, look, &picture, true)?;
    session.clock.looping = true;
    if Sound::any(&scene) {
        session.sound = Sound::live(&scene, &mut session.renderer)
            .inspect_err(|e| log::warn!("the scene's sounds don't play: {e}"))
            .ok();
    }
    let overlay = Overlay::new(session.frames_in_flight);
    window.attach_egui(overlay.context());
    let available = [session.denoises, session.skies];
    let exposure = &picture.output.exposure;
    let mut panel = Panel::new(
        overlay,
        look.light.fog,
        exposure,
        args.move_speed,
        available,
    );
    let mut playback = Playback {
        seconds: 0.0,
        seeks: 0,
        length: session.clock.length,
        paused: false,
        speed: look.motion.speed,
    };
    let mut settings = Settings {
        atmosphere: session.atmosphere,
        suns: session.suns.clone(),
        exposure: exposure.clone(),
        reconstruction: picture.output.reconstruction != Reconstruction::Off,
        reference: look.quality.quality == Level::Reference,
    };
    let denoising = match picture.output.reconstruction {
        Reconstruction::Off => Reconstruction::default(),
        on => on,
    };
    let mut applied = settings.clone();
    let mut display = window.open_display(
        session.gpu,
        &DisplayRequest::default(),
        session.frames_in_flight,
    );
    while window.pump_showing_paths(&session.renderer) {
        let delta = panel.count_frame(session.renderer.stats());
        let (telemetry, gathered) = (session.exposure, session.mean.frames());
        // Time changes nothing in a scene that holds still.
        let shown = |eye, playback: &Playback| (eye, session.moves.then_some(playback.seconds));
        let was = shown(picture.eye, &playback);
        window.run_egui(|input| {
            panel.show(
                input,
                &mut playback,
                &mut settings,
                telemetry.as_ref(),
                gathered,
            )
        });
        for key in window.take_keys() {
            match key {
                KeyCode::Space => playback.paused = !playback.paused,
                KeyCode::KeyH => panel.hidden = !panel.hidden,
                KeyCode::KeyL => log::info!("--view {}", picture.eye.view()),
                _ => {}
            }
        }
        picture.eye.fly(&mut window, panel.speed, delta);
        reference.eye = picture.eye;
        if !playback.paused {
            playback.seconds += f64::from(delta * playback.speed);
        }
        let changed = settings != applied;
        if was != shown(picture.eye, &playback) || changed {
            session.mean.restart(REFERENCE_SETTLE);
        }
        picture.output.exposure = settings.exposure.clone();
        reference.output.exposure = settings.exposure.clone();
        picture.output.reconstruction = match settings.reconstruction {
            true => denoising,
            false => Reconstruction::Off,
        };
        let shown = match settings.reference {
            true => &reference,
            false => &picture,
        };
        let mut shot = Shot::of(shown, playback.seconds, delta);
        shot.cut = settings.reference != applied.reference;
        shot.seeks = playback.seeks;
        shot.speed = match playback.paused {
            true => 0.0,
            false => playback.speed,
        };
        let mut ui = |pass: &mut UiPass<'_, '_>, id| panel.overlay.paint(pass, id);
        shot.ui = Some(&mut ui);
        session.frame_with(Some(&mut display), shot, |w, sky| {
            if settings.atmosphere != applied.atmosphere {
                sky.set(&settings.atmosphere);
            }
            if settings.suns == applied.suns {
                return Ok(());
            }
            for old in &applied.suns {
                if let Some(id) = old.id
                    && !settings.suns.iter().any(|s| s.id == old.id)
                {
                    w.remove_light(id)?;
                }
            }
            for sun in &mut settings.suns {
                let light = Light::Directional(sun.light);
                match sun.id {
                    None => sun.id = Some(w.add_light(&light)?),
                    Some(id) => w.set_light(id, &light)?,
                }
            }
            sky.set_lights(&sun_ids(&settings.suns));
            Ok(())
        })?;
        if changed {
            applied = settings.clone();
        }
    }
    display.wait_idle();
    session.wait()
}
