//! `orr probe`: what one pixel shows, and why.

use crate::args::Probe;
use crate::look::Picture;
use crate::scene::Scene;
use crate::session::{Session, Shot};
use crate::{Result, print};

/// Frames for textures and geometry to load and light to settle.
const SETTLE: u32 = 60;

pub(crate) fn probe(args: &Probe) -> Result<()> {
    let scene = Scene::open(&args.source, args.look.motion.clip.as_deref())?;
    let picture = Picture::new(&scene, &args.look, None, false)?;
    let ([x, y], [w, h]) = (args.pixel, picture.size);
    if x >= w || y >= h {
        return Err(format!("the image is {w} x {h}, so it has no pixel {x},{y}").into());
    }
    let mut session = Session::new(&scene, &args.look, &picture, true)?;
    let image = session.image(picture.size)?;
    let shot = |probe| Shot {
        target: Some(&image),
        probe,
        ..Shot::of(&picture, args.time, 1.0 / 60.0)
    };
    session.settle(SETTLE, |_| shot(None), |_| Ok(()))?;
    let id = session.frame(None, shot(Some(args.pixel)), |_, _| Ok(()))?;
    session.wait()?;
    // It takes what the probed frame asked to load, which the report tells of too.
    session.frame(None, shot(None), |_, _| Ok(()))?;
    let report = session.renderer.probes(session.history, id).pop();
    print(
        report
            .ok_or("the probe never arrived")?
            .to_string()
            .trim_end(),
    )
}
