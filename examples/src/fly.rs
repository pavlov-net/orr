//! A camera flown with the keyboard and the mouse, and written down as a `--view` value.

use orr::math::{DVec3, EulerRot, Quat, Vec2, Vec3};

use crate::window::{KeyCode, Window};

/// How many times faster shift moves.
const RUN_SCALE: f32 = 8.0;
/// Radians per device unit of mouse motion.
const LOOK_SCALE: f32 = 0.0025;

/// A named camera.
#[derive(Clone, Copy, PartialEq)]
pub struct Camera {
    pub name: &'static str,
    pub position: DVec3,
    /// Yaw about +Y and pitch, in radians; yaw 0 looks down -Z.
    pub yaw: f32,
    pub pitch: f32,
    /// Roll about the view, in radians, which flying keeps.
    pub roll: f32,
    pub fov_y: f32,
}

impl Camera {
    pub fn looking(name: &'static str, eye: Vec3, at: Vec3, fov_y_degrees: f32) -> Self {
        let d = (at - eye).normalize();
        Camera {
            name,
            position: eye.as_dvec3(),
            yaw: (-d.x).atan2(-d.z),
            pitch: d.y.asin(),
            roll: 0.0,
            fov_y: fov_y_degrees.to_radians(),
        }
    }

    /// A camera at `position` turned by `rotation`, with a vertical field of view of `fov_y`
    /// radians.
    pub fn placed(name: &'static str, position: DVec3, rotation: Quat, fov_y: f32) -> Self {
        let (yaw, pitch, roll) = rotation.to_euler(EulerRot::YXZ);
        Camera {
            name,
            position,
            yaw,
            pitch,
            roll,
            fov_y,
        }
    }

    pub fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, self.roll)
    }

    /// The direction, of length 1, that `pixel` of a view of `extent` pixels shows.
    pub fn ray(&self, pixel: [u32; 2], [w, h]: [u32; 2]) -> Vec3 {
        let size = Vec2::new(w as f32, h as f32);
        let at = Vec2::from(pixel.map(|p| p as f32 + 0.5)) - 0.5 * size;
        let depth = 0.5 * size.y / (0.5 * self.fov_y).tan();
        self.rotation() * Vec3::new(at.x, -at.y, -depth).normalize()
    }

    /// Where a view of `extent` pixels shows `point`, in pixels from its top left corner; none
    /// behind the camera.
    pub fn pixel(&self, point: DVec3, [w, h]: [u32; 2]) -> Option<Vec2> {
        let size = Vec2::new(w as f32, h as f32);
        let p = self.rotation().inverse() * (point - self.position).as_vec3();
        let depth = 0.5 * size.y / (0.5 * self.fov_y).tan();
        (p.z < 0.0).then(|| 0.5 * size + Vec2::new(p.x, -p.y) * (depth / -p.z))
    }

    /// `--view`'s value: `x,y,z,yaw,pitch,fov`, the angles in degrees.
    pub fn parse(view: &str) -> Self {
        Self::try_parse(view).unwrap_or_else(|e| panic!("--view: {e}"))
    }

    /// [`Self::parse`], or what is wrong with `view`.
    pub fn try_parse(view: &str) -> Result<Self, String> {
        let numbers: Result<Vec<f64>, _> = view.split(',').map(|n| n.trim().parse()).collect();
        let numbers = numbers.map_err(|e| e.to_string())?;
        let numbers: [f64; 6] =
            (numbers.try_into()).map_err(|_| "expected X,Y,Z,YAW,PITCH,FOV".to_owned())?;
        let camera = Self::from_view(numbers);
        let sees = camera.fov_y > 0.0 && camera.fov_y < std::f32::consts::PI;
        if !sees || numbers.iter().any(|n| !n.is_finite()) {
            return Err("the field of view is between 0 and 180 degrees".into());
        }
        Ok(camera)
    }

    /// The camera of the numbers of a `--view` value.
    pub(crate) fn from_view([x, y, z, angles @ ..]: [f64; 6]) -> Self {
        let [yaw, pitch, fov_y] = angles.map(|a| a.to_radians() as f32);
        Self {
            name: "view",
            position: DVec3::new(x, y, z),
            yaw,
            pitch,
            roll: 0.0,
            fov_y,
        }
    }

    /// This view as a `--view` value, which has no roll.
    pub fn view(&self) -> String {
        let p = self.position;
        format!(
            "{:.3},{:.3},{:.3},{:.2},{:.2},{:.2}",
            p.x,
            p.y,
            p.z,
            self.yaw.to_degrees(),
            self.pitch.to_degrees(),
            self.fov_y.to_degrees()
        )
    }

    /// Moves by the held keys over `dt` seconds at `speed` m/s and turns by the mouse: WASD
    /// moves, Q and E sink and rise, shift moves faster and dragging with the right mouse button
    /// looks around, as does the pointer while it is locked ([`Window::lock_on_click`]).
    /// A film's camera goes along its path instead.
    pub fn fly(&mut self, window: &mut Window, speed: f32, dt: f32) {
        if let Some(camera) = window.film_camera() {
            *self = camera;
            return;
        }
        let [x, y] = window.take_look();
        self.yaw -= x as f32 * LOOK_SCALE;
        self.pitch = (self.pitch - y as f32 * LOOK_SCALE)
            .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        let r = self.rotation();
        let walk = r * Vec3::NEG_Z * window.axis(KeyCode::KeyW, KeyCode::KeyS)
            + r * Vec3::X * window.axis(KeyCode::KeyD, KeyCode::KeyA)
            + Vec3::Y * window.axis(KeyCode::KeyE, KeyCode::KeyQ);
        let run = window.held(KeyCode::ShiftLeft) || window.held(KeyCode::ShiftRight);
        let speed = if run { speed * RUN_SCALE } else { speed };
        self.position += (walk.normalize_or_zero() * speed * dt).as_dvec3();
    }
}

/// Logs `camera` as a `--view` value and appends it to `{example}-views.txt` beside the
/// executable.
pub fn note_view(example: &str, camera: &Camera) {
    use std::io::Write as _;
    let view = camera.view();
    log::info!("--view {view}");
    let path = std::env::current_exe()
        .expect("executable path")
        .with_file_name(format!("{example}-views.txt"));
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path);
    match file.and_then(|mut f| writeln!(f, "{view}")) {
        Ok(()) => {}
        Err(e) => log::warn!("{}: {e}", path.display()),
    }
}
