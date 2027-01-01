//! What cooked shapes do where they touch: friction and restitution by material, and the shapes
//! that pass through each other.

use std::sync::Arc;

use jolt::{
    BodyId, Contact, ContactCandidate, ContactListener, ContactSettings, ContactValidation,
    RemovedContact, ShapePart, World,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::asset::{PhysicsAsset, Piece};
use crate::soft::SoftBodies;
use crate::soft_touches;
use crate::touches::{Bodies, Touches, Velocities};

/// Surfaces that slide past each other slower than this, in m/s, are at rest. Jolt lets bodies fall
/// asleep below the same speed.
const AT_REST: f32 = 0.03;

/// How a cooked material rubs and bounces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Surface {
    pub static_friction: f32,
    pub dynamic_friction: f32,
    pub restitution: f32,
}

impl Surface {
    fn sticks(self) -> bool {
        self.static_friction != self.dynamic_friction
    }
}

/// The surfaces of a body, and what Jolt gets to know of them. Soft bodies, characters and wheels
/// use Jolt's friction as it is, and [`Contacts`] corrects that of other contacts.
pub(crate) struct Skin {
    /// The most of any surface.
    pub friction: f32,
    /// The least of any surface.
    pub restitution: f32,
    /// Some surface holds better at rest.
    sticks: bool,
    /// The only surface, or that of shapes without a material.
    plain: Surface,
    /// Has the others by material. None if there is only one.
    asset: Option<Arc<PhysicsAsset>>,
}

impl Skin {
    /// For a body of `piece`, with `plain` for its shapes without a material.
    pub(crate) fn new(asset: &Arc<PhysicsAsset>, piece: &Piece, plain: Surface) -> Self {
        let mut surfaces = asset
            .surfaces(piece)
            .map(|surface| surface.unwrap_or(plain));
        let first = surfaces.next().unwrap_or(plain);
        let mut skin = Self {
            friction: first.static_friction.max(first.dynamic_friction),
            restitution: first.restitution,
            sticks: first.sticks(),
            plain: first,
            asset: None,
        };
        for next in surfaces.filter(|&next| next != first) {
            let friction = next.static_friction.max(next.dynamic_friction);
            skin.friction = skin.friction.max(friction);
            skin.restitution = skin.restitution.min(next.restitution);
            skin.sticks |= next.sticks();
            skin.plain = plain;
            skin.asset = Some(Arc::clone(asset));
        }
        skin
    }

    /// All of its surfaces are the same.
    pub(crate) fn uniform(&self) -> bool {
        self.asset.is_none()
    }

    fn surface(&self, material: Option<u32>) -> Surface {
        let of_material = self
            .asset
            .as_ref()
            .and_then(|asset| asset.surface(material));
        of_material.unwrap_or(self.plain)
    }
}

/// A body with shapes that pass through others.
#[derive(Clone)]
pub(crate) struct Passing {
    pub asset: Arc<PhysicsAsset>,
    pub piece: u32,
    /// Which copy of the asset it is part of.
    pub assembly: u32,
}

impl Passing {
    fn shape(&self, part: Option<u32>) -> u32 {
        self.asset.pieces[self.piece as usize].parts[part.unwrap_or(0) as usize]
    }
}

/// What passes through what.
#[derive(Clone, Default)]
struct Passes {
    bodies: FxHashMap<u32, Passing>,
    /// Pairs of a soft body and another one, the lower bits first.
    soft: FxHashSet<[u32; 2]>,
}

/// The tables hold bodies by [`BodyId::bits`].
#[derive(Default)]
pub(crate) struct Contacts {
    skins: FxHashMap<u32, Skin>,
    /// The number of skins with a surface that sticks.
    sticky: usize,
    /// What the cooked bodies are made of.
    pub(crate) assets: FxHashMap<u32, Arc<PhysicsAsset>>,
    /// When the step began, if a surface sticks or there are `touches`.
    velocities: Velocities,
    /// None if nobody wants them.
    pub(crate) touches: Option<Touches>,
    /// The world's shape filter holds the one of the last step.
    passing: Arc<Passes>,
    /// The filter doesn't have the latest `passing` yet.
    changed: bool,
}

impl Contacts {
    /// Collects what touches if `touches` is set.
    pub(crate) fn new(touches: bool) -> Self {
        Self {
            touches: touches.then(Touches::default),
            ..Self::default()
        }
    }

    /// Adds `body`, which is of `asset`. Its surfaces decide on its contacts if Jolt's friction and
    /// restitution can't describe them.
    pub(crate) fn add(&mut self, body: &BodyId, asset: &Arc<PhysicsAsset>, skin: Skin) {
        self.assets.insert(body.bits(), Arc::clone(asset));
        if skin.sticks || !skin.uniform() {
            self.sticky += usize::from(skin.sticks);
            self.skins.insert(body.bits(), skin);
        }
    }

    /// Has `passing` decide which shapes of `body` pass through others.
    pub(crate) fn add_passing(&mut self, body: &BodyId, passing: Passing) {
        let passes = Arc::make_mut(&mut self.passing);
        passes.bodies.insert(body.bits(), passing);
        self.changed = true;
    }

    /// Has `soft_body` pass through each of `bodies`.
    pub(crate) fn add_passed<'a>(
        &mut self,
        soft_body: &BodyId,
        bodies: impl IntoIterator<Item = &'a BodyId>,
    ) {
        let bodies = bodies.into_iter().map(BodyId::bits);
        let pairs = bodies.map(|body| pair(soft_body.bits(), body));
        Arc::make_mut(&mut self.passing).soft.extend(pairs);
        self.changed = true;
    }

    pub(crate) fn remove(&mut self, body: &BodyId) {
        if let Some(skin) = self.skins.remove(&body.bits()) {
            self.sticky -= usize::from(skin.sticks);
        }
        let bits = body.bits();
        self.assets.remove(&bits);
        let soft = self.passing.soft.iter().any(|pair| pair.contains(&bits));
        if soft || self.passing.bodies.contains_key(&bits) {
            let passes = Arc::make_mut(&mut self.passing);
            passes.bodies.remove(&bits);
            passes.soft.retain(|pair| !pair.contains(&bits));
            self.changed = true;
        }
    }

    /// Steps `world` once, with the contacts reported to `app`.
    pub(crate) fn step(
        &mut self,
        world: &mut World,
        soft_bodies: &SoftBodies,
        seconds: f32,
        app: Option<&dyn ContactListener>,
    ) -> Result<(), jolt::Error> {
        if self.changed {
            let passing = Arc::clone(&self.passing);
            world.update_shape_filter(move |a, b| collide(&passing, a, b));
            self.changed = false;
        }
        if self.skins.is_empty() && self.touches.is_none() {
            return match app {
                Some(app) => world.step_with_contacts(seconds, 1, app),
                None => world.step(seconds),
            };
        }
        if self.sticky > 0 || self.touches.is_some() {
            self.velocities.read_rigid(world);
        }
        if self.touches.is_some() {
            self.velocities.read_soft(world, soft_bodies);
        }
        let listener = Listener {
            contacts: self,
            app,
            bodies: Bodies::of(world),
        };
        let step = |world: &mut World| world.step_with_contacts(seconds, 1, &listener);
        if self.touches.is_none() {
            return step(world);
        }
        let (stepped, soft) = soft_touches::watch(world, &self.velocities, seconds, step);
        if let Some(touches) = &mut self.touches {
            touches.add_contacts(world, &self.velocities, &soft_touches::before(&soft));
            touches.add_soft(world, soft, seconds);
        }
        stepped
    }

    /// Runs `step`, which steps the clothes of `world` after everything else.
    pub(crate) fn step_worn(
        &mut self,
        world: &mut World,
        seconds: f32,
        step: impl FnOnce(&mut World),
    ) {
        let Some(touches) = &mut self.touches else {
            return step(world);
        };
        let ((), soft) = soft_touches::watch(world, &self.velocities, seconds, step);
        touches.add_soft(world, soft, seconds);
        touches.end_step();
    }

    /// The surfaces that touch slide past each other.
    fn slides(&self, contact: &Contact<'_>) -> bool {
        self.velocities.touch(contact).slide.length_squared() > AT_REST * AT_REST
    }

    fn rub(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
        let skins = [contact.body1, contact.body2].map(|body| self.skins.get(&body));
        if skins.iter().all(Option::is_none) {
            return;
        }
        let materials = match skins.iter().flatten().all(|skin| skin.uniform()) {
            true => [None; 2],
            false => contact.materials(),
        };
        let mut friction = settings.friction();
        let mut restitution = settings.restitution();
        let mut slides = None;
        for (skin, material) in skins.into_iter().zip(materials) {
            let Some(skin) = skin else { continue };
            let surface = skin.surface(material);
            let slides = !surface.sticks() || *slides.get_or_insert_with(|| self.slides(contact));
            let held = match slides {
                true => surface.dynamic_friction,
                false => surface.static_friction,
            };
            // Jolt combines the friction of two bodies as the square root of their product, and
            // takes the higher restitution.
            if skin.friction > 0.0 {
                friction *= (held / skin.friction).sqrt();
            }
            restitution = restitution.max(surface.restitution);
        }
        let set = settings.set_friction(friction);
        let set = set.and_then(|()| settings.set_restitution(restitution));
        set.expect("cooked materials have finite values");
    }
}

/// Jolt has them in either order.
fn pair(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

/// Whether two shapes collide, by the collision groups and pairs of the source and by what soft
/// bodies pass through.
fn collide(passes: &Passes, a: ShapePart, b: ShapePart) -> bool {
    if passes.soft.contains(&pair(a.body, b.body)) {
        return false;
    }
    let bodies = &passes.bodies;
    let (Some(x), Some(y)) = (bodies.get(&a.body), bodies.get(&b.body)) else {
        return true;
    };
    let [a, b] = [x.shape(a.part), y.shape(b.part)];
    if x.assembly == y.assembly && x.asset.shapes_apart.binary_search(&[a, b]).is_ok() {
        return false;
    }
    let filter = |of: &Passing, shape: u32| of.asset.info().shapes[shape as usize].filter;
    x.asset.filters != y.asset.filters || x.asset.info().filters_collide(filter(x, a), filter(y, b))
}

struct Listener<'a> {
    contacts: &'a Contacts,
    app: Option<&'a dyn ContactListener>,
    bodies: Bodies,
}

impl Listener<'_> {
    fn find(&self, contact: &Contact<'_>, settings: &ContactSettings<'_>) {
        if let Some(touches) = &self.contacts.touches
            && !settings.is_sensor()
        {
            touches.find(contact, &self.contacts.velocities, &self.bodies);
        }
    }
}

impl ContactListener for Listener<'_> {
    fn validate(&self, candidate: &ContactCandidate) -> ContactValidation {
        let app = self.app.map(|app| app.validate(candidate));
        app.unwrap_or(ContactValidation::AcceptPair)
    }

    fn validates(&self) -> bool {
        self.app.is_some_and(ContactListener::validates)
    }

    fn added(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
        self.contacts.rub(contact, settings);
        if let Some(app) = self.app {
            app.added(contact, settings);
        }
        self.find(contact, settings);
    }

    fn persisted(&self, contact: &Contact<'_>, settings: &mut ContactSettings<'_>) {
        self.contacts.rub(contact, settings);
        if let Some(app) = self.app {
            app.persisted(contact, settings);
        }
        self.find(contact, settings);
    }

    fn removed(&self, contact: RemovedContact) {
        if let Some(app) = self.app {
            app.removed(contact);
        }
    }
}
