//! Listeners: making them, tracing what they hear in a frame, and reading it back.

use orr_gpu::{Hazards, MemoryKind, SpecData, Stages};

use super::{Frame, Scenes, insert, wait_for};
use crate::loading::failure;
use crate::shaders::sound::{
    CONNECTIONS, MODULE, PATHS, SOURCE_VALUES, STEPS, SoundHeardGpu, SoundRoot, SoundWay,
};
use crate::sound::{
    Heard, Listener, ListenerDesc, ListenerId, SoundKernels, room_air, sound_values,
};
use crate::{Error, Result};

impl Scenes {
    /// A listener for [`Frame::listen`].
    pub fn create_listener(&mut self) -> Result<ListenerId> {
        if self.core.sound.is_none() {
            let values = sound_values();
            let mut table = self.device.gpu_malloc(
                MemoryKind::Upload,
                values.len() as u64,
                "sound materials",
            )?;
            table
                .as_mut_slice()
                .expect("upload memory")
                .copy_from_slice(&values);
            let mut make = |entry| self.compute_pipeline(&MODULE, entry, SpecData::default());
            self.core.sound = Some(SoundKernels {
                clear: make("clear")?,
                direct: make("direct")?,
                walk: make("walk")?,
                connect: make("connect")?,
                bend: make("bend")?,
                resolve: make("resolve")?,
                values: table,
                air: room_air(),
            });
        }
        let listener = Listener::new(&self.device)?;
        Ok(ListenerId(insert(&mut self.core.listeners, listener)))
    }

    /// Destroys listener `id`; its id may be handed out again. Does nothing for an id that does not
    /// exist.
    pub fn destroy_listener(&mut self, id: ListenerId) {
        if let Some(listener) = self.core.listeners.get_mut(id.0 as usize) {
            *listener = None;
        }
    }

    /// What listener `id` hears, from the newest frame that had completed when the last one began;
    /// `None` before the first.
    pub fn heard(&self, id: ListenerId) -> Option<Heard<'_>> {
        self.core.listeners.get(id.0 as usize)?.as_ref()?.heard()
    }

    /// As [`Self::heard`], from the last frame that traced for it, which this waits for. That takes
    /// most of a frame, so it is for films, whose sounds start with the picture however long it
    /// renders.
    pub fn wait_heard(&mut self, id: ListenerId) -> Result<Option<Heard<'_>>> {
        let core = &mut self.core;
        if let Some(Some(listener)) = core.listeners.get_mut(id.0 as usize)
            && let Some(frame) = listener.pending()
            && let Some(f) = core.in_flight.iter().find(|f| f.id == frame)
        {
            wait_for(&self.device, *f.points.last().expect("a frame submits"))?;
            // `Self::begin_frame` tells of one that did not run whole.
            if failure(&self.device, &f.points).is_none() {
                listener.completed(frame);
            }
        }
        Ok(self.heard(id))
    }
}

impl Frame<'_> {
    /// What listener `id` hears, as [`Scenes::heard`] gives it.
    pub fn heard(&self, id: ListenerId) -> Option<Heard<'_>> {
        self.core.listeners.get(id.0 as usize)?.as_ref()?.heard()
    }

    /// Traces how `desc`'s scene carries sound from its sources to listener `id`, once a frame,
    /// through the scene's ray tracing geometry as its materials say what it is made of
    /// ([`orr_pack::material::Material::sound`]). Echoes build up over the first frames and follow
    /// what moves within a fraction of a second. They start over after a frame that does not call this:
    /// do so while nothing sounds too, with no sources. Not every one traces
    /// where more than 90 come in a second. A listener far from every view
    /// needs a focus ([`Self::add_focus`]) for the scene to hold detail around it. It applies this
    /// frame's writes: where you call [`Self::update_scenes`] yourself, do so before.
    ///
    /// # Panics
    ///
    /// Panics if `id` already listened in this frame.
    pub fn listen(&mut self, id: ListenerId, desc: &ListenerDesc<'_>) -> Result<()> {
        self.ensure_updated()?;
        if !self.listed.contains(&desc.scene) {
            return Err(Error::NotListed(desc.scene));
        }
        let heard = self.trace_sound(id, desc);
        if heard.is_err()
            && let Some(Some(listener)) = self.core.listeners.get_mut(id.0 as usize)
        {
            listener.lost(self.id);
        }
        heard
    }

    fn trace_sound(&mut self, id: ListenerId, desc: &ListenerDesc<'_>) -> Result<()> {
        let (frame, seconds) = (self.id, self.time.delta);
        let core = &mut *self.core;
        let (scene, origin) = {
            let scene = core.scene(desc.scene)?;
            let cell = scene.cpu.lock().unwrap().origin_cell;
            let origin = crate::world::render_origin(cell, core.cell_log2);
            (scene.tables.root.gpu(), origin)
        };
        let listener = (core.listeners.get_mut(id.0 as usize))
            .and_then(Option::as_mut)
            .ok_or(Error::UnknownListener(id))?;
        let count = desc.sources.len() as u32;
        let before_growth = listener.reserve(self.device, count)?;
        let Some(turn) = listener.turn(frame, seconds, desc, origin) else {
            return Ok(());
        };
        let heard = listener.readback(self.device, frame, desc.sources, &turn)?;
        let kernels = core.sound.as_ref().expect("made with the listener");
        let window = &core.windows[core.window];
        let [a, b] = &listener.vertices;
        let (now, before) = if turn.times.is_multiple_of(2) {
            (a, b)
        } else {
            (b, a)
        };
        let root = SoundRoot {
            scene,
            sources: window.put_slice(self.device, &turn.sources)?,
            values: kernels.values.gpu(),
            vertices: now.gpu(),
            before: before.gpu(),
            bins: listener.room.bins.gpu(),
            kept: listener.room.kept.gpu(),
            ways: listener.room.ways.gpu(),
            found: listener.room.found.gpu(),
            listener: (desc.position - origin)
                .as_vec3()
                .extend(desc.radius)
                .to_array(),
            shift: turn.shift,
            air: kernels.air,
            source_count: count,
            blocks: turn.blocks,
            seed: frame as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let root = window.put_root(self.device, &root)?;
        let run = |p| self.pipelines.get(p);
        let list = self.list.as_mut().expect("frame list");
        list.begin_pass("sound", false);
        if let Some(old) = before_growth {
            list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
            let kept = old.kept.len() * size_of::<SoundHeardGpu>() as u64;
            list.copy(listener.room.kept.gpu().cast(), old.kept.gpu().cast(), kept);
            let ways = old.ways.len() * size_of::<SoundWay>() as u64;
            list.copy(listener.room.ways.gpu().cast(), old.ways.gpu().cast(), ways);
        }
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(run(kernels.walk), root, [PATHS.div_ceil(64), 1, 1]);
        if count > 0 {
            let values = SOURCE_VALUES.div_ceil(64);
            list.dispatch(run(kernels.clear), root, [values, count, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(run(kernels.direct), root, [1, count.div_ceil(4), 1]);
            let bounces = (PATHS * STEPS).div_ceil(64);
            let connections = count.min(CONNECTIONS);
            list.dispatch(run(kernels.connect), root, [bounces, connections, 1]);
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            list.dispatch(run(kernels.bend), root, [count, 1, 1]);
            list.dispatch(run(kernels.resolve), root, [3, count, 1]);
            list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
            // Shaders write readback memory slowly.
            let slots = turn.sources.iter().map(|s| s.slot + 1).max().unwrap_or(0);
            let bytes = u64::from(slots) * size_of::<SoundHeardGpu>() as u64;
            list.copy(heard.cast(), listener.room.kept.gpu().cast(), bytes);
            list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        }
        list.end_pass();
        Ok(())
    }
}
