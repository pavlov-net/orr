//! Clip class: a skeleton's local joint transforms sampled at a fixed rate.
//!
//! - Blob 0 (mount): a [`ClipHeader`], a [`Span`] of the clip's events by byte offset and count,
//!   and per event 12 B: its time (f32) and the [`Span`] of its UTF-8 name in the blob.
//! - Blob 1: $\mathit{frame\_count} \times \mathit{joint\_count}$ [`Trs`] records, frame-major:
//!   joint `j` at frame `f` is record $f \times \mathit{joint\_count} + j$, thirteen f32 (rotation
//!   xyzw, translation, scale, shear) that a consumer kernel reads in place. Joints follow the
//!   skeleton's order; joints the source does not animate hold their rest transform.
//!
//! Frame `f` is the pose `f / sample_rate` seconds after the clip starts, and the last frame is its
//! end, so a looping clip wraps from [`duration`](ClipHeader::duration) to 0. Consecutive frames of
//! a joint hold rotations with a non-negative dot product. [`Clip::sample`] is the reference
//! sampler, for GPU samplers too.
//!
//! A [`ClipEvent`] names a moment of the clip, such as a foot touching the ground.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::blob::{append, put_table, read, table, text};
use crate::skeleton::Trs;
use crate::{AssetId, Error, Result, Span};

/// The clip class's format version, the [`Entry::schema`](crate::Entry::schema) of its entries.
pub const SCHEMA: u16 = 2;

/// The start of blob 0, 32 B.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct ClipHeader {
    /// The skeleton the clip poses.
    pub skeleton: AssetId,
    /// The skeleton's joint count.
    pub joint_count: u32,
    /// At least 1; a one-frame clip is a fixed pose.
    pub frame_count: u32,
    /// Frames per second.
    pub sample_rate: f32,
    /// Seconds: `(frame_count - 1) / sample_rate`.
    pub duration: f32,
}

/// A named moment of a clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEvent {
    /// Seconds into the clip, from 0 to its [`duration`](ClipHeader::duration).
    pub time: f32,
    /// What happens then. Several events of a clip may share a name.
    pub name: Arc<str>,
}

/// An event as blob 0 stores it.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EventRecord {
    time: f32,
    name: Span,
}

/// A decoded clip: the header, its samples and its events.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    /// The header.
    pub header: ClipHeader,
    /// Blob 1's samples, frame-major.
    pub samples: Vec<Trs>,
    /// In order of time.
    pub events: Vec<ClipEvent>,
}

/// The header and the events of blob 0.
pub fn parse_head(head: &[u8]) -> Result<(ClipHeader, Vec<ClipEvent>)> {
    let header: ClipHeader = read(head, 0).ok_or(Error::Malformed("clip header"))?;
    let events = read(head, size_of::<ClipHeader>()).ok_or(Error::Malformed("clip events"))?;
    let events = table::<EventRecord>(head, events)?
        .into_iter()
        .map(|e| {
            let name = text(head, e.name).ok_or(Error::Malformed("clip event name"))?;
            Ok(ClipEvent {
                time: e.time,
                name: name.into(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let inside = |e: &ClipEvent| (0.0..=header.duration).contains(&e.time);
    if !events.iter().all(inside) || !events.is_sorted_by(|a, b| a.time <= b.time) {
        return Err(Error::Malformed("clip event times"));
    }
    Ok((header, events))
}

impl Clip {
    /// From blob 0 and blob 1.
    pub fn parse(head: &[u8], samples: &[u8]) -> Result<Self> {
        let (header, events) = parse_head(head)?;
        let n = header.frame_count as usize * header.joint_count as usize;
        if header.frame_count == 0
            || !header.sample_rate.is_finite()
            || header.sample_rate <= 0.0
            || samples.len() != n * size_of::<Trs>()
        {
            return Err(Error::Malformed("clip samples"));
        }
        Ok(Self {
            header,
            samples: samples
                .as_chunks::<{ size_of::<Trs>() }>()
                .0
                .iter()
                .map(|&b| bytemuck::cast(b))
                .collect(),
            events,
        })
    }

    /// Blob 0 and blob 1.
    pub fn to_bytes(&self) -> (Vec<u8>, Vec<u8>) {
        let span_at = size_of::<ClipHeader>();
        let mut head = bytemuck::bytes_of(&self.header).to_vec();
        head.resize(span_at + size_of::<Span>(), 0);
        let record = |e: &ClipEvent| EventRecord {
            time: e.time,
            name: append(&mut head, e.name.bytes()),
        };
        let records: Vec<EventRecord> = self.events.iter().map(record).collect();
        let events = put_table(&mut head, &records);
        head[span_at..][..size_of::<Span>()].copy_from_slice(bytemuck::bytes_of(&events));
        (head, bytemuck::cast_slice(&self.samples).to_vec())
    }

    /// The joints' local transforms at frame `f`.
    fn frame(&self, f: u32) -> &[Trs] {
        let n = self.header.joint_count as usize;
        &self.samples[f as usize * n..][..n]
    }

    /// Local transforms of every joint at `t` seconds, clamped to the clip: the two
    /// neighboring frames interpolated by [`Trs::interpolate`].
    pub fn sample(&self, t: f32, out: &mut [Trs]) {
        let h = &self.header;
        assert!(out.len() >= h.joint_count as usize, "one output per joint");
        if h.frame_count == 1 {
            out[..h.joint_count as usize].copy_from_slice(self.frame(0));
            return;
        }
        let x = (t * h.sample_rate).clamp(0.0, (h.frame_count - 1) as f32);
        let f = (x as u32).min(h.frame_count - 2);
        let u = x - f as f32;
        let (a, b) = (self.frame(f), self.frame(f + 1));
        for (o, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
            *o = a.interpolate(b, u);
        }
    }
}
