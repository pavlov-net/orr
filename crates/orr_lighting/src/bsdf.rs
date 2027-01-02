//! The tables `orr_lighting.bsdf` and `orr_lighting.spectrum` read on the GPU.

use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

use crate::openpbr::{LUTS, Lut, LutFormat};
use orr_gpu::{
    self, Device, FIRST_FREE_IMAGE_SLOT, Format, Hazards, LIGHTING_TABLE_SLOT, MemoryKind,
    QueueKind, Stages, Texture, TextureDesc, TextureKind, TextureMemory, TextureRegion,
    TextureUsage, ViewDesc,
};

use crate::Error;

/// Each Rec.2020 channel's share of a D65 white per nm, every 5 nm from 360 to 830 nm
/// (`orr_color::d65_rec2020_density`), which `orr_lighting.spectrum` interpolates. Derived from
/// CIE illuminant D65, under CC BY-SA 4.0: see orr_color's `THIRD_PARTY_LICENSES.md`.
static SPECTRAL: Lut = Lut {
    id: crate::shaders::tables::SPECTRAL_TABLE,
    name: "spectral",
    extent: [(SPECTRAL_BYTES.len() / 16) as u32, 1, 1],
    format: LutFormat::Rgba32Float,
    bytes: SPECTRAL_BYTES,
};
const SPECTRAL_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spectral.bin"));

/// How long to wait for the GPU before giving up on the tables.
const WAIT: Duration = Duration::from_secs(60);

/// [`LUTS`] and the spectral table as textures with sampled views in the reserved heap slots from
/// [`LIGHTING_TABLE_SLOT`], the layout `orr_lighting.tables` reads, and where specialization
/// constant `lighting_table_slot` (104) points by default. Keep a set alive while
/// kernels that import `orr_lighting.bsdf` run. Every set on a device shares one upload, freed once
/// everything submitted before the last set's drop has completed.
#[derive(Clone)]
pub struct BsdfTables {
    _live: Arc<Live>,
}

/// One device's tables.
struct Live {
    device: Device,
    _textures: Vec<Texture>,
}

/// The tables of each device that has a set.
static LIVE: Mutex<Vec<Weak<Live>>> = Mutex::new(Vec::new());

impl BsdfTables {
    /// The device's tables, uploaded on the first call and when the last set has been dropped.
    /// Kernels may read them when this returns. An upload submits to the render queue, so call
    /// this on its owner thread, and blocks until all submitted work on the device has
    /// completed; other calls wait for it.
    pub fn new(device: &Device) -> Result<Self, Error> {
        // The list of weak references stays valid if an upload panicked.
        let mut live = LIVE.lock().unwrap_or_else(PoisonError::into_inner);
        live.retain(|l| l.strong_count() > 0);
        if let Some(l) = live
            .iter()
            .filter_map(Weak::upgrade)
            .find(|l| l.device == *device)
        {
            return Ok(Self { _live: l });
        }
        let l = Arc::new(Live {
            device: device.clone(),
            _textures: upload(device)?,
        });
        live.push(Arc::downgrade(&l));
        Ok(Self { _live: l })
    }
}

/// Uploads the tables and writes the reserved slots. Work from an earlier set may still read the
/// slots, so this first waits for everything submitted.
fn upload(device: &Device) -> Result<Vec<Texture>, Error> {
    if device.image_slots() < FIRST_FREE_IMAGE_SLOT {
        return Err(orr_gpu::Error::HeapFull("image").into());
    }
    device.wait_submitted(WAIT)?;
    let queue = device.queue(QueueKind::Render).expect("render queue");
    let mut list = queue.command_list()?;
    list.label("bsdf tables");
    let tables = || LUTS.iter().chain([&SPECTRAL]);
    let total: usize = tables().map(|l| l.bytes.len()).sum();
    let mut staging = device.gpu_malloc::<u8>(MemoryKind::Upload, total as u64, "bsdf tables")?;
    let base = staging.gpu();
    let mapped = staging.as_mut_slice().expect("upload memory is mapped");
    let mut textures = Vec::new();
    let mut offset = 0;
    for lut in tables() {
        let [w, h, d] = lut.extent;
        let desc = TextureDesc {
            kind: if d > 1 {
                TextureKind::D3
            } else {
                TextureKind::D2
            },
            format: match lut.format {
                LutFormat::R16Unorm => Format::R16Unorm,
                LutFormat::Rgba32Float => Format::Rgba32Float,
            },
            extent: [w, h, d],
            mips: 1,
            layers: 1,
            usage: TextureUsage::SAMPLED,
        };
        let texture = device.create_texture(&desc, TextureMemory::Dedicated, lut.name)?;
        mapped[offset..offset + lut.bytes.len()].copy_from_slice(lut.bytes);
        list.discard(&texture);
        list.copy_to_texture(
            &texture,
            &TextureRegion::whole_mip(&desc, 0),
            base.offset(offset as u64),
        );
        device.write_reserved(LIGHTING_TABLE_SLOT + lut.id, &texture, &ViewDesc::default());
        offset += lut.bytes.len();
        textures.push(texture);
    }
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    let point = queue.submit(vec![list], &[])?;
    queue.wait(point, WAIT)?;
    Ok(textures)
}

#[cfg(test)]
mod tests {
    use super::{LIGHTING_TABLE_SLOT, LUTS, SPECTRAL};
    use crate::shaders::path::plain;
    use orr_gpu::LIGHTING_TABLE_SLOTS;

    #[test]
    fn kernels_default_to_the_reserved_table_slot() {
        assert_eq!(
            plain::Spec::default().lighting_table_slot,
            LIGHTING_TABLE_SLOT
        );
    }

    #[test]
    fn tables_fill_the_reserved_slots() {
        let ids: Vec<u32> = LUTS.iter().chain([&SPECTRAL]).map(|l| l.id).collect();
        assert_eq!(ids, (0..LIGHTING_TABLE_SLOTS).collect::<Vec<_>>());
    }
}
