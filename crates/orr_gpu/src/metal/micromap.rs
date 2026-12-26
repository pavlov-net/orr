//! Opacity micromaps, which Metal lacks: a micromap keeps its build's states in the caller's memory,
//! CLAS builds name each triangle's in its primitive data, and traces read the state a ray meets
//! (`orr_shaders::abi::METAL_TRACE`).

use bytemuck::{Pod, Zeroable};

use super::Device;
use super::accel::{GROUP, Kernels};
use super::command::CommandList;
use crate::accel::check_as_range;
use crate::{
    Allocation, Error, GpuAddress, Hazards, MicromapDesc, MicromapUsage, RtasSizes, Stages,
};

/// Bytes of a micromap's entry for a triangle; its states follow the entries (`accel.msl`).
const ENTRY: u64 = 8;

/// The arguments of `accel.msl`'s `micromap`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MicromapArgs {
    triangles: u64,
    data: u64,
    out: u64,
    next: u64,
}

/// An opacity micromap in caller memory; CLAS reference it by [`Micromap::address`], and traces of
/// them read it.
pub struct Micromap {
    address: GpuAddress,
}

impl Micromap {
    /// The micromap's device address, which CLAS builds name
    /// ([`ClasBuild::omm_array`](crate::rtas::ClasBuild::omm_array)).
    pub fn address(&self) -> GpuAddress {
        self.address
    }
}

impl Device {
    /// Sizes for building the micromap `d`. Needs [`Caps::omm`](crate::Caps::omm).
    pub fn micromap_sizes(&self, d: &MicromapDesc<'_>) -> RtasSizes {
        assert!(self.shared.caps.omm, "micromaps need Caps::omm");
        let triangle =
            |u: &MicromapUsage| ENTRY + (u64::from(u.format.bits()) << (2 * u.level)).div_ceil(8);
        RtasSizes {
            result_max: (d.usage.iter())
                .map(|u| u64::from(u.count) * triangle(u))
                .sum(),
            scratch: 0,
        }
    }

    /// Creates a micromap of `size` bytes at `offset` (a multiple of 256) in `block`, which
    /// must outlive it. Needs [`Caps::omm`](crate::Caps::omm).
    pub fn create_micromap(
        &self,
        size: u64,
        block: &Allocation<u8>,
        offset: u64,
    ) -> Result<Micromap, Error> {
        if !self.shared.caps.omm {
            return Err(Error::Invalid("micromaps need Caps::omm".into()));
        }
        check_as_range(size, block, offset)?;
        Ok(Micromap {
            address: GpuAddress(block.gpu().address().0 + offset),
        })
    }
}

impl CommandList<'_> {
    /// Builds `d` into `dst`, then makes the micromap visible to CLAS builds.
    pub fn build_micromap(&mut self, d: &MicromapDesc<'_>, dst: &Micromap, scratch: GpuAddress) {
        let _ = scratch;
        self.queue.shared.locate_micromap(d);
        let count: u32 = d.usage.iter().map(|u| u.count).sum();
        let next = self.inline_bytes(bytemuck::bytes_of(&(ENTRY as u32 * count)));
        let state = Kernels::get(&self.queue.shared).micromap.clone();
        // Its inputs come ordered before a build, which this is only on other backends.
        self.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.dispatch_state(
            &state,
            bytemuck::bytes_of(&MicromapArgs {
                triangles: d.triangles.address().0,
                data: d.data.0,
                out: dst.address.0,
                next,
            }),
            [count, 1, 1],
            [GROUP, 1, 1],
        );
        self.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
    }
}
