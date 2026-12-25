//! Subsurface walk settings and the subsurface table on the GPU.

use orr_gpu::{Allocation, Device, GpuPtr, MemoryKind};

use crate::Error;
use crate::shaders::types::SubsurfaceTableGpu;
use crate::subsurface_albedo_table as colors;
use crate::subsurface_table as table;

// The two tables share their anisotropy and IOR axes' ends.
const _: () =
    assert!(colors::G_MAX == table::G_MAX && colors::IOR_SHARE_MAX == table::IOR_SHARE_MAX);

/// Which subsurface vertices of a path walk; the others shade their subsurface share as
/// diffuse reflection in the subsurface color.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SubsurfaceDepth {
    /// Every one.
    #[default]
    Every,
    /// The first subsurface vertex of each path. It saves the later walks, but light that reaches
    /// a path through a second subsurface body, such as a neighbor of the one it left, comes out
    /// too dark where that body is thin beside how far light spreads in it.
    FirstEvent,
    /// A path's first vertex alone.
    PrimaryOnly,
}

/// The subsurface tables on the GPU, which every walk reads through the path kernels' root,
/// `PathRoot.subsurface_table`: what a walk stopped at its step cap would yet carry out of a half
/// space, by the IOR of its surface, anisotropy, albedo, depth and the direction it reached its
/// last scatter along, with each IOR's diffusion extrapolation distance; and the
/// single-scattering albedo that carries a subsurface color out, by color, anisotropy, specular
/// roughness and IOR.
#[doc(hidden)]
pub struct SubsurfaceTable {
    header: Allocation<SubsurfaceTableGpu>,
    _values: Allocation<f32>,
    _color_values: Allocation<f32>,
}

impl SubsurfaceTable {
    /// Uploads the table.
    pub fn new(device: &Device) -> Result<Self, Error> {
        // The extrapolation distances follow the shares, as `SubsurfaceTableGpu` says.
        let mut values = device.gpu_malloc::<f32>(
            MemoryKind::Upload,
            (table::VALUES.len() + table::EXTRAPOLATIONS.len()) as u64,
            "subsurface table",
        )?;
        let (shares, extrapolations) = values
            .as_mut_slice()
            .expect("upload memory is mapped")
            .split_at_mut(table::VALUES.len());
        shares.copy_from_slice(&table::VALUES);
        extrapolations.copy_from_slice(&table::EXTRAPOLATIONS);
        let mut color_values = device.gpu_malloc::<f32>(
            MemoryKind::Upload,
            colors::VALUES.len() as u64,
            "subsurface color table",
        )?;
        color_values
            .as_mut_slice()
            .expect("upload memory is mapped")
            .copy_from_slice(&colors::VALUES);
        let mut header = device.gpu_malloc::<SubsurfaceTableGpu>(
            MemoryKind::Upload,
            1,
            "subsurface table header",
        )?;
        header.as_mut_slice().expect("upload memory is mapped")[0] = SubsurfaceTableGpu {
            values: values.gpu(),
            iors: table::IORS,
            ior_share_max: table::IOR_SHARE_MAX,
            anisotropies: table::ANISOTROPIES,
            g_max: table::G_MAX,
            albedos: table::ALBEDOS,
            depths: table::DEPTHS,
            cosines: table::COSINES,
            _pad0: 0,
            color_values: color_values.gpu(),
            colors: colors::COLORS,
            color_anisotropies: colors::ANISOTROPIES,
            roughnesses: colors::ROUGHNESSES,
            color_iors: colors::IORS,
        };
        Ok(Self {
            header,
            _values: values,
            _color_values: color_values,
        })
    }

    /// The table's header, for the path kernels' `PathRoot.subsurface_table`.
    pub fn gpu(&self) -> GpuPtr<SubsurfaceTableGpu> {
        self.header.gpu()
    }
}

/// The entry below `x` clamped to [0, n - 1], and the fraction past it.
fn lerp_index(x: f32, n: u32) -> (usize, f32) {
    let c = x.clamp(0.0, (n - 1) as f32);
    let i = (c as u32).min(n - 2);
    (i as usize, c - i as f32)
}

/// The single-scattering albedo for which a walk entered from straight above through a surface
/// of specular `roughness` and `ior` against the outside's carries per-channel `color` back out
/// of a semi-infinite medium of anisotropy `g`, as `subsurface_albedo` in `subsurface.slang`
/// gives it: for CPU references of the walk.
#[doc(hidden)]
pub fn subsurface_albedo(color: [f32; 3], g: f32, roughness: f32, ior: f32) -> [f32; 3] {
    let at = |e: usize, k: usize, j: usize, i: usize| {
        let row = (e * colors::ROUGHNESSES as usize + k) * colors::ANISOTROPIES as usize + j;
        colors::VALUES[row * colors::COLORS as usize + i]
    };
    let (e, fe) = lerp_index(
        (1.0 - 1.0 / (ior * ior)).max(0.0) / colors::IOR_SHARE_MAX * (colors::IORS - 1) as f32,
        colors::IORS,
    );
    let (k, fk) = lerp_index(
        roughness * (colors::ROUGHNESSES - 1) as f32,
        colors::ROUGHNESSES,
    );
    let x_max = colors::G_MAX.atanh();
    let x = g.clamp(-colors::G_MAX, colors::G_MAX).atanh();
    let (j, fj) = lerp_index(
        (x + x_max) / (2.0 * x_max) * (colors::ANISOTROPIES - 1) as f32,
        colors::ANISOTROPIES,
    );
    color.map(|c| {
        let (i, fi) = lerp_index(c * (colors::COLORS - 1) as f32, colors::COLORS);
        let mut s = 0.0;
        for (de, we) in [(0, 1.0 - fe), (1, fe)] {
            for (dk, wk) in [(0, 1.0 - fk), (1, fk)] {
                for (dj, wj) in [(0, 1.0 - fj), (1, fj)] {
                    for (di, wi) in [(0, 1.0 - fi), (1, fi)] {
                        s += we * wk * wj * wi * at(e + de, k + dk, j + dj, i + di);
                    }
                }
            }
        }
        (1.0 - s * s) / (1.0 - g * s * s)
    })
}
