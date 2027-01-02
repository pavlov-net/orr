use crate::{
    Allocation, Device, Error, FIRST_FREE_IMAGE_SLOT, Format, StorageImageIndex, Texture,
    TextureIndex,
};

/// The shape of a texture.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TextureKind {
    /// 2D, or a 2D array when [`TextureDesc::layers`] > 1.
    D2,
    /// 3D.
    D3,
    /// Cube faces as layers; [`TextureDesc::layers`] is a multiple of 6.
    Cube,
}

bitflags::bitflags! {
    /// How a texture is used. Copies to and from it are always allowed.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct TextureUsage: u32 {
        /// Sampled views ([`crate::TextureIndex`]).
        const SAMPLED = 1 << 0;
        /// Storage views ([`crate::StorageImageIndex`]).
        const STORAGE = 1 << 1;
        /// Color target of a mesh pipeline: rendering writes mip 0, layer 0. Not for 3D
        /// textures.
        const COLOR = 1 << 2;
        /// Depth target of a mesh pipeline, like [`Self::COLOR`].
        const DEPTH = 1 << 3;
        /// Written and read by the host ([`crate::Device::host_copy_to_texture`]) with no
        /// command list. Needs [`Caps::host_image_copy`](crate::Caps::host_image_copy); the
        /// texture takes [`MemoryKind::Upload`](crate::MemoryKind::Upload) memory and cannot be
        /// sparse.
        const HOST_COPY = 1 << 4;
    }
}

/// A texture's shape, format and usage.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureDesc {
    /// The shape.
    pub kind: TextureKind,
    /// The texel format.
    pub format: Format,
    /// Width, height, depth in texels of mip 0; depth is 1 unless [`Self::kind`] is
    /// [`TextureKind::D3`].
    pub extent: [u32; 3],
    /// Mip levels, at least 1; each halves the one before, rounding down, to at least 1.
    pub mips: u32,
    /// Array layers, at least 1; 1 for [`TextureKind::D3`].
    pub layers: u32,
    /// How the texture is used.
    pub usage: TextureUsage,
}

impl TextureDesc {
    /// A single-mip 2D texture.
    pub fn d2(format: Format, width: u32, height: u32, usage: TextureUsage) -> Self {
        Self {
            kind: TextureKind::D2,
            format,
            extent: [width, height, 1],
            mips: 1,
            layers: 1,
            usage,
        }
    }
}

/// The shape of a heap view.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ViewKind {
    /// One layer of a 2D texture or 2D array.
    D2,
    /// Layers of a 2D texture or 2D array.
    D2Array,
    /// A 3D texture.
    D3,
    /// Six layers of a cube texture.
    Cube,
    /// Layers of a cube texture, a multiple of 6.
    CubeArray,
}

/// The part of a texture a heap view covers. The default covers every mip and layer with
/// the texture's natural kind.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ViewDesc {
    /// `None`: 2D or 2D array by layer count, 3D, cube or cube array.
    pub kind: Option<ViewKind>,
    /// The first mip the view sees.
    pub base_mip: u32,
    /// 0: every mip from [`Self::base_mip`].
    pub mips: u32,
    /// The first layer the view sees.
    pub base_layer: u32,
    /// 0: every layer from [`Self::base_layer`].
    pub layers: u32,
}

/// A box of texels in one mip of a range of layers. Buffer data for it is tightly packed:
/// rows of whole blocks, then slices, then layers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureRegion {
    /// The mip.
    pub mip: u32,
    /// The first layer.
    pub base_layer: u32,
    /// How many layers from [`Self::base_layer`].
    pub layers: u32,
    /// The box's first texel, x, y, z, in the mip; a multiple of the block size for
    /// block-compressed formats.
    pub offset: [u32; 3],
    /// The box's width, height and depth in texels; whole blocks for block-compressed formats
    /// except where the box reaches the mip's edge.
    pub extent: [u32; 3],
}

/// One mip of a range of layers: what a texture copy region names besides its box.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureLayers {
    /// The mip.
    pub mip: u32,
    /// The first layer.
    pub base_layer: u32,
    /// How many layers from [`Self::base_layer`].
    pub layers: u32,
}

impl TextureRegion {
    /// The mip and layers the region covers.
    pub fn layers(&self) -> TextureLayers {
        TextureLayers {
            mip: self.mip,
            base_layer: self.base_layer,
            layers: self.layers,
        }
    }

    /// Every texel of `mip` in every layer of a texture described by `desc`.
    pub fn whole_mip(desc: &TextureDesc, mip: u32) -> Self {
        let size = |e: u32| (e >> mip).max(1);
        Self {
            mip,
            base_layer: 0,
            layers: desc.layers,
            offset: [0; 3],
            extent: [
                size(desc.extent[0]),
                size(desc.extent[1]),
                size(desc.extent[2]),
            ],
        }
    }

    /// Bytes of tightly packed data for the region in `format`.
    pub fn bytes(&self, format: Format) -> u64 {
        format.region_bytes(self.extent) * u64::from(self.layers)
    }
}

/// How a sparse texture's memory is bound: tiles above the mip tail, then the tail.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SparseLayout {
    /// Texels per tile per axis.
    pub tile_extent: [u32; 3],
    /// Bytes per tile, which is also the alignment of bound memory offsets.
    pub tile_bytes: u64,
    /// The first mip of the mip tail; the texture's mip count when it has no tail.
    pub tail_first_mip: u32,
    /// Bytes one mip tail binds, a whole number of tiles; 0 without a tail.
    pub tail_bytes: u64,
    /// One tail covers every layer; otherwise each layer binds its own.
    pub single_tail: bool,
}

impl SparseLayout {
    /// Tiles per axis of `mip` of a texture described by `desc`.
    pub fn tiles(&self, desc: &TextureDesc, mip: u32) -> [u32; 2] {
        let size = |e: u32, t: u32| (e >> mip).max(1).div_ceil(t);
        [
            size(desc.extent[0], self.tile_extent[0]),
            size(desc.extent[1], self.tile_extent[1]),
        ]
    }

    /// Mip tails a texture described by `desc` binds: 0 without a tail, 1 with
    /// [`Self::single_tail`], otherwise one per layer.
    pub fn tails(&self, desc: &TextureDesc) -> u32 {
        match (self.tail_bytes, self.single_tail) {
            (0, _) => 0,
            (_, true) => 1,
            (_, false) => desc.layers,
        }
    }

    /// The texels tile `tile` of `mip` covers, clipped to the mip, in every layer from
    /// `layer`.
    pub fn tile_region(
        &self,
        desc: &TextureDesc,
        mip: u32,
        layer: u32,
        tile: [u32; 2],
    ) -> TextureRegion {
        let size = |e: u32| (e >> mip).max(1);
        let x = tile[0] * self.tile_extent[0];
        let y = tile[1] * self.tile_extent[1];
        TextureRegion {
            mip,
            base_layer: layer,
            layers: 1,
            offset: [x, y, 0],
            extent: [
                self.tile_extent[0].min(size(desc.extent[0]) - x),
                self.tile_extent[1].min(size(desc.extent[1]) - y),
                1,
            ],
        }
    }
}

/// How a sampler picks texels (or mips) around a sample point.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Filter {
    /// The nearest one.
    Nearest,
    /// A linear blend of the nearest ones.
    Linear,
}

/// What a sampler reads for coordinates outside `[0, 1]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddressMode {
    /// The texture tiles.
    Repeat,
    /// The texture tiles, mirrored on every other repeat.
    MirroredRepeat,
    /// The edge texels.
    ClampToEdge,
    /// Clamps to transparent black.
    ClampToBorder,
}

/// A comparison, for depth tests and depth-compare samplers: `op(new, stored)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CompareOp {
    /// Never passes.
    Never,
    /// `new < stored`.
    Less,
    /// `new <= stored`.
    LessOrEqual,
    /// `new == stored`.
    Equal,
    /// `new != stored`.
    NotEqual,
    /// `new > stored`.
    Greater,
    /// `new >= stored`.
    GreaterOrEqual,
    /// Always passes.
    Always,
}

/// A sampler written into the sampler heap.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SamplerDesc {
    /// The filter where the texture is magnified.
    pub mag: Filter,
    /// The filter where the texture is minified.
    pub min: Filter,
    /// The filter between mips.
    pub mip: Filter,
    /// U, V, W.
    pub address: [AddressMode; 3],
    /// 1 or less: off.
    pub max_anisotropy: f32,
    /// `Some`: a depth-compare sampler, which returns the fraction of texels whose depth
    /// passes the comparison against the reference value.
    pub compare: Option<CompareOp>,
    /// Added to the level of detail the shader computes.
    pub mip_bias: f32,
    /// The least level of detail sampled.
    pub min_lod: f32,
    /// The greatest level of detail sampled.
    pub max_lod: f32,
}

impl Default for SamplerDesc {
    /// Trilinear, repeating, no anisotropy.
    fn default() -> Self {
        Self {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Linear,
            address: [AddressMode::Repeat; 3],
            max_anisotropy: 1.0,
            compare: None,
            mip_bias: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
        }
    }
}

/// Where a texture's memory comes from.
pub enum TextureMemory<'a> {
    /// Memory orr_gpu manages. On Vulkan it comes from blocks that hold only images: render targets
    /// ([`TextureUsage::COLOR`] or [`TextureUsage::DEPTH`] usage, or single-mip 2D
    /// [`TextureUsage::STORAGE`] textures of 1 MiB and more), textures of 16 MiB and more and
    /// textures the driver wants alone get their own `VkDeviceMemory`, and render targets sit at
    /// the highest memory priority. On Metal each has its own memory.
    Dedicated,
    /// Inside a block, at an offset aligned as
    /// [`Device::texture_requirements`](crate::Device::texture_requirements) says: a
    /// [`MemoryKind::DeviceLocal`](crate::MemoryKind::DeviceLocal) block, or a
    /// [`MemoryKind::Upload`](crate::MemoryKind::Upload) block for [`TextureUsage::HOST_COPY`].
    /// The block must outlive the texture.
    Placed {
        /// The block.
        block: &'a Allocation<u8>,
        /// The texture's byte offset in the block.
        offset: u64,
    },
    /// No memory until [`Device::bind_sparse`](crate::Device::bind_sparse) binds its tiles and
    /// mip tails ([`Texture::sparse_layout`](crate::Texture::sparse_layout)) to
    /// [`MemoryKind::DeviceLocal`](crate::MemoryKind::DeviceLocal) blocks. 2D and cube color
    /// textures.
    Sparse,
}

/// [`Self::count`] pages from [`Self::first_page`] of a
/// [`SparseAllocation`](crate::SparseAllocation) take [`Self::memory`].
#[derive(Clone, Copy)]
pub struct PageBind<'a> {
    /// The first page, counted from the start of the sparse allocation.
    pub first_page: u64,
    /// How many pages.
    pub count: u64,
    /// A [`MemoryKind::DeviceLocal`](crate::MemoryKind::DeviceLocal) allocation and a
    /// page-aligned byte offset into it; `None` unbinds the pages.
    pub memory: Option<(&'a Allocation<u8>, u64)>,
}

/// Tile [`Self::tile`] of [`Self::mip`] in [`Self::layer`] of a sparse texture takes
/// [`Self::memory`]. Mips from [`SparseLayout::tail_first_mip`] bind through
/// [`SparseBinds::tail`](crate::SparseBinds::tail).
#[derive(Clone, Copy)]
pub struct TileBind<'a> {
    /// The mip, below [`SparseLayout::tail_first_mip`].
    pub mip: u32,
    /// The layer.
    pub layer: u32,
    /// Tile column and row in the mip.
    pub tile: [u32; 2],
    /// A [`MemoryKind::DeviceLocal`](crate::MemoryKind::DeviceLocal) block and an offset into
    /// it, a multiple of [`SparseLayout::tile_bytes`]; `None` unbinds the tile.
    pub memory: Option<(&'a Allocation<u8>, u64)>,
}

/// A sampled view of a whole texture in a slot of its own, for what holds the texture to keep: see
/// [`ImageSlots`].
pub struct ImageSlot {
    index: TextureIndex,
    _slots: ImageSlots,
}

impl ImageSlot {
    /// A view of `texture`.
    pub fn new(device: &Device, texture: &Texture) -> Result<Self, Error> {
        let mut slots = ImageSlots::new(device);
        Ok(Self {
            index: slots.sampled(texture, &ViewDesc::default())?,
            _slots: slots,
        })
    }

    /// The view's index, which kernels may read while this is held.
    pub fn index(&self) -> TextureIndex {
        self.index
    }
}

/// Views in image slots of a device's heap, for what holds their textures to keep. The slots return
/// to the device once the work submitted before this drops has completed, also where what was to
/// hold it fails to be made. A slot that returned keeps its view until another takes it, and no
/// kernel may read it: the texture can be gone. Nothing blank is written there, which would make
/// such a read look like a black texture where validation reports it.
pub struct ImageSlots {
    device: Device,
    slots: Vec<u32>,
}

impl ImageSlots {
    /// No slots yet.
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            slots: Vec::new(),
        }
    }

    /// A sampled view of `texture` in a slot of its own.
    pub fn sampled(&mut self, texture: &Texture, view: &ViewDesc) -> Result<TextureIndex, Error> {
        let slot = self.take()?;
        Ok(self.device.write_sampled(slot, texture, view))
    }

    /// A storage view of `texture` in a slot of its own; `texture` has [`TextureUsage::STORAGE`].
    pub fn storage(
        &mut self,
        texture: &Texture,
        view: &ViewDesc,
    ) -> Result<StorageImageIndex, Error> {
        let slot = self.take()?;
        Ok(self.device.write_storage(slot, texture, view))
    }

    fn take(&mut self) -> Result<u32, Error> {
        let slot = self.device.alloc_image_slot()?;
        self.slots.push(slot);
        Ok(slot)
    }
}

impl Device {
    /// Writes a sampled view of `tex` into `slot`, one of those below [`FIRST_FREE_IMAGE_SLOT`] that
    /// no [`ImageSlots`] takes: the OpenPBR tables lie there, from
    /// [`LIGHTING_TABLE_SLOT`](crate::LIGHTING_TABLE_SLOT) on.
    pub fn write_reserved(&self, slot: u32, tex: &Texture, view: &ViewDesc) -> TextureIndex {
        assert!(
            slot < FIRST_FREE_IMAGE_SLOT,
            "image slot {slot} is not reserved"
        );
        self.write_sampled(slot, tex, view)
    }
}

impl Drop for ImageSlots {
    fn drop(&mut self) {
        for &slot in &self.slots {
            self.device.free_image_slot_after_submitted(slot);
        }
    }
}
