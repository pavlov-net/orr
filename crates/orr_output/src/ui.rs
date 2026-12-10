//! The UI layer UI renderers draw into and compose blends over the image.

use orr_gpu::{
    ClearColor, ClearTarget, CommandList, Device, Format, Texture, TextureDesc, TextureIndex,
    TextureMemory, TextureUsage, ViewDesc,
};

use crate::Result;

/// What a UI hook draws with: the frame's command list and the UI layer, whose first render
/// pass clears it to transparent black.
pub struct UiPass<'a, 'q> {
    /// The frame's command list, which the UI records into.
    pub cmd: &'a mut CommandList<'q>,
    /// RGBA8 UNORM at the display's extent. RGB uses Rec.709 primaries and the sRGB transfer
    /// function, with alpha multiplied into the encoded RGB.
    pub layer: ClearTarget<'a>,
    /// The presented image within the frame the UI is for: 0 unless the UI is drawn per
    /// presented image.
    pub presented: u32,
    /// Seconds from the frame's own image to that presented image; 0 unless the UI is drawn
    /// per presented image.
    pub time_offset: f32,
}

/// A UI layer: RGBA8 UNORM at output resolution, holding premultiplied, sRGB-encoded color
/// (egui's reference blending). A display keeps one per frame in flight.
pub struct UiLayer {
    texture: Texture,
    index: TextureIndex,
    fresh: bool,
    device: Device,
}

impl UiLayer {
    /// Creates the layer. Call [`UiLayer::target`] before drawing into it for a frame.
    pub fn new(gpu: &Device, extent: [u32; 2]) -> Result<Self> {
        let desc = TextureDesc::d2(
            Format::Rgba8Unorm,
            extent[0],
            extent[1],
            TextureUsage::SAMPLED | TextureUsage::COLOR,
        );
        let texture = gpu.create_texture(&desc, TextureMemory::Dedicated, "ui layer")?;
        let index = gpu.write_sampled(gpu.alloc_image_slot()?, &texture, &ViewDesc::default());
        Ok(Self {
            texture,
            index,
            fresh: true,
            device: gpu.clone(),
        })
    }

    /// The texture UI renderers draw into, as a color attachment.
    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    /// The sampled view compose reads.
    pub fn index(&self) -> TextureIndex {
        self.index
    }

    /// The layer's width and height in pixels.
    pub fn extent(&self) -> [u32; 2] {
        let [w, h, _] = self.texture.desc().extent;
        [w, h]
    }

    /// A [`ClearTarget`] over this layer whose first render pass clears it to transparent
    /// black. Discards the texture once on its first use.
    pub fn target(&mut self, list: &mut CommandList<'_>) -> ClearTarget<'_> {
        if std::mem::take(&mut self.fresh) {
            list.discard(&self.texture);
        }
        ClearTarget::new(&self.texture, ClearColor::Float([0.0; 4]))
    }

    /// A [`ClearTarget`] over this layer keeping what an earlier pass in the same frame drew.
    pub(crate) fn keep_target(&self) -> ClearTarget<'_> {
        ClearTarget::existing(&self.texture)
    }
}

impl Drop for UiLayer {
    fn drop(&mut self) {
        self.device.free_image_slot_after_submitted(self.index.0);
    }
}
