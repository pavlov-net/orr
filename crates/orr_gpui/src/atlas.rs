use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Result, ensure};
use etagere::{AllocId, AtlasAllocator, size2};
use gpui::{
    AtlasBackend, AtlasInvalidationFlag, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind,
    AtlasTile, Bounds, DevicePixels, PlatformAtlas, Size, TileId, point,
};
use orr_gpu::Format;

const PAGE_SIZE: i32 = 1024;
/// GPUI's image cache charges a sprite larger than this on either side with its whole texture,
/// so such a sprite gets a page of its own.
const DEDICATED_SIZE: i32 = 512;

pub(crate) struct Tile {
    pub(crate) bounds: [u32; 4],
    pub(crate) bytes: Mutex<Option<Box<[u8]>>>,
}

pub(crate) struct Page {
    pub(crate) id: AtlasTextureId,
    pub(crate) extent: [u32; 2],
    pub(crate) format: Format,
    images: bool,
    dedicated: bool,
    allocator: AtlasAllocator,
    tiles: HashMap<u32, (AllocId, Arc<Tile>)>,
    retired: Vec<(AllocId, Weak<Tile>)>,
}

impl Page {
    pub(crate) fn reclaim(&mut self) {
        self.retired.retain(|(id, tile)| {
            let in_use = tile.strong_count() != 0;
            if !in_use {
                self.allocator.deallocate(*id);
            }
            in_use
        });
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tiles.is_empty() && self.retired.is_empty()
    }

    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<etagere::Allocation> {
        self.reclaim();
        self.allocator.allocate(size2(size.width.0, size.height.0))
    }

    fn bytes(&self) -> usize {
        let [width, height] = self.extent;
        self.format.region_bytes([width, height, 1]) as usize
    }

    pub(crate) fn tile(&self, tile: AtlasTile) -> Option<Arc<Tile>> {
        self.tiles
            .get(&tile.tile_id.0)
            .map(|(_, pixels)| Arc::clone(pixels))
    }
}

pub(crate) struct Pages {
    pub(crate) pages: Vec<Page>,
    next_tile: u32,
    max_extent: i32,
}

impl AtlasBackend for Pages {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        is_image: bool,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let format = match kind {
            AtlasTextureKind::Monochrome => Format::R8Unorm,
            AtlasTextureKind::Polychrome => Format::Bgra8Unorm,
            AtlasTextureKind::Subpixel => {
                anyhow::bail!("subpixel text requires the scene background")
            }
        };
        let [width, height] = [size.width.0, size.height.0];
        ensure!(
            width > 0 && height > 0 && width <= self.max_extent && height <= self.max_extent,
            "sprite extent {width}x{height} outside GPU limits"
        );
        ensure!(
            bytes.len() as u64 == width as u64 * height as u64 * u64::from(format.block_bytes()),
            "sprite bitmap size does not match its extent and format"
        );
        let tile_id = self.next_tile;
        self.next_tile = tile_id
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("atlas tile IDs exhausted"))?;
        // Images get pages apart from glyphs and SVGs, so a page's bytes are what GPUI's image
        // cache frees by evicting the images on it.
        let dedicated = width > DEDICATED_SIZE || height > DEDICATED_SIZE;
        let shared = (!dedicated)
            .then(|| {
                self.pages
                    .iter_mut()
                    .filter(|page| {
                        page.id.kind == kind && page.images == is_image && !page.dedicated
                    })
                    .find_map(|page| page.allocate(size).map(|rect| (page, rect)))
            })
            .flatten();
        let (page, allocation) = match shared {
            Some(entry) => entry,
            None => {
                let extent = if dedicated {
                    [width, height]
                } else {
                    let base = PAGE_SIZE.min(self.max_extent);
                    [width.max(base), height.max(base)]
                };
                // An empty page of the same kind takes the new extent, so pages sized to past
                // sprites don't pile up. Keeping the kind keeps the page's ID, under which a
                // retained scene finds none of the new tiles.
                let empty = self.pages.iter_mut().position(|page| {
                    page.reclaim();
                    page.id.kind == kind && page.is_empty()
                });
                let index = empty.unwrap_or(self.pages.len());
                let fresh = Page {
                    id: AtlasTextureId {
                        index: u32::try_from(index)?,
                        kind,
                    },
                    extent: extent.map(|n| n as u32),
                    format,
                    images: is_image,
                    dedicated,
                    allocator: AtlasAllocator::new(size2(extent[0], extent[1])),
                    tiles: HashMap::new(),
                    retired: Vec::new(),
                };
                if empty.is_some() {
                    self.pages[index] = fresh;
                } else {
                    self.pages.push(fresh);
                }
                let page = &mut self.pages[index];
                let allocation = page.allocate(size).expect("empty page fits the sprite");
                (page, allocation)
            }
        };
        let origin = allocation.rectangle.min;
        let mut bytes = Box::<[u8]>::from(bytes);
        if kind == AtlasTextureKind::Polychrome {
            // Linear filtering blends the colors already weighted by alpha.
            for texel in bytes.as_chunks_mut::<4>().0 {
                let alpha = u16::from(texel[3]);
                for channel in &mut texel[..3] {
                    *channel = ((u16::from(*channel) * alpha + 127) / 255) as u8;
                }
            }
        }
        page.tiles.insert(
            tile_id,
            (
                allocation.id,
                Arc::new(Tile {
                    bounds: [
                        origin.x as u32,
                        origin.y as u32,
                        width as u32,
                        height as u32,
                    ],
                    bytes: Mutex::new(Some(bytes)),
                }),
            ),
        );
        Ok(AtlasTile {
            texture_id: page.id,
            tile_id: TileId(tile_id),
            padding: 0,
            bounds: Bounds {
                origin: point(DevicePixels(origin.x), DevicePixels(origin.y)),
                size,
            },
        })
    }

    fn remove(&mut self, tile: AtlasTile) {
        let page = &mut self.pages[tile.texture_id.index as usize];
        let (id, pixels) = page
            .tiles
            .remove(&tile.tile_id.0)
            .expect("GPUI tile is live");
        page.retired.push((id, Arc::downgrade(&pixels)));
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.pages
            .get(texture_id.index as usize)
            .filter(|page| page.id == texture_id)
            .map_or(0, Page::bytes)
    }
}

pub(crate) struct Atlas {
    pub(crate) state: Mutex<AtlasState<Pages>>,
    glyphs_invalidated: AtlasInvalidationFlag,
}

impl Atlas {
    pub(crate) fn new(max_extent: u32) -> Self {
        let state = AtlasState::new(Pages {
            pages: Vec::new(),
            next_tile: 0,
            max_extent: i32::try_from(max_extent).unwrap_or(i32::MAX),
        });
        Self {
            glyphs_invalidated: state.glyphs_invalidated_flag(),
            state: Mutex::new(state),
        }
    }
}

impl PlatformAtlas for Atlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        self.state.lock().unwrap().get_or_insert_with(key, build)
    }

    fn remove(&self, key: &AtlasKey) {
        self.state.lock().unwrap().remove(key);
    }

    fn remove_where(&self, predicate: &mut dyn FnMut(&AtlasKey) -> bool) {
        self.state.lock().unwrap().remove_where(predicate);
    }

    fn texture_bytes(&self, texture_id: AtlasTextureId) -> usize {
        self.state.lock().unwrap().texture_bytes(texture_id)
    }

    fn take_glyphs_invalidated(&self) -> bool {
        self.glyphs_invalidated.take()
    }
}
