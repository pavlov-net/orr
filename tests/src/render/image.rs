//! Linear Rec.2020 images in cd/m2 and their OpenEXR files.

use std::path::Path;

use exr::prelude::{
    Image as ExrImage, ReadChannels, ReadLayers, SpecificChannels, Vec2, WritableImage,
};
use orr_color::{Chromaticity, RgbPrimaries};
use orr_math::{DMat3, DVec3};

/// Rows top first, linear Rec.2020, cd/m2.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub size: [u32; 2],
    pub rgb: Vec<[f32; 3]>,
}

impl Image {
    pub fn constant(size: [u32; 2], rgb: [f32; 3]) -> Self {
        Self {
            size,
            rgb: vec![rgb; size[0] as usize * size[1] as usize],
        }
    }

    pub fn at(&self, x: u32, y: u32) -> [f32; 3] {
        self.rgb[(y * self.size[0] + x) as usize]
    }

    /// The per-pixel mean of `images`, which share a size.
    pub fn mean(images: &[&Image]) -> Self {
        let size = images[0].size;
        assert!(
            images.iter().all(|i| i.size == size),
            "images of different sizes"
        );
        let n = images.len() as f64;
        let rgb = (0..images[0].rgb.len())
            .map(|p| {
                let mut s = [0.0f64; 3];
                for i in images {
                    for c in 0..3 {
                        s[c] += f64::from(i.rgb[p][c]);
                    }
                }
                s.map(|v| (v / n) as f32)
            })
            .collect();
        Self { size, rgb }
    }

    /// The image at 1 / `k` of its size, each pixel the mean of `k` by `k` of its pixels.
    pub fn shrunk(&self, k: u32) -> Self {
        assert!(
            self.size.iter().all(|s| s.is_multiple_of(k)),
            "{:?} doesn't shrink {k} times",
            self.size
        );
        let size = self.size.map(|s| s / k);
        let mean = |x: u32, y: u32| {
            let mut sum = [0.0f64; 3];
            for (dx, dy) in (0..k * k).map(|i| (i % k, i / k)) {
                let p = self.at(x * k + dx, y * k + dy);
                sum = std::array::from_fn(|c| sum[c] + f64::from(p[c]));
            }
            sum.map(|v| (v / f64::from(k * k)) as f32)
        };
        let rgb = (0..size[0] * size[1])
            .map(|i| mean(i % size[0], i / size[0]))
            .collect();
        Self { size, rgb }
    }

    /// Whether every channel of every pixel is finite.
    pub fn finite(&self) -> bool {
        self.rgb.as_flattened().iter().all(|v| v.is_finite())
    }

    /// Reads each part of an OpenEXR, which must hold RGB, with its name, converting from the
    /// primaries its `chromaticities` attribute states, which it must carry.
    pub fn read_exr_parts(path: &Path) -> Result<Vec<(String, Self)>, String> {
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let image = exr::prelude::read()
            .no_deep_data()
            .largest_resolution_level()
            .rgb_channels(
                |size, _| (size, vec![[0.0f32; 3]; size.0 * size.1]),
                |(size, rgb): &mut (Vec2<usize>, Vec<[f32; 3]>),
                 Vec2(x, y),
                 (r, g, b): (f32, f32, f32)| {
                    rgb[y * size.0 + x] = [r, g, b];
                },
            )
            .all_layers()
            .all_attributes()
            .from_file(path)
            .map_err(|e| fail(&e))?;
        let c = image
            .attributes
            .chromaticities
            .ok_or_else(|| fail(&"no chromaticities attribute, so its primaries are unknown"))?;
        let xy = |v: Vec2<f32>| Chromaticity {
            x: f64::from(v.0),
            y: f64::from(v.1),
        };
        let primaries = RgbPrimaries {
            red: xy(c.red),
            green: xy(c.green),
            blue: xy(c.blue),
            white: xy(c.white),
        };
        let m = primaries.matrix_to(RgbPrimaries::REC2020);
        if image.layer_data.is_empty() {
            return Err(fail(&"no RGB part"));
        }
        Ok(image
            .layer_data
            .into_iter()
            .map(|layer| {
                let name = layer
                    .attributes
                    .layer_name
                    .map_or_else(String::new, |n| n.to_string());
                let (size, rgb) = layer.channel_data.pixels;
                let image = Self {
                    size: [size.0 as u32, size.1 as u32],
                    rgb: convert(&rgb, m),
                };
                (name, image)
            })
            .collect())
    }

    /// Writes a float RGB OpenEXR with the Rec.2020 `chromaticities`.
    pub fn write_exr(&self, path: &Path) -> Result<(), String> {
        let w = self.size[0] as usize;
        let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
            let [r, g, b] = self.rgb[y * w + x];
            (r, g, b)
        });
        let mut image = ExrImage::from_channels((w, self.size[1] as usize), channels);
        let p = RgbPrimaries::REC2020;
        let xy = |c: Chromaticity| Vec2(c.x as f32, c.y as f32);
        image.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities {
            red: xy(p.red),
            green: xy(p.green),
            blue: xy(p.blue),
            white: xy(p.white),
        });
        image
            .write()
            .non_parallel()
            .to_file(path)
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// `rgb` through matrix `m`.
pub fn convert(rgb: &[[f32; 3]], m: DMat3) -> Vec<[f32; 3]> {
    rgb.iter()
        .map(|p| {
            (m * DVec3::from(p.map(f64::from)))
                .to_array()
                .map(|v| v as f32)
        })
        .collect()
}
