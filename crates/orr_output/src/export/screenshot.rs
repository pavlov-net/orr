//! Single images: what a capture requests, the captured floats and the file writers.

use std::fs::File;
use std::io::{self, BufWriter};
use std::path::Path;

use orr_color::{Chromaticity, PQ_MAX_NITS, Primaries, pq_encode, srgb8_encode};
use orr_math::DVec3;

/// A capture of one view, made in the frame that asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenshotRequest {
    /// What the display shows: display-linear color in the display's primaries
    /// ([`crate::ResolvedDisplay::primaries`]), 1.0 = paper white.
    Display {
        /// Includes the frame's UI.
        include_ui: bool,
    },
    /// After the [`Hooks::scene_referred`](crate::Hooks::scene_referred) hook, before camera
    /// effects: absolute luminance in $\mathrm{cd/m^2}$, linear Rec.2020, or Rec.709 with `rec709`.
    /// EXR only.
    SceneReferred {
        /// Converts to Rec.709 primaries.
        rec709: bool,
    },
}

/// A captured image, read back one to three frames after the frame it holds.
#[derive(Clone, Debug)]
pub struct Screenshot {
    /// orr's frame id of the captured frame.
    pub frame: u64,
    /// The image's width and height in pixels.
    pub size: [u32; 2],
    /// Row-major linear RGBA, top row first; alpha is 1. Display captures are relative to
    /// paper white, scene-referred ones in $\mathrm{cd/m^2}$.
    pub rgba: Vec<f32>,
    /// From [`ScreenshotRequest::SceneReferred`]; a display capture otherwise.
    pub scene_referred: bool,
    /// The primaries of [`Self::rgba`].
    pub primaries: Primaries,
    /// Paper white's level in the signal when captured, in nits.
    pub paper_white_nits: f32,
    /// The display was HDR (PQ or scRGB).
    pub hdr: bool,
}

/// MaxCLL is taken at this percentile of the pixels' brightest channel, so a few hot pixels
/// do not set it.
const MAX_CLL_PERCENTILE: f64 = 0.9999;

impl Screenshot {
    /// Each pixel's RGB, converted from [`Self::primaries`] to `primaries`.
    pub fn pixels_in(&self, primaries: Primaries) -> impl Iterator<Item = [f64; 3]> + '_ {
        let m = self.primaries.rgb().matrix_to(primaries.rgb());
        self.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(move |p| (m * DVec3::from([p[0], p[1], p[2]].map(f64::from))).to_array())
    }

    /// Writes the file `path`'s extension names: `.exr` as [`Self::save_exr`] does, and `.png` as
    /// [`Self::save_png_pq`] does from an HDR display and [`Self::save_png_srgb`] from an SDR one.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let extension = path.extension().and_then(|e| e.to_str());
        match extension.map(str::to_ascii_lowercase).as_deref() {
            Some("exr") => self.save_exr(path),
            Some("png") if self.hdr => self.save_png_pq(path),
            Some("png") => self.save_png_srgb(path),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a screenshot saves as .png or .exr",
            )),
        }
    }

    /// The image in 8-bit sRGB. HDR captures clip at paper white.
    pub fn srgb8(&self) -> Srgb8Image {
        let rgba = self
            .pixels_in(Primaries::Rec709)
            .flat_map(|p| {
                let [r, g, b] = p.map(|c| srgb8_encode(c as f32));
                [r, g, b, 255]
            })
            .collect();
        Srgb8Image {
            size: self.size,
            rgba,
        }
    }

    fn display_only(&self, what: &str) -> io::Result<()> {
        if self.scene_referred {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a scene-referred capture has no {what}; save it as EXR"),
            ));
        }
        Ok(())
    }

    /// Writes an 8-bit sRGB PNG. HDR captures clip at paper white. Errors on a
    /// scene-referred capture.
    pub fn save_png_srgb(&self, path: &Path) -> io::Result<()> {
        self.display_only("sRGB PNG")?;
        self.srgb8().save_png(path)
    }

    /// Writes a 16-bit Rec.2100 PQ PNG with `cICP`, a Rec.2100 PQ ICC profile in `iCCP` and
    /// `cLLI` (MaxCLL at the 99.99th percentile of each pixel's brightest channel, MaxFALL
    /// the mean). Errors on a scene-referred capture.
    pub fn save_png_pq(&self, path: &Path) -> io::Result<()> {
        self.display_only("PQ PNG")?;
        let pw = f64::from(self.paper_white_nits);
        let nits: Vec<[f64; 3]> = self
            .pixels_in(Primaries::Rec2020)
            .map(|p| p.map(|c| (c * pw).clamp(0.0, PQ_MAX_NITS)))
            .collect();
        let data: Vec<u8> = nits
            .iter()
            .flat_map(|p| p.map(|c| quantize(pq_encode(c), 65535.0) as u16))
            .flat_map(u16::to_be_bytes)
            .collect();
        let (max_cll, max_fall) = content_light_level(&nits);

        let encoder = png_encoder(
            path,
            self.size,
            png::BitDepth::Sixteen,
            Some(pq_icc_profile()?),
        )?;
        let mut writer = encoder.write_header().map_err(io::Error::other)?;
        // Rec.2020 primaries, PQ, RGB, full range.
        writer
            .write_chunk(png::chunk::cICP, &[9, 16, 0, 1])
            .map_err(io::Error::other)?;
        let units = |nits: f64| ((nits * 10000.0).round() as u32).to_be_bytes();
        let clli = [units(max_cll), units(max_fall)].concat();
        writer
            .write_chunk(png::chunk::cLLI, &clli)
            .map_err(io::Error::other)?;
        writer.write_image_data(&data).map_err(io::Error::other)?;
        writer.finish().map_err(io::Error::other)
    }

    /// Writes a float RGB OpenEXR with its primaries as the `chromaticities` attribute and
    /// `whiteLuminance` the nits of 1.0: paper white for a display capture, 1 for a
    /// scene-referred one, which holds $\mathrm{cd/m^2}$.
    pub fn save_exr(&self, path: &Path) -> io::Result<()> {
        use exr::prelude::{Image, SpecificChannels, Vec2, WritableImage};
        let [w, h] = self.size.map(|v| v as usize);
        let rgba = &self.rgba;
        let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
            let p = &rgba[4 * (y * w + x)..];
            (p[0], p[1], p[2])
        });
        let mut image = Image::from_channels((w, h), channels);
        let p = self.primaries.rgb();
        let xy = |c: Chromaticity| Vec2(c.x as f32, c.y as f32);
        image.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities {
            red: xy(p.red),
            green: xy(p.green),
            blue: xy(p.blue),
            white: xy(p.white),
        });
        image.layer_data.attributes.white_luminance = Some(if self.scene_referred {
            1.0
        } else {
            self.paper_white_nits
        });
        image
            .write()
            .non_parallel()
            .to_file(path)
            .map_err(io::Error::other)
    }
}

/// An 8-bit sRGB image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Srgb8Image {
    /// The image's width and height in pixels.
    pub size: [u32; 2],
    /// Row-major RGBA, top row first. Alpha is not shown.
    pub rgba: Vec<u8>,
}

impl Srgb8Image {
    /// Writes it as an opaque PNG.
    pub fn save_png(&self, path: &Path) -> io::Result<()> {
        self.save_png_with(path, png::Compression::default())
    }

    /// [`Self::save_png`] compressed as `compression` says.
    pub(super) fn save_png_with(
        &self,
        path: &Path,
        compression: png::Compression,
    ) -> io::Result<()> {
        let texels = self.rgba.as_chunks::<4>().0.iter();
        let data: Vec<u8> = texels.flat_map(|&[r, g, b, _]| [r, g, b]).collect();
        let mut encoder = png_encoder(path, self.size, png::BitDepth::Eight, None)?;
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.set_compression(compression);
        let mut writer = encoder.write_header().map_err(io::Error::other)?;
        writer.write_image_data(&data).map_err(io::Error::other)?;
        writer.finish().map_err(io::Error::other)
    }
}

fn png_encoder(
    path: &Path,
    [w, h]: [u32; 2],
    depth: png::BitDepth,
    icc_profile: Option<Vec<u8>>,
) -> io::Result<png::Encoder<'static, BufWriter<File>>> {
    let file = BufWriter::new(File::create(path)?);
    let mut info = png::Info::with_size(w, h);
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = depth;
    info.icc_profile = icc_profile.map(Into::into);
    png::Encoder::with_info(file, info).map_err(io::Error::other)
}

fn quantize(signal: f64, max: f64) -> f64 {
    (signal * max).round().clamp(0.0, max)
}

/// MaxCLL and MaxFALL of Rec.2020 pixels in nits.
fn content_light_level(nits: &[[f64; 3]]) -> (f64, f64) {
    if nits.is_empty() {
        return (0.0, 0.0);
    }
    let mut brightest: Vec<f64> = nits.iter().map(|p| p[0].max(p[1]).max(p[2])).collect();
    let fall = brightest.iter().sum::<f64>() / brightest.len() as f64;
    let rank = ((MAX_CLL_PERCENTILE * brightest.len() as f64).ceil() as usize)
        .clamp(1, brightest.len())
        - 1;
    let (_, cll, _) = brightest.select_nth_unstable_by(rank, f64::total_cmp);
    (*cll, fall)
}

/// An ICC v4 Rec.2100 PQ profile whose `cicp` tag gives the same code points as `cICP`.
fn pq_icc_profile() -> io::Result<Vec<u8>> {
    use moxcms::{
        CicpColorPrimaries, CicpProfile, ColorProfile, MatrixCoefficients, TransferCharacteristics,
    };
    let mut profile = ColorProfile::new_bt2020_pq();
    profile.cicp = Some(CicpProfile {
        color_primaries: CicpColorPrimaries::Bt2020,
        transfer_characteristics: TransferCharacteristics::Smpte2084,
        matrix_coefficients: MatrixCoefficients::Identity,
        full_range: true,
    });
    profile.encode().map_err(io::Error::other)
}
