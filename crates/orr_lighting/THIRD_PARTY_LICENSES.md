# Third-party licenses

orr is licensed under MIT OR Apache-2.0. The material below is not, or carries its own
notice, and keeps its own terms. Paths are from the root of the repository,
<https://github.com/pavlov-net/orr>.

## CIE standard illuminant D65

CIE 2019, CIE standard illuminant D65, International Commission on Illumination (CIE),
Vienna, Austria. DOI: [10.25039/CIE.DS.hjfjmt59](https://doi.org/10.25039/CIE.DS.hjfjmt59).
Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

`crates/orr_color/src/d65.in` is adapted from this data and is offered under the same license:
sampled every 5 nm from 360 to 830 nm.

`orr_color::d65_rec2020_density` computes spectral weights from that file and the CIE 1931 color
matching functions. orr_lighting's spectral table, which `crates/orr_lighting/build.rs` writes, is
those weights, and `crates/orr_output/build/spectral_weights.rs` normalizes them; the glare FFT table
generated at build time and `crates/orr_output/src/glare_tables.rs` are computed from orr_output's.
