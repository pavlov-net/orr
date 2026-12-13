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

## Precomputed Atmospheric Scattering

`crates/orr_atmosphere/src/spectrum_data.rs` holds measured spectra, and
`crates/orr_color/src/cmf.rs` the CIE 1931 color matching functions, from
<https://github.com/ebruneton/precomputed_atmospheric_scattering> at commit
`34f14e745cff948f4ca3157d1b62a445ffa7286f`.
What the D65 section above lists as computed from `orr_color::d65_rec2020_density` comes from these
color matching functions too: the table `crates/orr_lighting/build.rs` writes, the weights
`crates/orr_output/build/spectral_weights.rs` computes, the glare FFT table and
`crates/orr_output/src/glare_tables.rs`.

> Copyright (c) 2017 Eric Bruneton
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> 1. Redistributions of source code must retain the above copyright notice, this
> list of conditions and the following disclaimer.
>
> 2. Redistributions in binary form must reproduce the above copyright notice,
> this list of conditions and the following disclaimer in the documentation
> and/or other materials provided with the distribution.
>
> 3. Neither the name of the copyright holder nor the names of its contributors
> may be used to endorse or promote products derived from this software without
> specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
> AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
> IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
> FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
> DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
> SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
> CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
> OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
> OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## GT7 tone mapping sample

`crates/orr_output/src/gt7.slang` and `crates/orr_output/src/gt7.rs` port Polyphony Digital's GT7
tone mapping sample, `gt7_tone_mapping.cpp` from the supplemental material of
<https://blog.selfshadow.com/publications/s2025-shading-course/>. The tests check them against the
sample, committed unchanged as `tests/output/math/cpp/gt7_tone_mapping.cpp`.

> MIT License
>
> Copyright (c) 2025 Polyphony Digital Inc.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
