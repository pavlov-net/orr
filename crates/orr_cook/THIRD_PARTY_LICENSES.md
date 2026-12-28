# Third-party licenses

orr is licensed under MIT OR Apache-2.0. The material below is not, or carries its own
notice, and keeps its own terms. Paths are from the root of the repository,
<https://github.com/pavlov-net/orr>.

## NormalTangentMirrorTest

`crates/orr_cook/tests/cook/common/tangent_quads.rs` holds three quads of this model from
<https://github.com/KhronosGroup/glTF-Sample-Assets>, (c) 2018 Analytical Graphics, Inc., Ed Mackey,
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

## NVIDIA forest ray tracing sample

orr's foliage follows van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage"
(HPG 2026). Some of its parts are adapted, with changes, from NVIDIA's sample of it,
<https://github.com/nvpro-samples/vk_forest_ray_tracing>: how plants sway and are pushed aside in
`crates/orr_scene/src/wind.slang`, `crates/orr_scene/src/wind.rs` and
`crates/orr_cook/src/foliage/motion.rs`, the coverage of a card's fragments in
`crates/orr_cook/src/foliage/bake.rs`, the search for part levels in
`crates/orr_cook/src/foliage/levels.rs`, the test of a box against a view in
`crates/orr_scene/src/foliage.slang`, the hashing of zones to partitions in
`crates/orr_scene/src/ptlas.slang` and the throttle in `crates/orr_scene/src/ptlas.rs`.
Apache-2.0 is in `LICENSE-APACHE`.

> SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
>
> SPDX-License-Identifier: Apache-2.0

## meshoptimizer

`crates/orr_cook/src/mesh/clod.rs` ports `clodBuild` from `demo/clusterlod.h` of
<https://github.com/zeux/meshoptimizer>, as the meshopt 0.7.0 crate ships it (meshoptimizer 1.3).

> Copyright (c) 2016-2026 Arseny Kapoulkine
>
> Permission is hereby granted, free of charge, to any person
> obtaining a copy of this software and associated documentation
> files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use,
> copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following
> conditions:
>
> The above copyright notice and this permission notice shall be
> included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
> EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
> OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
> WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
> OTHER DEALINGS IN THE SOFTWARE.
