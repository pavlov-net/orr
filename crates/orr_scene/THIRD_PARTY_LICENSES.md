# Third-party licenses

orr is licensed under MIT OR Apache-2.0. The material below is not, or carries its own
notice, and keeps its own terms. Paths are from the root of the repository,
<https://github.com/pavlov-net/orr>.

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
