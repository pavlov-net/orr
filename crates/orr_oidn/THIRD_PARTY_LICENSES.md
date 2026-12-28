# Third-party licenses

orr is licensed under MIT OR Apache-2.0. The material below is not, or carries its own
notice, and keeps its own terms. Paths are from the root of the repository,
<https://github.com/pavlov-net/orr>.

## Open Image Denoise

`crates/orr_oidn/src` holds orr's own kernels for the network and filter of Open Image Denoise 3's
temporal denoiser, <https://github.com/RenderKit/oidn>, with the constants of it and of vk_oidn, a
Vulkan version of it, <https://github.com/nvpro-samples/vk_oidn>. The trained weights are not part
of orr. Both are under Apache-2.0, which is in `LICENSE-APACHE`.

> Copyright 2018-2026 Intel Corporation
>
> Copyright 2026 NVIDIA Corporation
