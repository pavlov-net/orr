//! The backend of a build without the DLSS SDK. Initialization fails, so nothing here has a value.

use crate::raw::{FgInputs, RrInputs, SrInputs, Upscaler, Vulkan};
use crate::{DlssError, Mode, Support, Uuid};
use lye::vk;
use std::ffi::CString;

pub(crate) fn take_log() -> Vec<String> {
    Vec::new()
}

pub(crate) fn instance_extensions(_project_id: Uuid) -> Result<Vec<CString>, DlssError> {
    Ok(Vec::new())
}

pub(crate) unsafe fn device_extensions(
    _instance: &lye::Instance,
    _physical_device: vk::PhysicalDevice,
    _project_id: Uuid,
) -> Result<Vec<CString>, DlssError> {
    Ok(Vec::new())
}

pub(crate) enum Ngx {}

impl Ngx {
    pub(crate) unsafe fn new(_vulkan: Vulkan<'_>, _project_id: Uuid) -> Result<Self, DlssError> {
        Err(DlssError::NoSdk)
    }

    pub(crate) fn support(&self) -> Support {
        match *self {}
    }

    pub(crate) fn render_size(
        &self,
        _output: [u32; 2],
        _mode: Mode,
        _upscaler: Upscaler,
    ) -> Result<[u32; 2], DlssError> {
        match *self {}
    }
}

pub(crate) enum Upscale {}

impl Upscale {
    pub(crate) unsafe fn new(
        ngx: &Ngx,
        _cmd: vk::CommandBuffer,
        _upscaler: Upscaler,
        _render: [u32; 2],
        _output: [u32; 2],
        _mode: Mode,
        _preset: Option<u32>,
    ) -> Result<Self, DlssError> {
        match *ngx {}
    }

    pub(crate) unsafe fn record_rr(
        &mut self,
        _cmd: vk::CommandBuffer,
        _inputs: &RrInputs<'_>,
        _render: [u32; 2],
    ) -> Result<(), DlssError> {
        match *self {}
    }

    pub(crate) unsafe fn record_sr(
        &mut self,
        _cmd: vk::CommandBuffer,
        _inputs: &SrInputs<'_>,
        _render: [u32; 2],
    ) -> Result<(), DlssError> {
        match *self {}
    }
}

pub(crate) enum Fg {}

impl Fg {
    pub(crate) unsafe fn new(
        ngx: &Ngx,
        _cmd: vk::CommandBuffer,
        _output: [u32; 2],
        _format: vk::Format,
    ) -> Result<Self, DlssError> {
        match *ngx {}
    }

    pub(crate) unsafe fn record(
        &mut self,
        _cmd: vk::CommandBuffer,
        _inputs: &FgInputs<'_>,
        _index: u32,
        _count: u32,
    ) -> Result<(), DlssError> {
        match *self {}
    }
}
