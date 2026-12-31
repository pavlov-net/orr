//! What stands in for ANR where the crate is built without its SDK: nothing can be made.

use std::ffi::CString;
use std::sync::Arc;

use lye::vk;
use orr_gpu::Texture;
use orr_gpu::interop::RawDevice;

use crate::sdk::Kind;
use crate::{AnrError, FgInputs, RrInputs, SrInputs, Support};

pub(crate) fn extensions() -> Result<Vec<CString>, AnrError> {
    Ok(Vec::new())
}

pub(crate) enum Context {}

impl Context {
    pub(crate) unsafe fn new(_device: &RawDevice<'_>) -> Result<Self, AnrError> {
        Err(AnrError::NoSdk)
    }

    pub(crate) fn support(&self) -> Support {
        match *self {}
    }
}

pub(crate) enum Feature {}

impl Feature {
    pub(crate) unsafe fn new(
        context: &Arc<Context>,
        _cmd: vk::CommandBuffer,
        _kind: Kind,
        _render: [u32; 2],
        _output: [u32; 2],
    ) -> Result<Self, AnrError> {
        match **context {}
    }

    pub(crate) unsafe fn rr(
        &self,
        _cmd: vk::CommandBuffer,
        _inputs: &RrInputs<'_>,
    ) -> Result<(), AnrError> {
        match *self {}
    }

    pub(crate) unsafe fn sr(
        &self,
        _cmd: vk::CommandBuffer,
        _inputs: &SrInputs<'_>,
        _exposure: &Texture,
    ) -> Result<(), AnrError> {
        match *self {}
    }

    pub(crate) unsafe fn fg(
        &self,
        _cmd: vk::CommandBuffer,
        _inputs: &FgInputs<'_>,
        _index: u32,
        _count: u32,
    ) -> Result<(), AnrError> {
        match *self {}
    }
}
