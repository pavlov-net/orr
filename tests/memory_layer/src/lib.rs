//! A Vulkan layer for the tests on a driver that runs on the CPU. `scene::gbuffer::shortage` of
//! the tests has it fail a chosen `vkCreateBuffer` or `vkCreateImage`, which every allocation of
//! orr_gpu goes through, so that memory runs out there and nothing in orr has to know. And each
//! buffer gets pages of its own ([`fence`]), so that nothing uses memory that isn't its. Empty
//! where that driver does not run.
#![cfg(target_os = "linux")]

mod fence;

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::mem::transmute;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use lye::vk;
use lye::vk::Handle;

/// The allocations there is still memory for, while a test counts them.
static LEFT: Mutex<Option<u32>> = Mutex::new(None);

thread_local! {
    /// Whether this thread's allocations count.
    static COUNTED: Cell<bool> = const { Cell::new(false) };
    /// Whether the next command buffer this thread begins is the first of its pool. orr_gpu's
    /// stand-ins for cluster structures begin more, which can't fail.
    static FIRST: Cell<bool> = const { Cell::new(false) };
}
static ALL_COUNTED: AtomicBool = AtomicBool::new(false);
/// Whether beginning a command buffer and a submit count as allocations too, which the driver
/// may find no memory for.
static COMMANDS_COUNTED: AtomicBool = AtomicBool::new(false);
/// The command pools there are.
static POOLS: AtomicU32 = AtomicU32::new(0);

/// The most bytes a heap's budget says.
static BUDGET: AtomicU64 = AtomicU64::new(u64::MAX);

/// Gives this thread, or every thread if `everywhere`, memory for `takes` more allocations: the one after fails, and those after it succeed. Beginning a command
/// buffer and a submit take memory too if `commands`.
#[unsafe(no_mangle)]
pub extern "C" fn shortage_begin(takes: u32, everywhere: bool, commands: bool) {
    *LEFT.lock().unwrap() = Some(takes);
    COMMANDS_COUNTED.store(commands, Ordering::Relaxed);
    COUNTED.set(true);
    ALL_COUNTED.store(everywhere, Ordering::Relaxed);
}

/// Ends what [`shortage_begin`] began; whether an allocation failed.
#[unsafe(no_mangle)]
pub extern "C" fn shortage_end() -> bool {
    COUNTED.set(false);
    ALL_COUNTED.store(false, Ordering::Relaxed);
    LEFT.lock().unwrap().take().is_none()
}

/// Has each heap's budget say at most `bytes`, however much it has, from the next frame on.
#[unsafe(no_mangle)]
pub extern "C" fn memory_budget(bytes: u64) {
    BUDGET.store(bytes, Ordering::Relaxed);
}

/// The command pools there are.
#[unsafe(no_mangle)]
pub extern "C" fn command_pools() -> u32 {
    POOLS.load(Ordering::Relaxed)
}

fn no_memory_for_commands() -> bool {
    COMMANDS_COUNTED.load(Ordering::Relaxed) && runs_out()
}

fn runs_out() -> bool {
    if !ALL_COUNTED.load(Ordering::Relaxed) && !COUNTED.get() {
        return false;
    }
    let mut left = LEFT.lock().unwrap();
    let ran_out = *left == Some(0);
    *left = left.and_then(|n| n.checked_sub(1));
    ran_out
}

/// The next layer's functions for the devices and instances with one dispatch table.
#[derive(Clone, Copy)]
struct Next {
    /// Null for a device.
    instance: vk::Instance,
    /// Null for an instance.
    device: vk::Device,
    get: vk::PFN_vkGetInstanceProcAddr,
    get_device: Option<vk::PFN_vkGetDeviceProcAddr>,
}

/// By the dispatch table the loader puts at the start of what a handle points to, which an
/// instance shares with its physical devices, and a device with its queues.
static NEXT: Mutex<Option<HashMap<usize, Next>>> = Mutex::new(None);

/// # Safety
///
/// `handle` is a live instance, physical device or device.
unsafe fn table(handle: impl Handle) -> usize {
    // SAFETY: as the caller promises.
    unsafe { *(handle.as_raw() as usize as *const usize) }
}

fn next(table: usize) -> Next {
    let next = NEXT.lock().unwrap();
    *next
        .as_ref()
        .and_then(|n| n.get(&table))
        .expect("a handle made under the layer")
}

fn remember(table: usize, next: Next) {
    NEXT.lock()
        .unwrap()
        .get_or_insert_default()
        .insert(table, next);
}

/// `VkLayerInstanceCreateInfo` and `VkLayerDeviceCreateInfo`, whose start is the same.
#[repr(C)]
struct LoaderInfo {
    s_type: vk::StructureType,
    p_next: *mut Self,
    function: i32,
    link: *mut Link,
}

/// `VkLayerInstanceLink`; `VkLayerDeviceLink` has a third field.
#[repr(C)]
struct Link {
    next: *mut Self,
    get: vk::PFN_vkGetInstanceProcAddr,
    /// The next `vkGetDeviceProcAddr` in a device's.
    more: *const c_void,
}

/// This layer's link in the chain at `p_next`, which it takes off for the next layer.
///
/// # Safety
///
/// `p_next` is what the loader gave an instance's or a device's creation, and `s_type` its type.
unsafe fn take_link<'a>(p_next: *const c_void, s_type: vk::StructureType) -> &'a Link {
    const LAYER_LINK_INFO: i32 = 0;
    let mut at = p_next.cast_mut().cast::<LoaderInfo>();
    // SAFETY: the loader's structure is in the chain, and is the layers' to change.
    unsafe {
        while (*at).s_type != s_type || (*at).function != LAYER_LINK_INFO {
            at = (*at).p_next;
        }
        let link = (*at).link;
        (*at).link = (*link).next;
        &*link
    }
}

unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Instance,
) -> vk::Result {
    // SAFETY: the loader's arguments, handed on to the next layer.
    unsafe {
        let link = take_link(
            (*info).p_next,
            vk::StructureType::LOADER_INSTANCE_CREATE_INFO,
        );
        let create = (link.get)(vk::Instance::null(), c"vkCreateInstance".as_ptr());
        let create: vk::PFN_vkCreateInstance = transmute(create);
        let result = create(info, alloc, out);
        if result == vk::Result::SUCCESS {
            let next = Next {
                instance: *out,
                device: vk::Device::null(),
                get: link.get,
                get_device: None,
            };
            remember(table(*out), next);
        }
        result
    }
}

unsafe extern "system" fn create_device(
    physical: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
) -> vk::Result {
    // SAFETY: as in `create_instance`.
    unsafe {
        let link = take_link((*info).p_next, vk::StructureType::LOADER_DEVICE_CREATE_INFO);
        let create = (link.get)(vk::Instance::null(), c"vkCreateDevice".as_ptr());
        let create: vk::PFN_vkCreateDevice = transmute(create);
        let result = create(physical, info, alloc, out);
        if result == vk::Result::SUCCESS {
            let next = Next {
                instance: vk::Instance::null(),
                device: *out,
                get: link.get,
                get_device: transmute::<*const c_void, Option<vk::PFN_vkGetDeviceProcAddr>>(
                    link.more,
                ),
            };
            remember(table(*out), next);
            fence::watch();
        }
        result
    }
}

/// The next layer's function `name` of `device`.
///
/// # Safety
///
/// `device` is live.
unsafe fn of_device(device: vk::Device, name: &CStr) -> vk::PFN_vkVoidFunction {
    // SAFETY: as the caller promises.
    let get = unsafe { next(table(device)).get_device.expect("a device") };
    // SAFETY: as the caller promises.
    unsafe { get(device, name.as_ptr()) }
}

unsafe extern "system" fn create_buffer(
    device: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Buffer,
) -> vk::Result {
    if runs_out() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let create: vk::PFN_vkCreateBuffer = transmute(of_device(device, c"vkCreateBuffer"));
        let result = create(device, info, alloc, out);
        if result == vk::Result::SUCCESS {
            let size = (*info).size;
            let sparse = (*info)
                .flags
                .contains(vk::BufferCreateFlags::SPARSE_BINDING);
            let range = sparse.then(|| fence::reserve(device, *out, size));
            fence::created(*out, size, range);
        }
        result
    }
}

unsafe extern "system" fn create_image(
    device: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Image,
) -> vk::Result {
    if runs_out() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let create: vk::PFN_vkCreateImage = transmute(of_device(device, c"vkCreateImage"));
        create(device, info, alloc, out)
    }
}

unsafe extern "system" fn begin_commands(
    commands: vk::CommandBuffer,
    info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    if FIRST.replace(false) && no_memory_for_commands() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    // SAFETY: the caller's arguments, handed on. A command buffer has its device's table.
    unsafe {
        let device = next(table(commands)).device;
        let begin: vk::PFN_vkBeginCommandBuffer =
            transmute(of_device(device, c"vkBeginCommandBuffer"));
        begin(commands, info)
    }
}

unsafe extern "system" fn reset_command_pool(
    device: vk::Device,
    pool: vk::CommandPool,
    flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    if no_memory_for_commands() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    FIRST.set(true);
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let reset: vk::PFN_vkResetCommandPool = transmute(of_device(device, c"vkResetCommandPool"));
        reset(device, pool, flags)
    }
}

unsafe extern "system" fn submit(
    queue: vk::Queue,
    count: u32,
    infos: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    if no_memory_for_commands() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    // SAFETY: the caller's arguments, handed on. A queue has its device's table.
    unsafe {
        let device = next(table(queue)).device;
        let submit: vk::PFN_vkQueueSubmit2 = transmute(of_device(device, c"vkQueueSubmit2"));
        submit(queue, count, infos, fence)
    }
}

unsafe extern "system" fn create_command_pool(
    device: vk::Device,
    info: *const vk::CommandPoolCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::CommandPool,
) -> vk::Result {
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let create: vk::PFN_vkCreateCommandPool =
            transmute(of_device(device, c"vkCreateCommandPool"));
        let result = create(device, info, alloc, out);
        if result == vk::Result::SUCCESS {
            POOLS.fetch_add(1, Ordering::Relaxed);
        }
        result
    }
}

unsafe extern "system" fn destroy_command_pool(
    device: vk::Device,
    pool: vk::CommandPool,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    if pool != vk::CommandPool::null() {
        POOLS.fetch_sub(1, Ordering::Relaxed);
    }
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let destroy: vk::PFN_vkDestroyCommandPool =
            transmute(of_device(device, c"vkDestroyCommandPool"));
        destroy(device, pool, alloc);
    }
}

/// The budget of each heap is all of it, or [`BUDGET`]: the driver's is what the machine has left, which other
/// tests and programs change.
unsafe extern "system" fn memory_properties(
    physical: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    // SAFETY: the caller's arguments, handed on, and the structures it chained to `out`.
    unsafe {
        let next = next(table(physical));
        let name = c"vkGetPhysicalDeviceMemoryProperties2";
        let get: vk::PFN_vkGetPhysicalDeviceMemoryProperties2 =
            transmute((next.get)(next.instance, name.as_ptr()));
        get(physical, out);
        let mut at = (*out).p_next.cast::<vk::BaseOutStructure<'_>>();
        while let Some(s) = at.as_mut() {
            if s.s_type == vk::StructureType::PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT {
                let budget = at.cast::<vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>();
                let most = BUDGET.load(Ordering::Relaxed);
                let heaps = (*out).memory_properties.memory_heaps;
                (*budget).heap_budget = heaps.map(|h| h.size.min(most));
            }
            at = s.p_next;
        }
    }
}

unsafe extern "system" fn get_instance_proc(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: Vulkan's functions, and a name the caller gives.
    unsafe {
        let own: *const () = match CStr::from_ptr(name).to_bytes() {
            b"vkGetInstanceProcAddr" => get_instance_proc as *const (),
            b"vkGetDeviceProcAddr" => get_device_proc as *const (),
            b"vkCreateInstance" => create_instance as *const (),
            b"vkCreateDevice" => create_device as *const (),
            b"vkCreateBuffer" => create_buffer as *const (),
            b"vkCreateImage" => create_image as *const (),
            b"vkGetPhysicalDeviceMemoryProperties2" => memory_properties as *const (),
            _ if instance == vk::Instance::null() => return None,
            // The loader asks here for the device's functions of an instance extension.
            bytes => match (
                (next(table(instance)).get)(instance, name),
                fence::proc(bytes),
            ) {
                (Some(_), Some(own)) => own,
                (next, _) => return next,
            },
        };
        transmute(own)
    }
}

unsafe extern "system" fn get_device_proc(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    // SAFETY: Vulkan's functions, and a device and name the caller gives.
    unsafe {
        let own: *const () = match CStr::from_ptr(name).to_bytes() {
            b"vkGetDeviceProcAddr" => get_device_proc as *const (),
            b"vkCreateBuffer" => create_buffer as *const (),
            b"vkCreateImage" => create_image as *const (),
            b"vkBeginCommandBuffer" => begin_commands as *const (),
            b"vkCreateCommandPool" => create_command_pool as *const (),
            b"vkResetCommandPool" => reset_command_pool as *const (),
            b"vkDestroyCommandPool" => destroy_command_pool as *const (),
            b"vkQueueSubmit2" | b"vkQueueSubmit2KHR" => submit as *const (),
            bytes => match (of_device(device, CStr::from_ptr(name)), fence::proc(bytes)) {
                (Some(_), Some(own)) => own,
                (next, _) => return next,
            },
        };
        transmute(own)
    }
}

/// `VkNegotiateLayerInterface`.
#[repr(C)]
pub struct Interface {
    s_type: i32,
    p_next: *const c_void,
    version: u32,
    get_instance_proc: Option<vk::PFN_vkGetInstanceProcAddr>,
    get_device_proc: Option<vk::PFN_vkGetDeviceProcAddr>,
    get_physical_device_proc: *const c_void,
}

/// What the loader asks a layer for.
///
/// # Safety
///
/// `interface` is the loader's.
#[unsafe(no_mangle)]
#[allow(non_snake_case, reason = "the loader's name for it")]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(
    interface: *mut Interface,
) -> vk::Result {
    // SAFETY: as the caller promises.
    let interface = unsafe { &mut *interface };
    interface.version = 2;
    interface.get_instance_proc = Some(get_instance_proc);
    interface.get_device_proc = Some(get_device_proc);
    interface.get_physical_device_proc = std::ptr::null();
    vk::Result::SUCCESS
}
