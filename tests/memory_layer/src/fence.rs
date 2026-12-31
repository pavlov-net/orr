//! Buffers that end where no one may go: a shader, a copy or a build that reaches past a buffer's
//! end, before its start or into one already destroyed faults there, and the process ends with the
//! buffer's name.
//!
//! This needs a driver that runs on the CPU, where a buffer's address is one of the process's own.
//! A buffer in memory only the device uses gets pages of its own in its place, between two that
//! allow no access, and starts out full of [`FILL`]. The pages of a destroyed buffer stay closed. Those
//! of a sparse buffer are closed while no memory is bound to them.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, c_int, c_void};
use std::fmt::Write as _;
use std::mem::{MaybeUninit, transmute};
use std::ptr;
use std::sync::{Mutex, MutexGuard, Once, PoisonError, TryLockError};
use std::time::Duration;

use lye::vk;
use lye::vk::{Handle, TaggedStructure};

use crate::{next, of_device, table};

/// The size of a page, and the alignment of host memory a driver on the CPU takes.
const PAGE: usize = 4096;
/// The alignment orr asks of a buffer's address, so the most a buffer ends before its last page.
const ALIGN: usize = 256;
/// What new memory holds: as floats NaN, and as addresses and indices out of anything's reach.
const FILL: u8 = 0xff;
/// The largest buffer filled. More would take the memory of pools that stay mostly empty.
const FILL_MOST: usize = 4 << 20;
/// Destroyed buffers whose pages stay closed.
const CLOSED: usize = 8192;

struct Buffer {
    size: usize,
    /// Once it has its pages.
    pages: Option<Pages>,
    /// The address of a sparse buffer, whose pages are closed while no memory is bound to them.
    range: Option<usize>,
    name: String,
}

struct Pages {
    memory: vk::DeviceMemory,
    /// The closed page before the buffer's.
    start: usize,
    /// With both closed pages.
    bytes: usize,
    /// The buffer's address.
    at: usize,
}

impl Pages {
    fn holds(&self, address: usize) -> bool {
        (self.start..self.start + self.bytes).contains(&address)
    }
}

#[derive(Default)]
struct Fences {
    buffers: HashMap<u64, Buffer>,
    /// Memory the process reads or writes too, mapped or its own pages, which its buffers stay in.
    mapped: HashSet<u64>,
    closed: VecDeque<Buffer>,
}

static FENCES: Mutex<Option<Fences>> = Mutex::new(None);

struct Held(MutexGuard<'static, Option<Fences>>);

impl Held {
    fn get(&mut self) -> &mut Fences {
        self.0.get_or_insert_default()
    }
}

fn fences() -> Held {
    Held(FENCES.lock().unwrap_or_else(PoisonError::into_inner))
}

/// Notes a buffer the next layer made.
pub(crate) fn created(buffer: vk::Buffer, size: u64, range: Option<usize>) {
    let made = Buffer {
        size: size as usize,
        pages: None,
        range,
        name: String::new(),
    };
    fences().get().buffers.insert(buffer.as_raw(), made);
}

/// Closes the pages of a sparse buffer the next layer made, and gives their address. As memory is
/// bound to some, the driver puts open ones in their place.
///
/// # Safety
///
/// `device` and `buffer` are live, and nothing uses the buffer yet.
pub(crate) unsafe fn reserve(device: vk::Device, buffer: vk::Buffer, size: u64) -> usize {
    let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    // SAFETY: the driver reserves the range, whole pages, as it makes the buffer.
    unsafe {
        let address: vk::PFN_vkGetBufferDeviceAddress =
            transmute(of_device(device, c"vkGetBufferDeviceAddress"));
        let at = address(device, &raw const info) as usize;
        close(at, size as usize);
        at
    }
}

/// Closes the pages of a sparse buffer's `size` bytes at `at`.
///
/// # Safety
///
/// Nothing may use them.
unsafe fn close(at: usize, size: usize) {
    // SAFETY: as the caller promises.
    let closed = unsafe { libc::mprotect(at as *mut c_void, size, libc::PROT_NONE) };
    assert_eq!(closed, 0, "the driver's range is of whole pages");
}

/// The function the layer puts before the device's own `name`.
pub(crate) fn proc(name: &[u8]) -> Option<*const ()> {
    Some(match name {
        b"vkBindBufferMemory" => bind_buffer as *const (),
        b"vkQueueBindSparse" => bind_sparse as *const (),
        b"vkBindBufferMemory2" | b"vkBindBufferMemory2KHR" => bind_buffers as *const (),
        b"vkDestroyBuffer" => destroy_buffer as *const (),
        b"vkMapMemory" => map as *const (),
        b"vkMapMemory2" | b"vkMapMemory2KHR" => map2 as *const (),
        b"vkAllocateMemory" => allocate as *const (),
        b"vkFreeMemory" => free as *const (),
        b"vkSetDebugUtilsObjectNameEXT" => set_name as *const (),
        _ => return None,
    })
}

/// Pages for `buffer` where it is to go in memory only the device uses.
///
/// # Safety
///
/// `device` is live.
unsafe fn fence(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
) -> Option<(vk::DeviceMemory, u64)> {
    let mut fences = fences();
    let fences = fences.get();
    if fences.mapped.contains(&memory.as_raw()) {
        return None;
    }
    let buffer = fences.buffers.get_mut(&buffer.as_raw())?;
    let own = buffer.size.next_multiple_of(PAGE);
    let bytes = own + 2 * PAGE;
    // SAFETY: new pages, and the device's functions with structures for them.
    unsafe {
        let start = libc::mmap(
            ptr::null_mut(),
            bytes,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        assert_ne!(start, libc::MAP_FAILED, "no address space left");
        let first = start.byte_add(PAGE);
        let opened = libc::mprotect(first, own, libc::PROT_READ | libc::PROT_WRITE);
        assert_eq!(opened, 0, "no pages left to open");
        if own <= FILL_MOST {
            ptr::write_bytes(first.cast::<u8>(), FILL, own);
        }
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlagBits::HOST_ALLOCATION_EXT)
            .host_pointer(first);
        let mut address =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(own as u64)
            .push(&mut import)
            .push(&mut address);
        let allocate: vk::PFN_vkAllocateMemory = transmute(of_device(device, c"vkAllocateMemory"));
        let mut memory = vk::DeviceMemory::null();
        let result = allocate(device, &raw const info, ptr::null(), &raw mut memory);
        assert_eq!(result, vk::Result::SUCCESS, "the driver takes host memory");
        let offset = (own - buffer.size) / ALIGN * ALIGN;
        buffer.pages = Some(Pages {
            memory,
            start: start as usize,
            bytes,
            at: first as usize + offset,
        });
        Some((memory, offset as u64))
    }
}

unsafe extern "system" fn bind_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    // SAFETY: the caller's arguments, or pages of the buffer's own in place of its memory.
    unsafe {
        let (memory, offset) = fence(device, buffer, memory).unwrap_or((memory, offset));
        let bind: vk::PFN_vkBindBufferMemory = transmute(of_device(device, c"vkBindBufferMemory"));
        bind(device, buffer, memory, offset)
    }
}

unsafe extern "system" fn bind_buffers(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    // SAFETY: as in `bind_buffer`.
    unsafe {
        let mut infos = std::slice::from_raw_parts(infos, count as usize).to_vec();
        for info in &mut infos {
            if let Some((memory, offset)) = fence(device, info.buffer, info.memory) {
                (info.memory, info.memory_offset) = (memory, offset);
            }
        }
        let bind: vk::PFN_vkBindBufferMemory2 =
            transmute(of_device(device, c"vkBindBufferMemory2"));
        bind(device, count, infos.as_ptr())
    }
}

unsafe extern "system" fn bind_sparse(
    queue: vk::Queue,
    count: u32,
    infos: *const vk::BindSparseInfo<'_>,
    signals: vk::Fence,
) -> vk::Result {
    // SAFETY: the caller's arguments, handed on, and the slices they name. A queue has its device's
    // table.
    unsafe {
        let device = next(table(queue)).device;
        let bind: vk::PFN_vkQueueBindSparse = transmute(of_device(device, c"vkQueueBindSparse"));
        let result = bind(queue, count, infos, signals);
        if result != vk::Result::SUCCESS {
            return result;
        }
        let mut unbound = Vec::new();
        for info in std::slice::from_raw_parts(infos, count as usize) {
            for of in slice(info.p_buffer_binds, info.buffer_bind_count) {
                let mut fences = fences();
                let buffer = fences.get().buffers.get(&of.buffer.as_raw());
                let start = buffer.and_then(|b| b.range).expect("a sparse buffer");
                let binds = slice(of.p_binds, of.bind_count).iter();
                let gone = binds.filter(|b| b.memory == vk::DeviceMemory::null());
                unbound.extend(gone.map(|b| (start + b.resource_offset as usize, b.size as usize)));
            }
        }
        if !unbound.is_empty() {
            // The driver opens the pages as the queue comes to the unbind.
            let wait: vk::PFN_vkQueueWaitIdle = transmute(of_device(device, c"vkQueueWaitIdle"));
            let waited = wait(queue);
            assert_eq!(waited, vk::Result::SUCCESS, "the queue unbinds");
        }
        for (at, size) in unbound {
            close(at, size);
        }
        result
    }
}

/// The `count` values at `at`, which may be null for none.
///
/// # Safety
///
/// As for [`std::slice::from_raw_parts`] where there are any.
unsafe fn slice<'a, T>(at: *const T, count: u32) -> &'a [T] {
    if count == 0 {
        return &[];
    }
    // SAFETY: as the caller promises.
    unsafe { std::slice::from_raw_parts(at, count as usize) }
}

unsafe extern "system" fn destroy_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    // Without its pages first, so that the address of a buffer made next isn't its.
    let gone = fences().get().buffers.remove(&buffer.as_raw());
    // SAFETY: the caller's arguments, and the pages of a buffer that is gone.
    unsafe {
        let destroy: vk::PFN_vkDestroyBuffer = transmute(of_device(device, c"vkDestroyBuffer"));
        destroy(device, buffer, alloc);
        let Some(gone) = gone else { return };
        let Some(p) = &gone.pages else { return };
        let open = (p.start + PAGE) as *mut c_void;
        let own = p.bytes - 2 * PAGE;
        if own <= FILL_MOST {
            let end = p.at + gone.size;
            let rest = std::slice::from_raw_parts(end as *const u8, p.start + PAGE + own - end);
            if let Some(i) = rest.iter().position(|&b| b != FILL) {
                quit(&format!(
                    "memory fault: {} of {} bytes was written {i} bytes past its end",
                    described(&gone.name),
                    gone.size
                ));
            }
        }
        let free: vk::PFN_vkFreeMemory = transmute(of_device(device, c"vkFreeMemory"));
        free(device, p.memory, ptr::null());
        libc::madvise(open, own, libc::MADV_DONTNEED);
        libc::mprotect(open, own, libc::PROT_NONE);
        let mut fences = fences();
        let closed = &mut fences.get().closed;
        closed.push_back(gone);
        if closed.len() > CLOSED
            && let Some(Buffer { pages: Some(p), .. }) = closed.pop_front()
        {
            libc::munmap(p.start as *mut c_void, p.bytes);
        }
    }
}

unsafe extern "system" fn map(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    flags: vk::MemoryMapFlags,
    out: *mut *mut c_void,
) -> vk::Result {
    fences().get().mapped.insert(memory.as_raw());
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let map: vk::PFN_vkMapMemory = transmute(of_device(device, c"vkMapMemory"));
        map(device, memory, offset, size, flags, out)
    }
}

unsafe extern "system" fn map2(
    device: vk::Device,
    info: *const vk::MemoryMapInfo<'_>,
    out: *mut *mut c_void,
) -> vk::Result {
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        fences().get().mapped.insert((*info).memory.as_raw());
        let map: vk::PFN_vkMapMemory2 = transmute(of_device(device, c"vkMapMemory2"));
        map(device, info, out)
    }
}

unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let allocate: vk::PFN_vkAllocateMemory = transmute(of_device(device, c"vkAllocateMemory"));
        let result = allocate(device, info, alloc, out);
        let mut next = (*info).p_next.cast::<vk::BaseInStructure<'_>>();
        while let Some(s) = next.as_ref() {
            if result == vk::Result::SUCCESS
                && s.s_type == vk::StructureType::IMPORT_MEMORY_HOST_POINTER_INFO_EXT
            {
                fences().get().mapped.insert((*out).as_raw());
            }
            next = s.p_next;
        }
        if result == vk::Result::SUCCESS && !fences().get().mapped.contains(&(*out).as_raw()) {
            litter(device, *out, (*info).allocation_size);
        }
        result
    }
}

/// Fills new memory, which this driver hands out zeroed and others don't, with [`FILL`] for the
/// images and the buffers without pages of their own in it. Only its start: the driver takes
/// memory from the system as it is written, and the larger blocks are rarely used to their end.
///
/// # Safety
///
/// `memory` is new, `size` bytes, and of a type the host can map, as all of this driver's are.
unsafe fn litter(device: vk::Device, memory: vk::DeviceMemory, size: vk::DeviceSize) {
    // SAFETY: as above; the mapping holds the whole allocation.
    unsafe {
        let map: vk::PFN_vkMapMemory = transmute(of_device(device, c"vkMapMemory"));
        let unmap: vk::PFN_vkUnmapMemory = transmute(of_device(device, c"vkUnmapMemory"));
        let mut at = MaybeUninit::uninit();
        let flags = vk::MemoryMapFlags::empty();
        if map(device, memory, 0, size, flags, at.as_mut_ptr()) == vk::Result::SUCCESS {
            at.assume_init()
                .cast::<u8>()
                .write_bytes(FILL, size.min(64 << 20) as usize);
            unmap(device, memory);
        }
    }
}

unsafe extern "system" fn free(
    device: vk::Device,
    memory: vk::DeviceMemory,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    fences().get().mapped.remove(&memory.as_raw());
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let free: vk::PFN_vkFreeMemory = transmute(of_device(device, c"vkFreeMemory"));
        free(device, memory, alloc);
    }
}

unsafe extern "system" fn set_name(
    device: vk::Device,
    info: *const vk::DebugUtilsObjectNameInfoEXT<'_>,
) -> vk::Result {
    // SAFETY: the caller's arguments, handed on.
    unsafe {
        let named = &*info;
        if named.object_type == vk::ObjectType::BUFFER
            && !named.p_object_name.is_null()
            && let Some(b) = fences().get().buffers.get_mut(&named.object_handle)
        {
            b.name = CStr::from_ptr(named.p_object_name)
                .to_string_lossy()
                .into_owned();
        }
        let set: vk::PFN_vkSetDebugUtilsObjectNameEXT =
            transmute(of_device(device, c"vkSetDebugUtilsObjectNameEXT"));
        set(device, info)
    }
}

fn described(name: &str) -> String {
    match name {
        "" => "a buffer without a name".into(),
        name => format!("buffer {name:?}"),
    }
}

/// Ends the process, saying `why`.
#[expect(clippy::print_stderr, reason = "nothing else says it")]
fn quit(why: &str) -> ! {
    eprintln!("{why}");
    std::process::abort()
}

/// Says which buffer an access at `address` missed.
fn explain(address: usize) -> Option<String> {
    // Another thread that faulted may hold them as it says so, or this one, which must not wait
    // for itself forever.
    let fences = (0..1000).find_map(|_| match FENCES.try_lock() {
        Ok(f) => Some(f),
        Err(TryLockError::Poisoned(f)) => Some(f.into_inner()),
        Err(TryLockError::WouldBlock) => {
            std::thread::sleep(Duration::from_millis(1));
            None
        }
    })?;
    let fences = fences.as_ref()?;
    let unbound = fences.buffers.values().find_map(|b| {
        let offset = address.checked_sub(b.range?)?;
        (offset < b.size).then_some((b, offset))
    });
    if let Some((b, offset)) = unbound {
        return Some(format!(
            "memory fault: {} of {} bytes is used at byte {offset}, where no memory is bound",
            described(&b.name),
            b.size
        ));
    }
    let holds = |b: &&Buffer| b.pages.as_ref().is_some_and(|p| p.holds(address));
    let live = fences.buffers.values().find(holds);
    let of = live.or_else(|| fences.closed.iter().rev().find(holds))?;
    let at = of.pages.as_ref()?.at;
    let mut out = format!("memory fault: {}", described(&of.name));
    let _ = match address.checked_sub(at) {
        _ if live.is_none() => write!(out, ", which was destroyed, is used"),
        Some(offset) => write!(out, " of {} bytes is used at byte {offset}", of.size),
        None => write!(out, " is used {} bytes before its start", at - address),
    };
    Some(out)
}

static mut BEFORE: MaybeUninit<libc::sigaction> = MaybeUninit::uninit();

unsafe extern "C" fn fault(signal: c_int, info: *mut libc::siginfo_t, context: *mut c_void) {
    // SAFETY: the kernel's arguments. The process ends here if the address is a buffer's; else the
    // handler before this one gets the fault, once the access is tried again.
    unsafe {
        let _ = (signal, context);
        if let Some(why) = explain((*info).si_addr() as usize) {
            quit(&why);
        }
        libc::sigaction(libc::SIGSEGV, (&raw const BEFORE).cast(), ptr::null_mut());
    }
}

/// Has this process say what it missed when it ends at a fence.
pub(crate) fn watch() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: a handler with the arguments SA_SIGINFO gives, set once.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = fault as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigaction(libc::SIGSEGV, &raw const action, (&raw mut BEFORE).cast());
        }
    });
}
