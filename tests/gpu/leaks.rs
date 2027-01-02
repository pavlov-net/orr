//! What an allocator reports of the memory still allocated as it ends. The report goes to the
//! process's logger, so the test has a program of its own.
#![cfg(not(target_vendor = "apple"))]

use std::sync::Mutex;

use log::{LevelFilter, Log, Metadata, Record};
use lye::vk;
use orr_gpu::{LEAK_LOG_TARGET, interop};
use orr_memory::{AllocationFlags, Allocator, AllocatorDesc, PoolDesc};
use tests::gpu::{assert_clean, device};

/// Keeps the records of the leak reports.
struct Reports(Mutex<Vec<String>>);

impl Log for Reports {
    fn enabled(&self, m: &Metadata<'_>) -> bool {
        m.target() == LEAK_LOG_TARGET
    }

    fn log(&self, r: &Record<'_>) {
        if self.enabled(r.metadata()) {
            self.0.lock().unwrap().push(r.args().to_string());
        }
    }

    fn flush(&self) {}
}

static REPORTS: Reports = Reports(Mutex::new(Vec::new()));

#[test]
fn an_allocator_that_ends_names_itself_and_what_is_still_allocated() {
    log::set_logger(&REPORTS).unwrap();
    log::set_max_level(LevelFilter::Error);
    let raw = interop::raw_device(device());
    let desc = AllocatorDesc {
        entry: raw.entry,
        instance: raw.instance,
        physical: raw.physical_device,
        device: raw.device,
        api_version: vk::API_VERSION_1_4,
        name: "the test's device",
        memory_priority: false,
    };
    // SAFETY: the device outlives the allocator and has what orr's own allocator needs.
    let allocator = unsafe { Allocator::new(&desc) }.unwrap();
    let info = vk::BufferCreateInfo::default()
        .size(4096)
        .usage(vk::BufferUsageFlags::TRANSFER_DST);
    let asked = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
    let mut needs = vk::MemoryRequirements2::default();
    // SAFETY: valid create info.
    unsafe { (raw.device).get_device_buffer_memory_requirements(&asked, &mut needs) };
    let pool = allocator
        .create_pool(&PoolDesc {
            name: "test pool",
            memory_type: needs.memory_requirements.memory_type_bits.trailing_zeros(),
            priority: 0.5,
        })
        .unwrap();
    let leaked = ["in a block", "on its own"].map(|name| {
        let flags = if name == "on its own" {
            AllocationFlags::DEDICATED
        } else {
            AllocationFlags::empty()
        };
        // SAFETY: valid create info.
        unsafe { allocator.create_buffer(pool, &info, 1, flags, name) }.unwrap()
    });
    let own = leaked[1].1.memory;

    let stats: serde_json::Value = serde_json::from_str(&allocator.stats_json(false)).unwrap();
    assert_eq!(stats["Total"]["AllocationCount"], 2, "{stats}");

    drop(allocator);
    let reports = REPORTS.0.lock().unwrap();
    let report = &reports[0];
    for named in [desc.name, "test pool", "in a block", "on its own", "4096"] {
        assert!(report.contains(named), "{named:?} is not in {report}");
    }
    // SAFETY: nothing else destroys them: the allocator has freed its blocks alone.
    unsafe {
        for (buffer, _) in &leaked {
            raw.device.destroy_buffer(*buffer, None);
        }
        raw.device.free_memory(own, None);
    }
    assert_clean();
}
