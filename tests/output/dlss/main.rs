//! DLSS on an orr device, whose queues bind descriptor heaps in every list: ray reconstruction and
//! frame generation, on the Render queue and on the render thread's compute queue.
#![cfg(all(feature = "dlss", not(target_vendor = "apple")))]

mod fg;
mod rr;
