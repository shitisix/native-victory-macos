//! What a command buffer's `GPUStartTime`..`GPUEndTime` covers when it starts with an event wait:
//! the time it stood waiting for the event, or only the work after it. `gpu.run` (the native
//! host's profile section) sums that span, so this says whether it counts cross-queue waits.
//! `--ignored --nocapture`; Metal only.

use objc2_metal::*;
use std::time::{Duration, Instant};

#[test]
#[ignore]
fn gpu_time_of_a_buffer_that_waits_for_an_event() {
    let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
    let q = dev.newCommandQueue().expect("queue");
    let ev = dev.newSharedEvent().expect("event");
    for wait_ms in [0u64, 50] {
        let v = wait_ms + 1;
        let cb = q.commandBuffer().expect("command buffer");
        if wait_ms > 0 {
            cb.encodeWaitForEvent_value(objc2::runtime::ProtocolObject::from_ref(&*ev), v);
        }
        let e = cb.blitCommandEncoder().expect("blit");
        e.endEncoding();
        let t = Instant::now();
        cb.commit();
        if wait_ms > 0 {
            std::thread::sleep(Duration::from_millis(wait_ms));
            ev.setSignaledValue(v);
        }
        cb.waitUntilCompleted();
        println!(
            "event wait {wait_ms} ms: commit to completed {:.2} ms, GPUEnd - GPUStart {:.2} ms, kernelEnd - kernelStart {:.2} ms",
            t.elapsed().as_secs_f64() * 1e3,
            (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3,
            (cb.kernelEndTime() - cb.kernelStartTime()) * 1e3
        );
    }
}
