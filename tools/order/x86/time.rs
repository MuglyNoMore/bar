#[repr(align(64))]
struct Room([u8; 65536]);
fn tick() -> f64 {
    unsafe { std::arch::x86_64::_rdtsc() as f64 }
}
/// Cycles for each tick of the clock, by a chain of additions.
fn per_tick() -> f64 {
    let mut best = f64::MAX;
    for _ in 0..50 {
        let t = tick();
        unsafe { std::arch::asm!("2:", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1", "dec {n}", "jnz 2b", n = inout(reg) 5000u64 => _, x = inout(reg) 0u64 => _); }
        best = best.min(tick() - t);
    }
    40000. / best
}
#[cfg(windows)]
fn pin(core: usize) {
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    unsafe {
        SetThreadPriority(GetCurrentThread(), 2);
        SetThreadAffinityMask(GetCurrentThread(), 1 << core);
    }
}
#[cfg(not(windows))]
fn pin(core: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut mask = [0u64; 16];
    mask[core / 64] = 1 << (core % 64);
    unsafe { sched_setaffinity(0, 128, mask.as_ptr()) };
}
/// The least cycles a batch of each loop, all by turns.
fn main() {
    pin(std::env::args().nth(1).unwrap().parse().unwrap());
    let (mut z, table, mut beside) = (Box::new(Room([0; 65536])), Box::new(Room([0; 65536])), Box::new(Room([0; 65536])));
    let mut best = vec![f64::MAX; ALL.len()];
    let mut clock = 0f64;
    for _ in 0..40 {
        clock = clock.max(per_tick());
        for (best, f) in best.iter_mut().zip(ALL) {
            for _ in 0..4 {
                let t = tick();
                for _ in 0..3 {
                    unsafe { f(z.0.as_mut_ptr(), table.0.as_ptr(), BATCHES, beside.0.as_mut_ptr()) };
                }
                *best = best.min(tick() - t);
            }
        }
    }
    best.iter().for_each(|b| println!("{:.2}", b * clock / 3. / BATCHES as f64));
}
