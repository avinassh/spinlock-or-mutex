/// Benchmark: std::sync::Mutex vs parking_lot::Mutex vs spin::Mutex
///
/// Models the MVCC clock critical section: increment a counter and call a
/// closure with the new timestamp while the lock is held.
///
/// Workload ratio is controlled by BEGIN_PCT (0–100): the percentage of
/// operations that are begin_ts (no-op closure). The remainder are
/// commit_ts (atomic store inside the closure, simulating Preparing(ts)
/// publish). Default is 50/50.
///
/// Thread counts 1, 2, 4, 8 show how each lock behaves under contention.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

const ITERS_PER_THREAD: u64 = 50_000;

/// Percentage of operations that are begin_ts (no-op). The rest are
/// commit_ts (atomic store in closure). Range: 0–100. Default: 50.
const BEGIN_PCT: u64 = 50;

// ---------------------------------------------------------------------------
// Clock trait
// ---------------------------------------------------------------------------

trait BenchClock: Send + Sync + 'static {
    fn get_timestamp<F: FnOnce(u64)>(&self, f: F) -> u64;
}

// ---------------------------------------------------------------------------
// std::sync::Mutex
// ---------------------------------------------------------------------------

struct StdClock {
    inner: std::sync::Mutex<u64>,
}

impl StdClock {
    fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(0),
        }
    }
}

impl BenchClock for StdClock {
    fn get_timestamp<F: FnOnce(u64)>(&self, f: F) -> u64 {
        let mut guard = self.inner.lock().unwrap();
        let ts = *guard;
        *guard += 1;
        f(ts);
        ts
    }
}

// ---------------------------------------------------------------------------
// parking_lot::Mutex  (adaptive: spins briefly, then parks the thread)
// ---------------------------------------------------------------------------

struct ParkingLotClock {
    inner: parking_lot::Mutex<u64>,
}

impl ParkingLotClock {
    fn new() -> Self {
        Self {
            inner: parking_lot::Mutex::new(0),
        }
    }
}

impl BenchClock for ParkingLotClock {
    fn get_timestamp<F: FnOnce(u64)>(&self, f: F) -> u64 {
        let mut guard = self.inner.lock();
        let ts = *guard;
        *guard += 1;
        f(ts);
        ts
    }
}

// ---------------------------------------------------------------------------
// spin::Mutex  (pure busy-wait spinlock, no syscall)
// ---------------------------------------------------------------------------

struct SpinClock {
    inner: spin::Mutex<u64>,
}

impl SpinClock {
    fn new() -> Self {
        Self {
            inner: spin::Mutex::new(0),
        }
    }
}

impl BenchClock for SpinClock {
    fn get_timestamp<F: FnOnce(u64)>(&self, f: F) -> u64 {
        let mut guard = self.inner.lock();
        let ts = *guard;
        *guard += 1;
        f(ts);
        ts
    }
}

// ---------------------------------------------------------------------------
// Workload runner
// ---------------------------------------------------------------------------

/// `begin_pct`: percentage (0–100) of iterations that are begin_ts (no-op).
/// The remaining `100 - begin_pct` percent are commit_ts (atomic store).
fn run_clock_bench<C: BenchClock>(
    clock: Arc<C>,
    num_threads: usize,
    begin_pct: u64,
) -> std::time::Duration {
    assert!(begin_pct <= 100, "begin_pct must be in range 0–100");

    // Simulates the Preparing(ts) store that happens inside the commit closure.
    let preparing_ts = Arc::new(AtomicU64::new(0));

    let start = Instant::now();
    let handles: Vec<_> = (0..num_threads)
        .map(|_| {
            let clock = clock.clone();
            let preparing_ts = preparing_ts.clone();
            std::thread::spawn(move || {
                for i in 0..ITERS_PER_THREAD {
                    if i % 100 < begin_pct {
                        // begin_ts: no side-effect needed
                        clock.get_timestamp(|_| {});
                    } else {
                        // commit_ts: atomically pair ts with Preparing state
                        clock.get_timestamp(|ts| {
                            preparing_ts.store(ts, Ordering::Release);
                        });
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
    start.elapsed()
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

fn bench_clocks(c: &mut Criterion) {
    let group_name = format!("clock/begin-{BEGIN_PCT}pct");
    let mut group = c.benchmark_group(group_name);

    for num_threads in [1, 2, 4, 8] {
        let total_ops = ITERS_PER_THREAD * num_threads as u64;
        group.throughput(Throughput::Elements(total_ops));

        group.bench_with_input(
            BenchmarkId::new("std-mutex", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        let clock = Arc::new(StdClock::new());
                        total += run_clock_bench(clock, num_threads, BEGIN_PCT);
                    }
                    total
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("parking-lot-mutex", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        let clock = Arc::new(ParkingLotClock::new());
                        total += run_clock_bench(clock, num_threads, BEGIN_PCT);
                    }
                    total
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("spin-mutex", num_threads),
            &num_threads,
            |b, &num_threads| {
                b.iter_custom(|iters| {
                    let mut total = std::time::Duration::ZERO;
                    for _ in 0..iters {
                        let clock = Arc::new(SpinClock::new());
                        total += run_clock_bench(clock, num_threads, BEGIN_PCT);
                    }
                    total
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_clocks);
criterion_main!(benches);
