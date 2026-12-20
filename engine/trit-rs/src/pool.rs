//! Minimal persistent thread pool (std only).
//!
//! A matvec on a 2048x2048 ternary matrix takes tens of microseconds, so spawning threads per call
//! (std::thread::scope) would cost more than the work. Workers spin on a generation counter for a short
//! while after each job (so back-to-back matvecs of a decode step see ~1 us dispatch latency) and then park
//! on a condvar so an idle pool does not burn CPU.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    gen: AtomicUsize,
    acks: AtomicUsize,
    sleepers: AtomicUsize,
    quit: AtomicBool,
    job: UnsafeCell<Option<Job>>,
    lock: Mutex<()>,
    cv: Condvar,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    n: usize,
    sh: Arc<Shared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    busy: Mutex<()>,
}

const SPIN: Duration = Duration::from_micros(300);

impl Pool {
    /// Pool with `n` participants: the calling thread + `n-1` workers.
    pub fn new(n: usize) -> Pool {
        let n = n.max(1);
        let sh = Arc::new(Shared {
            gen: AtomicUsize::new(0),
            acks: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        });
        let handles = (1..n)
            .map(|tid| {
                let sh = sh.clone();
                std::thread::Builder::new()
                    .name(format!("trit-{tid}"))
                    .spawn(move || worker(sh, tid))
                    .unwrap()
            })
            .collect();
        Pool { n, sh, handles, busy: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.n
    }

    /// Run `f(tid)` for tid in 0..n (tid 0 on the calling thread); returns when all are done.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.n == 1 {
            f(0);
            return;
        }
        let _g = self.busy.lock().unwrap();
        let sh = &*self.sh;
        // SAFETY: lifetime erased; we do not return until every worker has acknowledged this generation,
        // and workers only dereference the job between observing the new generation and acknowledging it.
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) };
        unsafe { *sh.job.get() = Some(job) };
        sh.acks.store(0, SeqCst);
        sh.gen.fetch_add(1, SeqCst);
        if sh.sleepers.load(SeqCst) > 0 {
            let _l = sh.lock.lock().unwrap();
            sh.cv.notify_all();
        }
        f(0);
        while sh.acks.load(Acquire) != self.n - 1 {
            std::hint::spin_loop();
        }
    }
}

fn worker(sh: Arc<Shared>, tid: usize) {
    let mut seen = 0usize;
    loop {
        let t0 = Instant::now();
        let mut spins = 0u32;
        let mut g = sh.gen.load(Acquire);
        while g == seen {
            if sh.quit.load(Relaxed) {
                return;
            }
            std::hint::spin_loop();
            spins += 1;
            if spins % 256 == 0 && t0.elapsed() > SPIN {
                let mut l = sh.lock.lock().unwrap();
                sh.sleepers.fetch_add(1, SeqCst);
                while sh.gen.load(SeqCst) == seen && !sh.quit.load(SeqCst) {
                    l = sh.cv.wait(l).unwrap();
                }
                sh.sleepers.fetch_sub(1, SeqCst);
                drop(l);
            }
            g = sh.gen.load(Acquire);
        }
        if sh.quit.load(Relaxed) {
            return;
        }
        seen = g;
        let job = unsafe { (*sh.job.get()).unwrap() };
        unsafe { (*job)(tid) };
        sh.acks.fetch_add(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.quit.store(true, SeqCst);
        {
            let _l = self.sh.lock.lock().unwrap();
            self.sh.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Process-wide pools, one per thread count (created on first use).
pub fn pool(n: usize) -> Arc<Pool> {
    static POOLS: OnceLock<Mutex<Vec<Option<Arc<Pool>>>>> = OnceLock::new();
    let m = POOLS.get_or_init(|| Mutex::new(Vec::new()));
    let mut v = m.lock().unwrap();
    let n = n.max(1);
    if v.len() <= n {
        v.resize(n + 1, None);
    }
    v[n].get_or_insert_with(|| Arc::new(Pool::new(n))).clone()
}

#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}

/// Split `rows` into dynamically scheduled chunks (so slower E-cores just take fewer chunks) and call
/// `f(r0, r1)` for each chunk on the pool.
pub fn par_rows(pool: &Pool, rows: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let n = pool.threads();
    if n == 1 {
        f(0, rows);
        return;
    }
    let chunk = (rows / (n * 4)).clamp(16, 512).next_multiple_of(8);
    let next = AtomicUsize::new(0);
    pool.run(&|_tid| loop {
        let r0 = next.fetch_add(chunk, Relaxed);
        if r0 >= rows {
            break;
        }
        f(r0, (r0 + chunk).min(rows));
    });
}
