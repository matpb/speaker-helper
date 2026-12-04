//! The embedding workers: each owns a sherpa-onnx extractor; jobs go in, vectors come out. The first worker
//! starts with the embedder, more are added only when pool jobs back up or at final.
use crate::sherpa::Extractor;
use crate::single::SAMPLE_RATE;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Checkpoint(usize),
    /// A pool vector, tagged with the pool version of its audio.
    Pool(u64),
}

pub struct Job {
    pub slot: usize,
    pub kind: Kind,
    pub audio: Vec<f32>,
}

pub struct Done {
    pub slot: usize,
    pub kind: Kind,
    pub speech_secs: f64,
    /// None when the job was cancelled or the model returned no usable vector.
    pub vector: Option<Vec<f32>>,
    pub epoch: u64,
}

struct Tagged {
    job: Job,
    epoch: u64,
}

#[derive(Default)]
struct Queues {
    checkpoints: VecDeque<Tagged>,
    pools: VecDeque<Tagged>,
    /// One entry per started worker: the job it is running, if any.
    running: Vec<Option<(usize, Kind)>>,
    closed: bool,
}

struct Shared {
    queues: Mutex<Queues>,
    wake: Condvar,
    epoch: AtomicU64,
    /// Workers that exist or are still loading their extractor.
    workers: AtomicUsize,
}

/// Checkpoint jobs are always taken before pool jobs.
pub struct Embedder {
    shared: Arc<Shared>,
    done_tx: Sender<Done>,
    rx: Receiver<Done>,
    inflight: usize,
    handles: Vec<JoinHandle<()>>,
}

fn work(shared: Arc<Shared>, done_tx: Sender<Done>, id: usize, extractor: Extractor) {
    loop {
        let Tagged { job, epoch } = {
            let mut q = shared.queues.lock().unwrap();
            loop {
                if let Some(t) = q.checkpoints.pop_front().or_else(|| q.pools.pop_front()) {
                    q.running[id] = Some((t.job.slot, t.job.kind));
                    break t;
                }
                if q.closed {
                    return;
                }
                q = shared.wake.wait(q).unwrap();
            }
        };
        let speech_secs = job.audio.len() as f64 / SAMPLE_RATE as f64;
        let vector = if shared.epoch.load(Ordering::SeqCst) == epoch { extractor.embed(&job.audio) } else { None };
        shared.queues.lock().unwrap().running[id] = None;
        if done_tx.send(Done { slot: job.slot, kind: job.kind, speech_secs, vector, epoch }).is_err() {
            return;
        }
    }
}

impl Embedder {
    pub fn start(extractor: Extractor) -> Embedder {
        let shared = Arc::new(Shared {
            queues: Mutex::new(Queues::default()),
            wake: Condvar::new(),
            epoch: AtomicU64::new(0),
            workers: AtomicUsize::new(1),
        });
        shared.queues.lock().unwrap().running.push(None);
        let (done_tx, rx) = channel::<Done>();
        let (worker, tx) = (shared.clone(), done_tx.clone());
        let handle = std::thread::spawn(move || work(worker, tx, 0, extractor));
        Embedder { shared, done_tx, rx, inflight: 0, handles: vec![handle] }
    }

    /// Starts one more worker that loads its own extractor; a failed load leaves the others to take its jobs.
    pub fn add_worker(&mut self, model: String, onnx_threads: i32) {
        let id = {
            let mut q = self.shared.queues.lock().unwrap();
            q.running.push(None);
            q.running.len() - 1
        };
        self.shared.workers.fetch_add(1, Ordering::SeqCst);
        let (shared, tx) = (self.shared.clone(), self.done_tx.clone());
        self.handles.push(std::thread::spawn(move || match Extractor::load_with_threads(&model, onnx_threads) {
            Ok(ex) => work(shared, tx, id, ex),
            Err(e) => {
                shared.workers.fetch_sub(1, Ordering::SeqCst);
                eprintln!("speaker-helper: extra voiceprint worker not started: {e}");
            }
        }));
    }

    pub fn workers(&self) -> usize {
        self.shared.workers.load(Ordering::SeqCst)
    }

    pub fn queued_pools(&self) -> usize {
        self.shared.queues.lock().unwrap().pools.len()
    }

    pub fn epoch(&self) -> u64 {
        self.shared.epoch.load(Ordering::SeqCst)
    }

    /// Cancels queued jobs and marks the ones in flight as stale; returns the new epoch.
    pub fn new_epoch(&mut self) -> u64 {
        self.shared.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn submit(&mut self, job: Job) {
        let epoch = self.epoch();
        let mut q = self.shared.queues.lock().unwrap();
        match job.kind {
            Kind::Checkpoint(_) => q.checkpoints.push_back(Tagged { job, epoch }),
            Kind::Pool(_) => {
                let before = q.pools.len();
                q.pools.retain(|t| t.job.slot != job.slot);
                self.inflight -= before - q.pools.len();
                q.pools.push_back(Tagged { job, epoch });
            }
        }
        drop(q);
        self.inflight += 1;
        self.shared.wake.notify_one();
    }

    /// Removes every job that has not started; returns the jobs the workers are running.
    pub fn cancel_queued(&mut self) -> Vec<(usize, Kind)> {
        let mut q = self.shared.queues.lock().unwrap();
        let n = q.checkpoints.len() + q.pools.len();
        q.checkpoints.clear();
        q.pools.clear();
        self.inflight -= n;
        q.running.iter().flatten().copied().collect()
    }

    /// Finished results of every epoch, without waiting; the caller decides what is stale.
    pub fn drain_all(&mut self) -> Vec<Done> {
        let mut out = Vec::new();
        while let Ok(d) = self.rx.try_recv() {
            self.inflight -= 1;
            out.push(d);
        }
        out
    }

    /// Waits for the next finished job, or None when no job is in flight.
    pub fn recv_one(&mut self) -> Option<Done> {
        if self.inflight == 0 {
            return None;
        }
        let d = self.rx.recv().ok()?;
        self.inflight -= 1;
        Some(d)
    }

    /// Finished results of the current epoch, without waiting.
    pub fn drain(&mut self) -> Vec<Done> {
        let mut out = Vec::new();
        while let Ok(d) = self.rx.try_recv() {
            self.inflight -= 1;
            if d.vector.is_some() && d.epoch == self.epoch() {
                out.push(d);
            }
        }
        out
    }

    /// Waits for every job submitted so far; returns the results of the current epoch.
    pub fn wait_all(&mut self) -> Vec<Done> {
        let mut out = Vec::new();
        while self.inflight > 0 {
            match self.rx.recv() {
                Ok(d) => {
                    self.inflight -= 1;
                    if d.vector.is_some() && d.epoch == self.epoch() {
                        out.push(d);
                    }
                }
                Err(_) => break,
            }
        }
        out
    }
}

impl Drop for Embedder {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queues.lock().unwrap();
            q.checkpoints.clear();
            q.pools.clear();
            q.closed = true;
        }
        self.shared.wake.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
