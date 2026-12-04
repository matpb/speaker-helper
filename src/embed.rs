//! The embedding thread: one worker owns the sherpa-onnx extractor; jobs go in, vectors come out.
use crate::sherpa::Extractor;
use crate::single::SAMPLE_RATE;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Checkpoint(usize),
    Pool,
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

pub struct Embedder {
    tx: Option<Sender<Tagged>>,
    rx: Receiver<Done>,
    epoch: Arc<AtomicU64>,
    inflight: usize,
    handle: Option<JoinHandle<()>>,
}

impl Embedder {
    pub fn start(extractor: Extractor) -> Embedder {
        let (tx, jobs) = channel::<Tagged>();
        let (done_tx, rx) = channel::<Done>();
        let epoch = Arc::new(AtomicU64::new(0));
        let worker_epoch = epoch.clone();
        let handle = std::thread::spawn(move || {
            for Tagged { job, epoch } in jobs {
                let speech_secs = job.audio.len() as f64 / SAMPLE_RATE as f64;
                let vector = if worker_epoch.load(Ordering::SeqCst) == epoch { extractor.embed(&job.audio) } else { None };
                if done_tx.send(Done { slot: job.slot, kind: job.kind, speech_secs, vector, epoch }).is_err() {
                    break;
                }
            }
        });
        Embedder { tx: Some(tx), rx, epoch, inflight: 0, handle: Some(handle) }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Cancels queued jobs and marks the ones in flight as stale; returns the new epoch.
    pub fn new_epoch(&mut self) -> u64 {
        self.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn submit(&mut self, job: Job) {
        let epoch = self.epoch();
        if let Some(tx) = &self.tx {
            if tx.send(Tagged { job, epoch }).is_ok() {
                self.inflight += 1;
            }
        }
    }

    pub fn inflight(&self) -> usize {
        self.inflight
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
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
