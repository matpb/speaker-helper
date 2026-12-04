//! Single-talker audio per speaker slot: exclusive runs trimmed 0.1 s at both ends, runs under 0.3 s
//! dropped, the first 60 s kept for checkpoints and the longest runs (up to 60 s) kept for the pool.
//! Frames are 10 ms (160 samples); a frame is exclusive for slot k when only slot k is active in it.

pub const SAMPLE_RATE: usize = 16_000;
pub const FRAME_SAMPLES: usize = 160;
/// Checkpoint lengths in seconds.
pub const CHECKPOINTS: [usize; 5] = [5, 10, 20, 30, 60];
const TRIM: i64 = 10;
const MIN_FRAMES: i64 = 30;
const CAP: usize = 60 * SAMPLE_RATE;

/// A checkpoint a slot has just reached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reached {
    pub slot: usize,
    pub secs: usize,
}

struct Run {
    start: i64,
    end: i64,
    emitted: i64,
    /// Audio from frame start + TRIM on, at most CAP samples.
    audio: Vec<f32>,
}

struct Cand {
    start_sample: usize,
    len: usize,
    audio: Vec<f32>,
}

#[derive(Default)]
struct SlotState {
    run: Option<Run>,
    first: Vec<f32>,
    reached: usize,
    cands: Vec<Cand>,
    pool_version: u64,
}

pub struct Single {
    slots: Vec<SlotState>,
    audio: Vec<f32>,
    audio_base: usize,
    next_frame: i64,
}

impl Single {
    pub fn new(n_slots: usize) -> Self {
        Single { slots: (0..n_slots).map(|_| SlotState::default()).collect(), audio: Vec::new(), audio_base: 0, next_frame: 0 }
    }

    pub fn feed_audio(&mut self, samples: &[f32]) {
        self.audio.extend_from_slice(samples);
    }

    fn total_samples(&self) -> usize {
        self.audio_base + self.audio.len()
    }

    fn frame_audio(&self, f: i64) -> &[f32] {
        let a = (f as usize * FRAME_SAMPLES).saturating_sub(self.audio_base).min(self.audio.len());
        let b = (a + FRAME_SAMPLES).min(self.audio.len());
        &self.audio[a..b]
    }

    /// Frames [first_frame, first_frame + masks.len()) with their active-slot masks. Frames must be contiguous.
    pub fn feed_frames(&mut self, first_frame: i64, masks: &[u32]) -> Vec<Reached> {
        assert_eq!(first_frame, self.next_frame, "frames must be contiguous");
        let mut reached = Vec::new();
        for (i, &mask) in masks.iter().enumerate() {
            let f = first_frame + i as i64;
            for k in 0..self.slots.len() {
                if mask == 1u32 << k {
                    if self.slots[k].run.is_none() {
                        self.slots[k].run = Some(Run { start: f, end: f, emitted: f + TRIM, audio: Vec::new() });
                    }
                    let keep = f >= self.slots[k].run.as_ref().unwrap().start + TRIM;
                    let chunk: Vec<f32> = if keep { self.frame_audio(f).to_vec() } else { Vec::new() };
                    let run = self.slots[k].run.as_mut().unwrap();
                    run.end = f + 1;
                    let room = CAP.saturating_sub(run.audio.len());
                    run.audio.extend_from_slice(&chunk[..chunk.len().min(room)]);
                } else if self.slots[k].run.is_some() {
                    self.close(k, f, &mut reached);
                }
            }
        }
        self.next_frame = first_frame + masks.len() as i64;
        let drop_n = (self.next_frame as usize * FRAME_SAMPLES).saturating_sub(self.audio_base).min(self.audio.len());
        self.audio.drain(..drop_n);
        self.audio_base += drop_n;
        for k in 0..self.slots.len() {
            self.emit_prefix(k, &mut reached);
        }
        reached
    }

    /// End of input: closes the open runs at the last frame seen.
    pub fn finish(&mut self) -> Vec<Reached> {
        let mut reached = Vec::new();
        for k in 0..self.slots.len() {
            if self.slots[k].run.is_some() {
                self.close(k, self.next_frame, &mut reached);
            }
        }
        reached
    }

    fn append_first(&mut self, k: usize, chunk: &[f32], reached: &mut Vec<Reached>) {
        let s = &mut self.slots[k];
        let room = CAP.saturating_sub(s.first.len());
        s.first.extend_from_slice(&chunk[..chunk.len().min(room)]);
        while s.reached < CHECKPOINTS.len() && s.first.len() >= CHECKPOINTS[s.reached] * SAMPLE_RATE {
            reached.push(Reached { slot: k, secs: CHECKPOINTS[s.reached] });
            s.reached += 1;
        }
    }

    /// Final part of an open run: its frames up to current end minus TRIM, once that trimmed prefix is long enough.
    fn emit_prefix(&mut self, k: usize, reached: &mut Vec<Reached>) {
        let Some(run) = self.slots[k].run.as_mut() else { return };
        let to = run.end - TRIM;
        if to - (run.start + TRIM) < MIN_FRAMES || to <= run.emitted {
            return;
        }
        let a = ((run.emitted - (run.start + TRIM)) as usize * FRAME_SAMPLES).min(run.audio.len());
        let b = ((to - (run.start + TRIM)) as usize * FRAME_SAMPLES).min(run.audio.len());
        let chunk = run.audio[a..b].to_vec();
        run.emitted = to;
        self.append_first(k, &chunk, reached);
    }

    fn close(&mut self, k: usize, end: i64, reached: &mut Vec<Reached>) {
        let Some(mut run) = self.slots[k].run.take() else { return };
        run.end = end;
        if end - run.start - 2 * TRIM < MIN_FRAMES {
            return;
        }
        let to = end - TRIM;
        let a = (((run.emitted - (run.start + TRIM)).max(0)) as usize * FRAME_SAMPLES).min(run.audio.len());
        let b = ((to - (run.start + TRIM)) as usize * FRAME_SAMPLES).min(run.audio.len());
        if b > a {
            let chunk = run.audio[a..b].to_vec();
            self.append_first(k, &chunk, reached);
        }
        let start_sample = (run.start + TRIM) as usize * FRAME_SAMPLES;
        let stop_sample = (to as usize * FRAME_SAMPLES).min(self.total_samples());
        if stop_sample > start_sample {
            let len = stop_sample - start_sample;
            run.audio.truncate(len.min(CAP));
            self.slots[k].cands.push(Cand { start_sample, len, audio: run.audio });
            let newest = self.slots[k].cands.len() - 1;
            if self.prune(k, newest) {
                self.slots[k].pool_version += 1;
            }
        }
    }

    /// Indices of the candidates the pool uses, with the samples taken from each, longest first.
    fn select(cands: &[Cand]) -> Vec<(usize, usize)> {
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|&a, &b| cands[b].len.cmp(&cands[a].len));
        let mut taken = Vec::new();
        let mut total = 0usize;
        for j in order {
            if total >= CAP {
                break;
            }
            let take = cands[j].len.min(CAP - total);
            taken.push((j, take));
            total += take;
        }
        taken
    }

    /// Drops the candidates the pool does not use; true when candidate `newest` is among those kept.
    fn prune(&mut self, k: usize, newest: usize) -> bool {
        let keep: std::collections::BTreeSet<usize> = Self::select(&self.slots[k].cands).into_iter().map(|(j, _)| j).collect();
        let mut i = 0;
        self.slots[k].cands.retain(|_| {
            let kept = keep.contains(&i);
            i += 1;
            kept
        });
        keep.contains(&newest)
    }

    /// Counter bumped whenever the selected pool changes.
    pub fn pool_version(&self, slot: usize) -> u64 {
        self.slots[slot].pool_version
    }

    /// Length in seconds of the slot's pool audio.
    pub fn pool_secs(&self, slot: usize) -> f64 {
        let total: usize = Self::select(&self.slots[slot].cands).iter().map(|&(_, t)| t).sum();
        total as f64 / SAMPLE_RATE as f64
    }

    /// The slot's first 60 s of single-talker audio so far.
    pub fn first_audio(&self, slot: usize) -> &[f32] {
        &self.slots[slot].first
    }

    /// Audio of the largest checkpoint the slot has reached, with its length in seconds.
    pub fn largest_checkpoint(&self, slot: usize) -> Option<(usize, &[f32])> {
        let r = self.slots[slot].reached;
        if r == 0 {
            return None;
        }
        let secs = CHECKPOINTS[r - 1];
        Some((secs, &self.slots[slot].first[..secs * SAMPLE_RATE]))
    }

    pub fn checkpoint_audio(&self, slot: usize, secs: usize) -> &[f32] {
        &self.slots[slot].first[..secs * SAMPLE_RATE]
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Up to 60 s made of the slot's longest runs, in time order.
    pub fn pool(&self, slot: usize) -> Option<Vec<f32>> {
        let cands = &self.slots[slot].cands;
        let mut taken = Self::select(cands);
        if taken.is_empty() {
            return None;
        }
        taken.sort_by_key(|&(j, _)| cands[j].start_sample);
        let mut out = Vec::new();
        for (j, take) in taken {
            out.extend_from_slice(&cands[j].audio[..take]);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Whole-array port of ident_embed.py: exclusive runs, trims, stream, first probes and pool probe.
    fn reference(masks: &[u32], k: usize, x: &[f32]) -> (Vec<f32>, Vec<(usize, Vec<f32>)>, Option<Vec<f32>>) {
        let want = 1u32 << k;
        let mut segs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < masks.len() {
            if masks[i] == want {
                let s = i;
                while i < masks.len() && masks[i] == want {
                    i += 1;
                }
                let (s2, e2) = (s as i64 + 10, i as i64 - 10);
                if e2 - s2 >= 30 {
                    segs.push((s2 as usize * 160, (e2 as usize * 160).min(x.len())));
                }
            } else {
                i += 1;
            }
        }
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let mut audio = Vec::new();
        for (a, b) in segs {
            if b > a {
                audio.extend_from_slice(&x[a..b]);
                parts.push((a, b - a));
            }
        }
        let firsts = CHECKPOINTS.iter().filter(|&&l| audio.len() >= l * 16000).map(|&l| (l, audio[..l * 16000].to_vec())).collect();
        let target = 60 * 16000;
        let mut order: Vec<usize> = (0..parts.len()).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(parts[j].1));
        let (mut taken, mut total) = (Vec::new(), 0usize);
        for j in order {
            if total >= target {
                break;
            }
            let take = parts[j].1.min(target - total);
            let off: usize = parts[..j].iter().map(|p| p.1).sum();
            taken.push((parts[j].0, off, take));
            total += take;
        }
        taken.sort();
        let pool = if taken.is_empty() { None } else { Some(taken.iter().flat_map(|&(_, o, t)| audio[o..o + t].to_vec()).collect()) };
        (audio, firsts, pool)
    }

    fn random_case(rng: &mut Rng, long: bool) -> (usize, Vec<u32>, Vec<f32>) {
        let n = 1 + (rng.next() % 3) as usize;
        let frames = if long { 2000 + (rng.next() % 9000) as usize } else { (rng.next() % 800) as usize };
        let mut masks = Vec::with_capacity(frames);
        let mut cur = 0u32;
        let mut left = 0;
        let run_scale = if long { 4000 } else { 120 };
        for _ in 0..frames {
            if left == 0 {
                cur = match rng.next() % 5 {
                    0 => 0,
                    1 => (rng.next() % (1 << n)) as u32,
                    _ => 1 << (rng.next() % n as u64),
                };
                left = 1 + (rng.next() % run_scale) as usize;
            }
            left -= 1;
            masks.push(cur);
        }
        let extra = (rng.next() % 3) as usize;
        let samples = (frames * 160).saturating_sub(rng.next() as usize % 400) + extra;
        let x: Vec<f32> = (0..samples).map(|i| i as f32).collect();
        (n, masks, x)
    }

    fn run_case(rng: &mut Rng, long: bool) {
        let (n, masks, x) = random_case(rng, long);
        let mut single = Single::new(n);
        let mut events: Vec<Reached> = Vec::new();
        let (mut a, mut f) = (0usize, 0usize);
        while f < masks.len() || a < x.len() {
            let take = ((rng.next() % 40_000) as usize).min(x.len() - a);
            single.feed_audio(&x[a..a + take]);
            a += take;
            let frames_ok = (a / 160).min(masks.len());
            let step = (f + 1 + (rng.next() % 900) as usize).min(frames_ok.max(f));
            if step > f {
                events.extend(single.feed_frames(f as i64, &masks[f..step]));
                f = step;
            }
            if a >= x.len() && f < masks.len() {
                events.extend(single.feed_frames(f as i64, &masks[f..]));
                f = masks.len();
            }
        }
        events.extend(single.finish());
        for k in 0..n {
            let (audio, firsts, pool) = reference(&masks, k, &x);
            let got_first = single.first_audio(k);
            assert_eq!(got_first, &audio[..audio.len().min(60 * 16000)], "slot {k} first buffer");
            let got: Vec<usize> = events.iter().filter(|e| e.slot == k).map(|e| e.secs).collect();
            let want: Vec<usize> = firsts.iter().map(|(l, _)| *l).collect();
            assert_eq!(got, want, "slot {k} checkpoints");
            for (l, a) in &firsts {
                assert_eq!(single.checkpoint_audio(k, *l), &a[..]);
            }
            assert_eq!(single.pool(k), pool, "slot {k} pool");
        }
    }

    #[test]
    fn matches_the_reference_rules_on_random_input() {
        let mut rng = Rng(0x2545F4914F6CDD1D);
        for _ in 0..300 {
            run_case(&mut rng, false);
        }
        for _ in 0..12 {
            run_case(&mut rng, true);
        }
    }

    #[test]
    fn open_run_prefix_reaches_a_checkpoint_before_the_run_ends() {
        let mut s = Single::new(1);
        let x = vec![0.5f32; 160 * 2000];
        s.feed_audio(&x);
        let masks = vec![1u32; 2000];
        let r = s.feed_frames(0, &masks);
        assert_eq!(r.iter().map(|e| e.secs).collect::<Vec<_>>(), vec![5, 10]);
        assert_eq!(s.first_audio(0).len(), (2000 - 10 - 10) * 160);
    }

    #[test]
    fn short_runs_are_dropped_and_trimmed() {
        let mut s = Single::new(2);
        s.feed_audio(&vec![0.1; 160 * 100]);
        let mut masks = vec![0u32; 100];
        for m in masks.iter_mut().take(49) {
            *m = 1;
        }
        for m in masks.iter_mut().take(100).skip(50) {
            *m = 2;
        }
        s.feed_frames(0, &masks);
        s.finish();
        assert!(s.first_audio(0).is_empty() && s.pool(0).is_none());
        assert_eq!(s.pool(1).unwrap().len(), 30 * 160);
    }

    #[test]
    fn pool_version_moves_only_when_the_selected_pool_changes() {
        let mut s = Single::new(1);
        let run = |s: &mut Single, len: usize| {
            s.feed_audio(&vec![0.2; 160 * (len + 10)]);
            let mut masks = vec![1u32; len];
            masks.extend(vec![0u32; 10]);
            let first = s.next_frame;
            s.feed_frames(first, &masks);
        };
        assert_eq!(s.pool_version(0), 0);
        run(&mut s, 6000);
        assert_eq!(s.pool_version(0), 1);
        run(&mut s, 6000);
        assert_eq!(s.pool_version(0), 2);
        let before = s.pool(0);
        run(&mut s, 100);
        assert_eq!(s.pool_version(0), 2, "a run too short for the full pool is pruned");
        assert_eq!(s.pool(0), before);
    }
}
