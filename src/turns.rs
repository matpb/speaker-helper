//! Incremental per-slot hysteresis that yields finalised pieces of speech.

/// One finalised piece of one speaker slot, in seconds from the first sample received.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub slot: u32,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug)]
struct Slot {
    open: bool,
    piece_start: i64,
}

pub struct Pieces {
    slots: Vec<Slot>,
    onset: f32,
    offset: f32,
    spf: f64,
}

impl Pieces {
    pub fn new(n_slots: usize, onset: f32, offset: f32, sec_per_frame: f64) -> Self {
        Pieces {
            slots: vec![Slot { open: false, piece_start: 0 }; n_slots],
            onset,
            offset,
            spf: sec_per_frame,
        }
    }

    fn piece(&self, slot: usize, start: i64, end: i64, out: &mut Vec<Turn>) {
        if end > start {
            out.push(Turn {
                slot: slot as u32,
                start: start as f64 * self.spf,
                end: end as f64 * self.spf,
            });
        }
    }

    fn sorted(mut v: Vec<Turn>) -> Vec<Turn> {
        v.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.slot.cmp(&b.slot))
        });
        v
    }

    /// probs: frame-major rows for frames [first_frame, first_frame + rows).
    /// Returns the pieces finalised by these frames, sorted by (start, slot).
    pub fn push(&mut self, first_frame: i64, probs: &[f32]) -> Vec<Turn> {
        self.push_masks(first_frame, probs).0
    }

    /// Like `push`, plus one bit mask per row: bit k is set when slot k is active in that frame
    /// (open after the frame's hysteresis step). At most 32 slots.
    pub fn push_masks(&mut self, first_frame: i64, probs: &[f32]) -> (Vec<Turn>, Vec<u32>) {
        let n = self.slots.len();
        if n == 0 || probs.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let rows = probs.len() / n;
        let mut out = Vec::new();
        let mut masks = Vec::with_capacity(rows);
        for r in 0..rows {
            let f = first_frame + r as i64;
            let mut mask = 0u32;
            for k in 0..n {
                let p = probs[r * n + k];
                if self.slots[k].open {
                    if p < self.offset {
                        let start = self.slots[k].piece_start;
                        self.slots[k].open = false;
                        self.piece(k, start, f, &mut out);
                    }
                } else if p > self.onset {
                    self.slots[k].open = true;
                    self.slots[k].piece_start = f;
                }
                if self.slots[k].open && k < 32 {
                    mask |= 1 << k;
                }
            }
            masks.push(mask);
        }
        let end = first_frame + rows as i64;
        for k in 0..n {
            if self.slots[k].open {
                let start = self.slots[k].piece_start;
                self.slots[k].piece_start = end;
                self.piece(k, start, end, &mut out);
            }
        }
        (Self::sorted(out), masks)
    }

    /// End of stream at total_frames: closes open spans.
    pub fn finish(&mut self, total_frames: i64) -> Vec<Turn> {
        let mut out = Vec::new();
        for k in 0..self.slots.len() {
            if self.slots[k].open {
                let start = self.slots[k].piece_start;
                self.slots[k].open = false;
                self.piece(k, start, total_frames, &mut out);
            }
        }
        Self::sorted(out)
    }
}

/// Joins adjacent pieces of one slot (a piece ending where the next one starts) into whole turns,
/// sorted by (start, slot).
pub fn join(turns: &[Turn]) -> Vec<Turn> {
    let mut sorted = turns.to_vec();
    sorted.sort_by(|a, b| a.slot.cmp(&b.slot).then(a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal)));
    let mut out: Vec<Turn> = Vec::new();
    for t in sorted {
        match out.last_mut() {
            Some(last) if last.slot == t.slot && (last.end - t.start).abs() < 1e-9 => last.end = t.end,
            _ => out.push(t),
        }
    }
    Pieces::sorted(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole-array reference, same rules as the bake-off driver.
    fn reference(p: &[f32], onset: f32, offset: f32) -> Vec<(i64, i64)> {
        let mut spans = Vec::new();
        let mut pos = 0usize;
        loop {
            let Some(start) = (pos..p.len()).find(|&i| p[i] > onset) else { break };
            match ((start + 1)..p.len()).find(|&i| p[i] < offset) {
                None => {
                    spans.push((start as i64, p.len() as i64));
                    break;
                }
                Some(end) => {
                    spans.push((start as i64, end as i64));
                    pos = end + 1;
                }
            }
        }
        spans
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            (self.next() % 1000) as f32 / 1000.0
        }
    }

    #[test]
    fn example_from_the_protocol() {
        let mut p = Pieces::new(1, 0.5, 0.5, 0.08);
        let a = p.push(0, &[0.1, 0.9, 0.9]);
        assert_eq!(a.len(), 1);
        assert_eq!((a[0].slot, a[0].start, a[0].end), (0, 1.0 * 0.08, 3.0 * 0.08));
        let b = p.push(3, &[0.9, 0.2, 0.1]);
        assert_eq!(b.len(), 1);
        assert_eq!((b[0].start, b[0].end), (3.0 * 0.08, 4.0 * 0.08));
        assert!(p.finish(6).is_empty());
    }

    #[test]
    fn random_batches_equal_whole_array_hysteresis() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for case in 0..300 {
            let n_slots = 1 + (rng.next() % 4) as usize;
            let frames = (rng.next() % 400) as usize;
            let (onset, offset) = if case % 3 == 0 { (0.6, 0.4) } else if case % 3 == 1 { (0.5, 0.5) } else { (0.4, 0.6) };
            let mut probs = vec![0f32; frames * n_slots];
            let mut level = vec![0.0f32; n_slots];
            for f in 0..frames {
                for k in 0..n_slots {
                    if rng.next() % 5 == 0 {
                        level[k] = rng.unit();
                    }
                    probs[f * n_slots + k] = if rng.next() % 4 == 0 { rng.unit() } else { level[k] };
                }
            }
            let mut pieces = Pieces::new(n_slots, onset, offset, 1.0);
            let mut got: Vec<Turn> = Vec::new();
            let mut at = 0usize;
            while at < frames {
                let take = 1 + (rng.next() % 37) as usize;
                let end = (at + take).min(frames);
                got.extend(pieces.push(at as i64, &probs[at * n_slots..end * n_slots]));
                at = end;
            }
            got.extend(pieces.finish(frames as i64));
            for k in 0..n_slots {
                let col: Vec<f32> = (0..frames).map(|f| probs[f * n_slots + k]).collect();
                let want = reference(&col, onset, offset);
                let mut mine: Vec<Turn> = got.iter().filter(|t| t.slot as usize == k).cloned().collect();
                mine.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
                let mut joined: Vec<(i64, i64)> = Vec::new();
                for t in &mine {
                    let (s, e) = (t.start as i64, t.end as i64);
                    assert!(e > s);
                    match joined.last_mut() {
                        Some(last) if last.1 == s => last.1 = e,
                        _ => joined.push((s, e)),
                    }
                }
                // the reference never joins spans that touch, but a closing frame separates them
                assert_eq!(joined, want, "case {case} slot {k}");
            }
        }
    }

    #[test]
    fn masks_follow_the_same_hysteresis() {
        let mut p = Pieces::new(2, 0.5, 0.5, 1.0);
        let (_, masks) = p.push_masks(0, &[0.1, 0.9, 0.9, 0.9, 0.2, 0.9, 0.9, 0.1]);
        assert_eq!(masks, vec![0b10, 0b11, 0b10, 0b01]);
    }

    #[test]
    fn join_merges_adjacent_pieces_of_one_slot() {
        let t = |slot, start, end| Turn { slot, start, end };
        let joined = join(&[t(1, 0.0, 1.0), t(0, 0.5, 1.5), t(0, 1.5, 2.0), t(1, 1.0, 1.2), t(1, 1.3, 2.0)]);
        assert_eq!(joined, vec![t(1, 0.0, 1.2), t(0, 0.5, 2.0), t(1, 1.3, 2.0)]);
    }

    #[test]
    fn closing_frame_cannot_reopen() {
        let mut p = Pieces::new(1, 0.4, 0.6, 1.0);
        let mut got = p.push(0, &[0.9, 0.5, 0.5]);
        got.extend(p.finish(3));
        let spans: Vec<(f64, f64)> = got.iter().map(|t| (t.start, t.end)).collect();
        assert_eq!(spans, vec![(0.0, 1.0), (2.0, 3.0)]);
    }

    #[test]
    fn pieces_are_sorted_and_zero_length_dropped() {
        let mut p = Pieces::new(2, 0.5, 0.5, 1.0);
        let out = p.push(0, &[0.0, 0.9, 0.9, 0.9, 0.0, 0.0]);
        assert_eq!(out.len(), 2);
        assert!(out[0].start <= out[1].start);
        assert!(p.push(3, &[0.0, 0.0]).iter().all(|t| t.end > t.start));
    }
}
