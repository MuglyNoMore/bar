//! What was written to an output device last.

/// The last `room` frames that were written, for a device that throws away what it holds when it is stopped.
pub struct Written {
    /// Bytes in a frame.
    pub frame: usize,
    room: usize,
    /// A ring once it is full: the oldest byte is at `at`.
    data: Vec<u8>,
    at: usize,
}

impl Written {
    pub fn new(frame: usize, room: usize) -> Self {
        Written { frame, room: room * frame, data: Vec::new(), at: 0 }
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.at = 0;
    }

    /// Whole frames.
    pub fn add(&mut self, bytes: &[u8]) {
        let bytes = &bytes[bytes.len().saturating_sub(self.room)..];
        let (fill, over) = bytes.split_at(bytes.len().min(self.room - self.data.len()));
        self.data.extend_from_slice(fill);
        if !over.is_empty() {
            // It is full: `over` goes where the oldest bytes are.
            let (to_end, from_start) = over.split_at(over.len().min(self.room - self.at));
            self.data[self.at..self.at + to_end.len()].copy_from_slice(to_end);
            self.data[..from_start.len()].copy_from_slice(from_start);
            self.at = (self.at + over.len()) % self.room;
        }
    }

    /// The last `frames`, or as many as there are.
    pub fn last(&self, frames: usize) -> Vec<u8> {
        let skip = self.data.len().saturating_sub(frames.saturating_mul(self.frame));
        let (new, old) = self.data.split_at(self.at);
        let tail = &new[skip.saturating_sub(old.len()).min(new.len())..];
        [&old[skip.min(old.len())..], tail].concat()
    }
}

#[cfg(test)]
mod tests {
    use super::Written;

    #[test]
    fn the_last_frames_come_back() {
        for (frame, room) in [(1, 7), (4, 100), (6, 1)] {
            let mut w = Written::new(frame, room);
            let mut all: Vec<u8> = Vec::new();
            for n in [3, 0, 1, 2, 50, 7, 49, 1, 250, 1, 1, 100, 13] {
                let more: Vec<u8> = (0..n * frame).map(|i| ((all.len() + i) * 31 >> 3) as u8).collect();
                w.add(&more);
                all.extend(more);
                for last in [0, 1, 3, room / 2, room, room + 1, usize::MAX] {
                    let have = last.min(room).min(all.len() / frame);
                    assert!(w.last(last) == all[all.len() - have * frame..], "{frame}, {room}: the last {last} of {}", all.len() / frame);
                }
            }
            w.clear();
            assert!(w.last(5).is_empty());
            w.add(&[1].repeat(frame));
            assert_eq!(w.last(5), [1].repeat(frame));
        }
        let mut none = Written::new(4, 0);
        none.add(&[1; 8]);
        assert!(none.last(2).is_empty());
    }
}
