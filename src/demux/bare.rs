//! AC-3, E-AC-3, DTS, MLP and TrueHD with no container, and what their readers share with those of MP3, ADTS and DTS-HD files:
//! a stretch of a file that is nothing but one frame after another.

use super::frames::{ac3, dts, framer, mlp, params, Framer};
use super::names::{self, Tags};
use super::{preroll, Codec, Demux, Dts, Info, Length, Packet, Params, Reader, Stream, Want};
use anyhow::{bail, Result};

/// What is read at a time: even, for AC-3 in words, and half of the reader's buffer, so that a start that is read again is still there.
const CHUNK: usize = 32 << 10;
/// Without a frame in so many bytes there is none.
const FAR: u64 = 4 << 20;

/// `codec`: whose framer it is. What the stream really is its packets say.
pub fn open(mut r: Reader, codec: Codec, want: Want) -> Result<Box<dyn Demux>> {
    let mut tags = names::id3v2(&mut r, want)?;
    let from = r.at();
    let behind = names::behind(&mut r, from, want)?;
    let mut run = Run::new(r, codec, from, behind.end);
    if matches!(codec, Codec::Ac3 | Codec::Eac3) {
        run.turn()?;
    }
    let params = run.begin()?;
    let length = run.measure(if want == Want::Audio { 0 } else { 16 })?;
    tags.add(behind.ape.or(behind.id3v1).unwrap_or_default());
    Ok(run.done(params, length, want, tags))
}

/// A packet that reading can begin with.
#[derive(Clone, Copy, Debug)]
struct Place {
    time: i64,
    /// In bytes from the file's start.
    at: u64,
}

/// Frames in a stretch of a file, whose times are counted. There is no table: a seek reads on from the last place known before
/// the one wanted, and one is kept for each second.
pub(super) struct Run {
    r: Reader,
    codec: Codec,
    framer: Box<dyn Framer>,
    to: u64,
    /// Nothing is looked for beyond, until there was a first packet.
    limit: u64,
    /// Pairs of bytes are the wrong way round.
    turned: bool,
    /// Where the bytes begin that the framer has been given since it was last reset.
    base: u64,
    ended: bool,
    /// The packet last taken: where it began, and where the next one should.
    at: u64,
    next: u64,
    /// The time of the next packet.
    time: i64,
    /// Ticks for each sample the framer counts.
    ticks: u32,
    /// In the order of time; the first is the start.
    places: Vec<Place>,
    /// How far apart they are, and how far before the place wanted a decoder has to begin.
    apart: i64,
    lead: i64,
    /// Taken already, but not given yet.
    held: Packet,
    holds: bool,
    damage: Vec<i64>,
    buf: Vec<u8>,
    info: Info,
}

impl Run {
    /// Not more than from `from` to `to`, both in bytes.
    pub fn new(r: Reader, codec: Codec, from: u64, to: u64) -> Run {
        Run {
            r, codec, to,
            limit: from.saturating_add(FAR),
            framer: framer(codec).expect("a stream of frames"),
            turned: false,
            base: from,
            ended: true,
            at: from,
            next: from,
            time: 0,
            ticks: 1,
            places: vec![Place { time: 0, at: from }],
            apart: i64::MAX,
            lead: 0,
            held: Packet::default(),
            holds: false,
            damage: Vec::new(),
            buf: Vec::new(),
            info: Info::default(),
        }
    }

    /// Finds out whether the bytes are the wrong way round.
    fn turn(&mut self) -> Result<()> {
        self.r.seek(self.base)?;
        let b = self.r.peek(2 * CHUNK)?;
        let (mut f, mut p) = (framer(self.codec).expect("a stream of frames"), Packet::default());
        f.push(b, None);
        if let Some(at) = ac3::turned(b).filter(|_| !f.pop(&mut p)) {
            self.turned = true;
            self.places[0].at += at as u64;
        }
        Ok(())
    }

    fn jump(&mut self, to: Place) -> Result<()> {
        self.r.seek(to.at)?;
        self.framer.reset();
        (self.base, self.at, self.next, self.time) = (to.at, to.at, to.at, to.time);
        (self.ended, self.holds) = (false, false);
        Ok(())
    }

    /// The next packet of the framer, with neither time nor ticks.
    fn pull(&mut self, to: &mut Packet) -> Result<bool> {
        while !self.framer.pop(to) {
            if self.ended {
                return Ok(false);
            }
            self.buf.resize(CHUNK, 0);
            let n = (self.to.saturating_sub(self.r.at())).min(CHUNK as u64) as usize;
            let n = self.r.read(&mut self.buf[..n])?;
            if n < CHUNK || self.r.at() > self.limit {
                self.ended = true;
            }
            if self.turned {
                ac3::turn(&mut self.buf[..n]);
            }
            self.framer.push(&self.buf[..n], None);
            if self.ended {
                self.framer.end();
            }
        }
        self.at = self.base + self.framer.at();
        Ok(true)
    }

    fn take(&mut self, to: &mut Packet) -> Result<bool> {
        let before = self.next;
        if !self.pull(to)? {
            return Ok(false);
        }
        self.next = self.at + to.data.len() as u64;
        to.frames = to.frames.saturating_mul(self.ticks);
        to.time = Some(self.time);
        // Not before the first one after a seek: there something is only missing if the place was wrong.
        if self.at > before && before > self.base && !self.harmless(before)? {
            self.damage.push(self.time);
        }
        if self.at > self.places[0].at && self.time.saturating_sub(self.apart) >= self.places.last().map_or(0, |p| p.time) && begins(self.codec, &to.data) {
            self.places.push(Place { time: self.time, at: self.at });
        }
        self.time = self.time.saturating_add(to.frames.into());
        Ok(true)
    }

    /// Is what stands between two frames, from `from` on, no damage: a tag, as in files that were joined, or only zeros?
    fn harmless(&mut self, from: u64) -> Result<bool> {
        let back = self.r.at();
        self.r.seek(from)?;
        let b = self.r.peek((self.at - from).min(16) as usize)?;
        let harmless = [&b"ID3"[..], b"TAG", b"APETAGEX", b"LYRICS"].iter().any(|t| b.starts_with(t)) || b.iter().all(|b| *b == 0);
        self.r.seek(back)?;
        Ok(harmless)
    }

    /// Goes to a place, and takes its packet to see that it is there: a framer that begins anew may not accept one with damage
    /// behind it. Then an earlier place has to do. Says which it is.
    fn go(&mut self, mut to: Place) -> Result<Place> {
        loop {
            self.jump(to)?;
            let mut p = std::mem::take(&mut self.held);
            let there = self.take(&mut p)?;
            self.held = p;
            self.holds = there;
            if there && self.at == to.at || to.at == self.places[0].at {
                return Ok(to);
            }
            let n = self.places.partition_point(|p| p.time < to.time);
            to = self.places[n.max(1) - 1];
        }
    }

    /// The first packets' parameters. Reading is at the start afterwards.
    pub fn begin(&mut self) -> Result<Params> {
        self.first()?;
        let mut best: Option<(u8, Params, Packet)> = None;
        // DTS may have its lossless part only after a few packets.
        let most = if self.codec == Codec::Dts { 16 } else { 1 };
        let mut p = Packet::default();
        for _ in 0..most {
            if !self.read(&mut p)? {
                break;
            }
            let rank = if self.codec == Codec::Dts { [Dts::Core, Dts::HighRes, Dts::Express, Dts::Lossless].iter().position(|k| *k == dts::kind(&p.data)).unwrap_or(0) as u8 } else { 0 };
            if best.as_ref().is_none_or(|b| rank > b.0) {
                if let Some(params) = params(self.codec, &p.data) {
                    best = Some((rank, params, p.clone()));
                }
            }
        }
        let Some((_, params, p)) = best else { bail!("no sound that can be decoded") };
        if self.codec == Codec::Dts {
            // With an extension there are more samples than the core has.
            self.ticks = dts::clock(&p.data).filter(|c| *c > 0 && params.rate % c == 0).map_or(1, |c| params.rate / c).max(1);
        }
        self.settle(&params, p.frames.saturating_mul(self.ticks));
        self.begin_at(0, self.places[0].at)?;
        Ok(params)
    }

    fn settle(&mut self, params: &Params, frames: u32) {
        self.apart = params.rate.max(1).into();
        self.lead = preroll(params, frames);
    }

    /// The first packet and where it is; reading goes on with it.
    pub fn first(&mut self) -> Result<(&Packet, u64)> {
        let from = self.places[0];
        self.go(from)?;
        if !self.holds {
            bail!("no frames in it");
        }
        self.limit = u64::MAX;
        self.places[0].at = self.at;
        Ok((&self.held, self.at))
    }

    /// The stream begins with the packet at `at`, and that at `time`.
    pub fn begin_at(&mut self, time: i64, at: u64) -> Result<()> {
        self.places = vec![Place { time, at }];
        self.damage.clear();
        self.go(self.places[0])?;
        Ok(())
    }

    /// How many bytes the stream has.
    pub fn size(&self) -> u64 {
        self.to.saturating_sub(self.places[0].at)
    }

    /// Where it begins.
    pub fn place(&self) -> u64 {
        self.places[0].at
    }

    /// How long the stream is, by what packets are worth in up to `places` of it, which are none for playing, as an estimate isn't used there;
    /// a short one is read through. Reading is at the start afterwards.
    pub fn measure(&mut self, places: usize) -> Result<Length> {
        const PIECES: u64 = 16;
        const PIECE: u64 = 64 << 10;
        let (start, size) = (self.places[0], self.size());
        let mut p = Packet::default();
        if size <= PIECES * PIECE {
            while self.read(&mut p)? {}
            let end = self.time;
            self.go(start)?;
            self.damage.clear();
            return Ok(Length::Given(end));
        }
        if places == 0 {
            return Ok(Length::Unknown);
        }
        // Near the ends and in the middle first: where these agree, all of it is alike.
        let (mut ticks, mut bytes) = (0u64, 0u64);
        let (mut least, mut most) = (f64::MAX, 0f64);
        for (n, i) in [0, 15, 8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13].into_iter().enumerate() {
            if n == places || n == 3 && most <= least * 1.001 {
                break;
            }
            // The middle of each sixteenth: a quiet start or end would count too much otherwise.
            let at = start.at + ((size - PIECE) / (2 * PIECES) * (2 * i + 1) & !1);
            self.jump(Place { time: 0, at })?;
            let (mut t, mut b) = (0u64, 0u64);
            // Enough for one packet of any codec, and for some of most. MLP's units with a major sync are larger than the others, so
            // it goes from one of them to another.
            while self.r.at() < at + (1 << 20) && self.pull(&mut p)? && (b < PIECE / 4 || !begins(self.codec, &p.data)) {
                t += u64::from(p.frames) * u64::from(self.ticks);
                b += p.data.len() as u64;
            }
            if b > 0 {
                let ratio = t as f64 / b as f64;
                (least, most) = (least.min(ratio), most.max(ratio));
                (ticks, bytes) = (ticks + t, bytes + b);
            }
        }
        self.go(start)?;
        let whole = u128::from(size) * u128::from(ticks) / u128::from(bytes.max(1));
        Ok(if ticks == 0 { Length::Unknown } else { Length::Estimated(start.time.saturating_add(i64::try_from(whole).unwrap_or(0))) })
    }

    /// The reader, with its one stream.
    pub fn done(mut self, params: Params, length: Length, want: Want, tags: Tags) -> Box<dyn Demux> {
        let stream = Stream { clock: params.rate, length, default: true, tags: Vec::new(), params };
        let tags = if want > Want::Audio { tags } else { Tags::default() };
        self.info = Info { streams: vec![stream], tags: tags.fields, pictures: tags.pictures, picture_count: tags.picture_count };
        Box::new(self)
    }
}

/// Can decoding begin with this packet? MLP needs a major sync.
fn begins(codec: Codec, packet: &[u8]) -> bool {
    !matches!(codec, Codec::Mlp | Codec::TrueHd) || packet.get(4..).is_some_and(|b| mlp::Header::parse(b).is_some())
}

impl Demux for Run {
    fn info(&self) -> &Info {
        &self.info
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if std::mem::take(&mut self.holds) {
            std::mem::swap(to, &mut self.held);
            return Ok(true);
        }
        self.take(to)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let to = to.saturating_sub(self.lead);
        let n = self.places.partition_point(|p| p.time <= to);
        let mut best = self.go(self.places[n.max(1) - 1])?;
        let mut p = Packet::default();
        while self.read(&mut p)? {
            let time = p.time.unwrap_or(0);
            if time > to {
                break;
            }
            if begins(self.codec, &p.data) {
                best = Place { time, at: self.at };
            }
        }
        self.go(best)?;
        // What was passed over on the way isn't heard.
        self.damage.clear();
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

#[cfg(test)]
mod tests;
