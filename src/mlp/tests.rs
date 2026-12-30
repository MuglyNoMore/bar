//! The decoder against FFmpeg's: on streams made up at random, which use every feature of the
//! format, and on music that barfoo's encoder made them of. Its program is only used here, as a check, where
//! there is one.

use super::made::*;
use super::*;

/// FFmpeg's samples for some streams, each a row of access units, as barfoo gives them. None without its program.
fn by_ffmpeg(streams: &[Vec<Vec<u8>>]) -> Option<Vec<Vec<i32>>> {
    let tool = || crate::config::tool("ffmpeg");
    if !tool().arg("-version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("not compared with FFmpeg: there is no ffmpeg to run");
        return None;
    }
    let dir = crate::testing::Folder::new("mlp");
    let mut all = Vec::new();
    // Many in one go, as starting it takes the most time.
    for some in streams.chunks(35) {
        let mut run = tool();
        run.args(["-nostdin", "-v", "error", "-y", "-xerror"]);
        for (n, units) in some.iter().enumerate() {
            let p = dir.join(format!("{n}.in"));
            std::fs::write(&p, units.concat()).unwrap();
            run.args(["-f", if units[0][4..8] == SYNC_TRUEHD { "truehd" } else { "mlp" }, "-i"]).arg(p);
        }
        for n in 0..some.len() {
            run.args(["-map", &format!("{n}:a"), "-f", "s32le"]).arg(dir.join(format!("{n}.out")));
        }
        let made = run.output().unwrap();
        assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
        all.extend((0..some.len()).map(|n| std::fs::read(dir.join(format!("{n}.out"))).unwrap().as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect::<Vec<_>>()));
    }
    Some(all)
}

fn by_barfoo(units: &[Vec<u8>]) -> Vec<i32> {
    let mut d = Decoder::new();
    let mut out = Vec::new();
    for (n, u) in units.iter().enumerate() {
        d.decode(u, &mut out).unwrap_or_else(|e| panic!("unit {n}: {e}"));
    }
    out
}

/// What barfoo and FFmpeg make of streams is the same. `what` says which one it is.
fn as_ffmpeg(streams: &[Vec<Vec<u8>>], what: impl Fn(usize) -> String) {
    let theirs = by_ffmpeg(streams);
    for (n, units) in streams.iter().enumerate() {
        let ours = by_barfoo(units);
        assert!(ours.iter().any(|v| *v != 0), "{}: silence", what(n));
        let Some(theirs) = theirs.as_ref().map(|t| &t[n]) else { continue };
        assert_eq!(ours.len(), theirs.len(), "{}: length", what(n));
        if let Some(at) = ours.iter().zip(theirs).position(|(a, b)| a != b) {
            panic!("{}: sample {at} is {:x} and not {:x}", what(n), ours[at], theirs[at]);
        }
    }
}

#[test]
fn random_streams_as_ffmpeg() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let streams: Vec<_> = (0..630)
        .map(|round| {
            // FFmpeg takes no others than whole last units.
            let plan = Plan { rate_code: [0, 1, 2, 8, 9, 10][round / 21 % 6], assignment: (round % 21) as u8, units: 40, spare: 0, loud: false, kind: MLP };
            random_stream(&mut rng, plan)
        })
        .collect();
    as_ffmpeg(&streams, |n| format!("round {n}, assignment {}", n % 21));
}

#[test]
fn random_truehd_as_ffmpeg() {
    let mut rng = Rng(0x9876_5432_1fed_cba1);
    let kinds: Vec<_> = (0..800)
        .map(|round| {
            let kind = Kind::random(&mut rng);
            (kind, random_stream(&mut rng, Plan { rate_code: [0, 1, 2, 8, 9, 10][round % 6], assignment: 0, units: 40, spare: 0, loud: false, kind }))
        })
        .collect();
    let (kinds, streams): (Vec<_>, Vec<_>) = kinds.into_iter().unzip();
    as_ffmpeg(&streams, |n| format!("round {n}, {:?}", kinds[n]));
    assert!(kinds.iter().any(|k| count(k.eight) == 8));
}

/// Decoders as made for processors with AVX-512 or large ARM cores, for the others, and plain. The last one moves between
/// large and small ARM cores as it goes, and is Intel's on x86-64.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
fn all_ways(mut ways: [Decoder; 4], unchecked: bool) -> [Decoder; 4] {
    for (i, way) in ways.iter_mut().enumerate() {
        way.unchecked = unchecked;
        let fast = way.fast.as_mut().unwrap();
        fast.asked = u32::MAX;
        fast.wide = i != 1 && (fast.wide || cfg!(target_arch = "aarch64"));
        #[cfg(target_arch = "x86_64")]
        {
            (fast.wide, fast.lean) = (fast.wide && i != 3, i == 3);
        }
    }
    ways[2].fast = None;
    ways
}

/// What a unit gives, which must be the same from all of `all_ways`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
fn by_all(ways: &mut [Decoder; 4], unit: &[u8], out: &mut [Vec<i32>; 4], rng: &mut Rng, what: std::fmt::Arguments) -> Result<usize> {
    if cfg!(target_arch = "aarch64") && rng.one_in(2) {
        let wide = &mut ways[3].fast.as_mut().unwrap().wide;
        *wide = !*wide;
    }
    let got: Vec<_> = ways.iter_mut().zip(out).map(|(d, out)| (d.decode(unit, out), d.mismatched())).collect();
    assert!(got.iter().all(|g| *g == got[2]), "{what}: {got:?}");
    got[0].0.clone()
}

/// The assembly gives what the plain loops do: samples, errors and the encoder's check, on sound
/// streams of every kind and on damaged ones.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
#[test]
fn assembly_as_the_plain_loops() {
    if fast::Fast::new().is_none() {
        return;
    }
    let mut rng = Rng(0xfa57_0001);
    let (mut errors, mut loud) = (0, 0);
    for round in 0..1200u32 {
        let assignment = (round % 21) as u8;
        let rate_code = [0, 8, 1, 9, 2, 10][rng.from(0, 5) as usize];
        // Every other pair of rounds is TrueHD.
        let kind = if round / 2 % 2 == 1 { Kind::random(&mut rng).odd(&mut rng) } else { MLP };
        let mut units = random_stream(&mut rng, Plan { rate_code, assignment, units: 12, spare: 0, loud: round % 3 == 0, kind });
        if round % 2 == 1 {
            // Without a checksum's say the damage gets as far as the samples.
            for unit in &mut units[1..] {
                let len = unit.len() as i64;
                if len > 40 && rng.one_in(3) {
                    unit[rng.from(8, len - 1) as usize] ^= 1 << rng.from(0, 7);
                }
            }
        }
        let mut ways = all_ways([(); 4].map(|_| Decoder::new()), round % 4 == 3);
        let mut out = [vec![], vec![], vec![], vec![]];
        for (n, unit) in units.iter().enumerate() {
            let got = by_all(&mut ways, unit, &mut out, &mut rng, format_args!("round {round}, unit {n}"));
            errors += got.is_err() as u32;
            loud += (round % 6 == 0 && got.is_ok()) as u32;
        }
        assert!(out.iter().all(|o| *o == out[2]), "round {round}");
    }
    assert!(errors > 100 && loud > 2000, "{errors}, {loud}");
}

/// A run of residuals of every size reads what the plain reader does, up to the last bit and past
/// it, and the checksum in steps of sixteen bytes is the one bit by bit.
#[test]
fn residuals_and_sums_as_bit_by_bit() {
    let mut rng = Rng(0x0dd_ba11);
    for round in 0..3000 {
        let data: Vec<u8> = (0..rng.from(0, 200)).map(|_| rng.next() as u8).collect();
        let mut plain = Bits::new(&data);
        plain.skip(rng.from(0, 70) as usize);
        let mut bits = Bits::new(&data);
        bits.skip(plain.at());
        let mut run = bits.run();
        let kinds: Vec<(usize, u32)> = (0..6).map(|_| (rng.from(0, 3) as usize, rng.from(0, 24) as u32)).collect();
        while !plain.overran() {
            run.refill();
            let n = rng.from(0, 15) as u32;
            assert_eq!(run.take(n), plain.get(n), "round {round}");
            for (kind, low) in &kinds {
                run.refill();
                let entry = bits::table(*kind)[plain.peek(9) as usize];
                plain.skip((entry & 63) as usize);
                let expected = ((entry as i32 >> 8) << low) + plain.get(*low) as i32;
                assert_eq!(run.residual(bits::table(*kind), *low), expected, "round {round}");
            }
            bits.go_on_from(&run);
            assert_eq!(bits.at(), plain.at(), "round {round}");
        }
        let crc = data.iter().fold(0xa2u8, |crc, b| (0..8).fold(crc, |c, _| c << 1 ^ if c & 0x80 != 0 { 0x63 } else { 0 }) ^ b);
        assert_eq!(sums(&data), (data.iter().fold(0, |p, b| p ^ b), crc), "round {round}");
    }
}

/// Samples that only fill the last unit are left off.
#[test]
fn the_end_is_exact() {
    for spare in [0, 1, 39, 40] {
        let plan = Plan { rate_code: 0, assignment: 20, units: 30, spare, loud: false, kind: MLP };
        let whole = by_barfoo(&random_stream(&mut Rng(99), Plan { spare: 0, ..plan }));
        let cut = by_barfoo(&random_stream(&mut Rng(99), plan));
        assert_eq!(cut.len(), (30 * 40 - spare) * 6);
        assert!(cut == whole[..cut.len()]);
    }
}

/// Whatever the damage, the decoder comes back at the next restart point with the right samples,
/// and gives nothing for a unit it can't trust.
#[test]
fn damage_is_noticed_and_passed() {
    let mut rng = Rng(0xfeed_beef_1234_5677);
    for round in 0..600 {
        let kind = if round % 2 == 1 { Kind::random(&mut rng) } else { MLP };
        let plan = Plan { rate_code: 1, assignment: (round / 2 % 21) as u8, units: 60, spare: 0, loud: false, kind };
        let good = random_stream(&mut rng, plan);
        let mut whole = Decoder::new();
        let expected: Vec<Vec<i32>> = good
            .iter()
            .map(|u| {
                let mut out = Vec::new();
                whole.decode(u, &mut out).unwrap();
                out
            })
            .collect();
        let mut units = good.clone();
        let hit = rng.from(5, 20) as usize;
        for _ in 0..rng.from(1, 8) {
            let at = rng.from(0, units[hit].len() as i64 - 1) as usize;
            units[hit][at] ^= rng.from(1, 255) as u8;
        }
        if rng.one_in(4) {
            let len = rng.from(0, units[hit].len() as i64) as usize;
            units[hit].truncate(len);
        }
        let mut d = Decoder::new();
        let resync = (hit + 1..60).find(|n| good[*n][4..7] == SYNC[..3]).unwrap();
        for (n, u) in units.iter().enumerate() {
            let mut out = Vec::new();
            let got = d.decode(u, &mut out);
            assert_eq!(got.is_err(), out.is_empty(), "round {round}, unit {n}");
            if n < hit || n >= resync {
                assert_eq!(got, Ok(80), "round {round}, unit {n}, damaged at {hit}");
                assert!(out == expected[n], "round {round}, unit {n}, damaged at {hit}");
            }
        }
    }
}

/// Damage that no checksum has caught: nothing makes the decoder panic.
#[test]
fn noise_is_no_stream() {
    let mut rng = Rng(77);
    let good = random_stream(&mut rng, Plan { rate_code: 0, assignment: 20, units: 30, spare: 0, loud: false, kind: MLP });
    for round in 0..4000 {
        let truehd = round % 2 == 1;
        let mut d = Decoder::new();
        let mut out = Vec::<i32>::new();
        // Without checksums, so that the damage gets as far as it can.
        for u in &good {
            let last = if truehd { 7 } else { 5 };
            let mut s = Substream { ready: true, last, max: last, second: truehd, ..Default::default() };
            let mut noise = u.clone();
            for _ in 0..20 {
                let at = rng.from(0, noise.len() as i64 - 1) as usize;
                noise[at] = rng.next() as u8;
            }
            // MLP's six channels through the assembly, then TrueHD's eight.
            let channels = last + 1;
            d.format = Some(Format { truehd, rate: 48000, bits: 24, order: [0, 1, 2, 3, 4, 5, 6, 7], channels, substreams: 2, mask: 3, objects: None, metadata: false });
            d.substreams = std::array::from_fn(|_| s.clone());
            let format = d.format.unwrap();
            let _ = d.segment(0, &noise[noise.len() / 2..], false, &format, None);
            out.reserve(40 * channels + SPARE);
            let _ = d.segment(1, &noise[4..], false, &format, Some(&mut out.spare_capacity_mut()[..40 * channels + SPARE]));
            let _ = s.header(&mut Bits::new(&noise));
        }
    }
}

/// Music comes back from what `encoded` makes of it, which meets its own checks, uses what the format has and is what
/// FFmpeg takes it for.
#[test]
fn encoded_music_comes_back() {
    let truehd = |six, eight, substreams| Kind { truehd: true, six, eight, substreams, ..MLP };
    let mlp = |substreams| Kind { substreams, ..MLP };
    // The kind and assignment, rate, channels and bits.
    let all = [
        (mlp(1), 1, 8, 2, 16),
        (mlp(1), 0, 0, 1, 24),
        (mlp(2), 12, 1, 6, 24),
        (mlp(1), 12, 1, 6, 24),
        (mlp(2), 20, 0, 6, 20),
        (mlp(2), 3, 9, 4, 16),
        (mlp(2), 14, 1, 5, 24),
        (mlp(1), 1, 10, 2, 24),
        (truehd(1, 1, 1), 0, 2, 2, 24),
        (truehd(2, 2, 1), 0, 0, 1, 16),
        (truehd(0xf, 0xf, 2), 0, 0, 6, 24),
        (truehd(0xf, 0x4f, 3), 0, 1, 8, 24),
        (truehd(0xb, 0xb, 2), 0, 8, 5, 20),
    ];
    let mut streams = Vec::new();
    for (n, (kind, assignment, rate_code, channels, bits)) in all.into_iter().enumerate() {
        let unit = 40 << (rate_code & 7);
        let music = crate::bench::music(150 * unit, channels, bits, rate_of(rate_code).unwrap());
        // The last unit isn't full in every third, which FFmpeg doesn't take.
        let samples = &music[..music.len() - if n % 3 == 2 { 7 * channels } else { 0 }];
        let units = encoded(kind, assignment, rate_code, bits, samples);
        let mut d = Decoder::new();
        let mut out = Vec::new();
        let [mut errors, mut noisy, mut filters] = [0; 3];
        for (i, u) in units.iter().enumerate() {
            d.decode(u, &mut out).unwrap_or_else(|e| panic!("stream {n}, unit {i}: {e}"));
            assert!(!d.mismatched(), "stream {n}, unit {i}'s check");
            let s = &d.substreams[kind.substreams - 1];
            errors += s.channels[s.min..=s.max].iter().filter(|c| c.orders[1] > 0).count();
            filters += s.channels[s.min..=s.max].iter().filter(|c| c.orders[0] > 0).count();
            noisy += s.noisy as usize;
        }
        let f = d.format().unwrap();
        assert_eq!((f.rate, f.channels(), f.bits), (rate_of(rate_code).unwrap(), channels, if kind.truehd { 24 } else { bits as u8 }));
        assert!(out == samples, "stream {n}");
        assert!(filters > 0 && errors + filters > units.len(), "stream {n}: {errors}, {filters}");
        assert_eq!(noisy, if kind.substreams > 1 { units.len() } else { 0 }, "stream {n}");
        let size: usize = units.iter().map(|u| u.len()).sum();
        assert!(size * 8 < samples.len() * bits as usize * 9 / 10, "stream {n}: {size} bytes for {} samples of {bits}", samples.len());
        if n % 3 != 2 {
            streams.push(units);
        }
    }
    as_ffmpeg(&streams, |n| format!("stream {n}"));
    // Silence, and less than a unit.
    for samples in [vec![0; 6 * 3000], vec![1 << 20; 6]] {
        let units = encoded(mlp(2), 12, 0, 24, &samples);
        assert!(by_barfoo(&units) == samples);
    }
}

/// Where two streams are joined, a unit may come that has the time of the one before it: it is
/// decoded for what follows, and not heard.
#[test]
fn a_second_unit_of_the_same_time_is_dropped() {
    let mut rng = Rng(0xd0b1e);
    for _ in 0..50 {
        let kind = Kind::random(&mut rng);
        let units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 60, spare: 0, loud: false, kind });
        let expected = by_barfoo(&units);
        let at = (25..60).find(|n| units[*n][4..7] == SYNC[..3]).unwrap();
        let mut twice = units.clone();
        twice.insert(at, units[at].clone());
        assert!(by_barfoo(&twice) == expected);
    }
}

/// A set of eight channels made by the first and third substream, without the second, which is a
/// set of six by itself.
#[test]
fn substreams_of_another_set_are_passed_over() {
    let mut rng = Rng(0xa9a27);
    for substreams in [3, 4, 3, 4, 3, 4] {
        let kind = Kind { truehd: true, six: 0xf, eight: 0x4f, substreams, apart: true, ..MLP };
        let units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 40, spare: 0, loud: false, kind });
        let expected = by_barfoo(&units);
        assert_eq!(expected.len(), 40 * 40 * 8);
        let mut d = Decoder::new();
        let mut out = Vec::new();
        for u in &units {
            // The checksum of the second is wrong: nobody looks at it.
            let mut u = u.clone();
            let head = if u[4..7] == SYNC[..3] { 4 + SYNC_BYTES + if u[29] & 1 != 0 { 2 * (u[30] as usize >> 4) + 2 } else { 0 } } else { 4 };
            let (mut ends, mut dir) = (vec![], head);
            for _ in 0..substreams {
                ends.push(2 * (u16::from_be_bytes([u[dir], u[dir + 1]]) as usize & 0xfff));
                dir += if u[dir] & 0x80 != 0 { 4 } else { 2 };
            }
            u[dir + ends[0]..dir + ends[1]].fill(0x55);
            d.decode(&u, &mut out).unwrap();
        }
        assert!(out == expected);
    }
}

/// Streams with objects, against a checksum of samples and metadata that the crate they were ported
/// from gave too, compared one by one outside the repository.
#[test]
fn objects_as_truehd_has_them() {
    let mut rng = Rng(0xa7305);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |v: u64| hash = (hash ^ v).wrapping_mul(0x100_0000_01b3).rotate_left(23);
    for round in 0..300 {
        let kind = Kind::atmos(&mut rng);
        let rate_code = [0, 1, 8, 9, 0, 1][round % 6];
        let spare = if round % 5 == 0 { 7 } else { 0 };
        let units = random_stream(&mut rng, Plan { rate_code, assignment: 0, units: 30, spare, loud: round % 4 == 3, kind });
        let mut d = Decoder::with_objects();
        for (n, u) in units.iter().enumerate() {
            let mut out = vec![];
            let got = d.decode(u, &mut out).unwrap_or_else(|e| panic!("round {round}, unit {n}: {e}"));
            let format = d.format().unwrap();
            assert!(out.is_empty() && format.channels() == kind.objects && format.objects == Some(0x3f));
            assert_eq!(got, format.unit() - if n == 29 { spare } else { 0 });
            let o = d.objects().unwrap();
            o.samples[..kind.objects].iter().flat_map(|c| &c[..format.unit()]).for_each(|v| add(*v as u64));
            for m in &o.metadata {
                assert_eq!((&m.bed[..], m.updates.is_empty()), (&[0, 1, 2, 3, 4, 5][..], false));
                add(m.warp as u64);
                for u in &m.updates {
                    add((u.at << 16 | u.ramp) as u64);
                    for o in &u.objects {
                        [o.gain, o.divergence].iter().chain(&o.place).chain(&o.size).for_each(|v| add((v * 1e4).round() as i64 as u64));
                        add(o.zones as u64 | (o.above as u64) << 8 | (o.snap as u64) << 9 | (o.outside as u64) << 10);
                    }
                }
            }
        }
        // A decoder that isn't asked for them gives the ordinary channels, as if there were none.
        let mut d = Decoder::new();
        units.iter().for_each(|u| _ = d.decode(u, &mut vec![]).unwrap());
        assert_eq!((d.format().unwrap().channels(), d.format().unwrap().objects), (count(kind.eight), None));
    }
    assert_eq!(hash, 0x5e_31cf_72ba_e48c, "{hash:#x}");
}

/// Damage that the checksums let through never stops the decoder or the renderer.
#[test]
fn damaged_objects_are_survived() {
    let mut rng = Rng(0xbad);
    let mut errors = 0;
    for round in 0..400 {
        let kind = Kind::atmos(&mut rng);
        let mut units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 12, spare: 0, loud: round % 3 == 0, kind });
        for u in &mut units[1..] {
            let len = u.len() as i64;
            for _ in 0..rng.from(1, 3) {
                u[rng.from(8, len - 1) as usize] ^= 1 << rng.from(0, 7);
            }
        }
        let mut d = Decoder::with_objects();
        d.unchecked = true;
        let mut renderer = crate::atmos::Renderer::new(crate::atmos::LAYOUTS[round % 8].0, 48000).unwrap();
        for u in &units {
            let mut out = vec![];
            match d.decode(u, &mut out) {
                Ok(n) if n > 0 => {
                    let (f, o) = (d.format().unwrap(), d.objects().unwrap());
                    renderer.render(&o.samples[..f.channels()], f.objects.unwrap_or(0), &o.metadata, f.unit(), n, &mut out);
                }
                Ok(_) => {}
                Err(_) => errors += 1,
            }
        }
    }
    assert!(errors > 50, "{errors}");
    // Metadata by itself, bits turned at random.
    for _ in 0..20_000 {
        let mut d = evolution(&mut rng, 14);
        for _ in 0..rng.from(0, 6) {
            let at = rng.from(0, d.len() as i64 - 1) as usize;
            d[at] ^= 1 << rng.from(0, 7);
        }
        objects::payloads(&d).iter().for_each(|(at, p)| _ = oamd::read(p, *at));
        oamd::read(&d[rng.from(0, 20) as usize..], 0);
    }
}

/// Objects come out the same by all ways, damaged streams that pass the checks included.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
#[test]
fn objects_by_all_ways() {
    if fast::Fast::new().is_none() {
        return;
    }
    let mut rng = Rng(0xa7_a7a7);
    let (mut errors, mut good) = (0, 0);
    for round in 0..700u32 {
        let kind = Kind::atmos(&mut rng);
        let rate_code = [0, 1, 8, 9][round as usize % 4];
        let mut units = random_stream(&mut rng, Plan { rate_code, assignment: 0, units: 12, spare: 0, loud: round % 3 == 0, kind });
        if round % 2 == 1 {
            for unit in &mut units[1..] {
                let len = unit.len() as i64;
                if rng.one_in(3) {
                    unit[rng.from(8, len - 1) as usize] ^= 1 << rng.from(0, 7);
                }
            }
        }
        let mut ways = all_ways([(); 4].map(|_| Decoder::with_objects()), round % 4 == 3);
        for (n, unit) in units.iter().enumerate() {
            let mut out: [Vec<i32>; 4] = Default::default();
            let got = by_all(&mut ways, unit, &mut out, &mut rng, format_args!("round {round}, unit {n}"));
            assert!(out.iter().all(|o| *o == out[2]), "round {round}, unit {n}");
            if got.is_err() {
                errors += 1;
                continue;
            }
            good += 1;
            let format = ways[0].format().unwrap();
            let [a, others @ ..] = ways.each_ref().map(|d| d.objects().unwrap());
            for (i, b) in others.iter().enumerate() {
                assert!(a.metadata == b.metadata, "round {round}, unit {n}, way {i}");
                for (c, (a, b)) in a.samples.iter().zip(&b.samples).take(format.channels()).enumerate() {
                    assert!(a[..format.unit()] == b[..format.unit()], "round {round}, unit {n}, way {i}, channel {c}");
                }
            }
        }
    }
    assert!(errors > 100 && good > 6000, "{errors}, {good}");
}

/// A unit whose directory points past its end, with the parity still right.
#[test]
fn a_wrong_directory_is_damage() {
    let mut rng = Rng(0xbad5);
    let mut tried = 0;
    for _ in 0..40 {
        let kind = Kind::atmos(&mut rng);
        let units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 12, spare: 0, loud: false, kind });
        for n in 1..12 {
            if units[n][4..7] == SYNC[..3] {
                continue;
            }
            let mut at = 4;
            for _ in 0..3 {
                at += if units[n][at] & 0x80 != 0 { 4 } else { 2 };
            }
            let mut u = units[n].clone();
            u[at] ^= 0x08;
            u[at + 1] ^= 0x80;
            let mut d = Decoder::with_objects();
            units[..n].iter().for_each(|u| _ = d.decode(u, &mut vec![]).unwrap());
            assert!(d.decode(&u, &mut vec![]).is_err());
            tried += 1;
        }
    }
    assert!(tried > 100);
}

/// A payload that says it is longer than what is left ends the reading, however long that is: 0x2000_0000 bytes are
/// 0 bits where `usize` has 32, so only there this shows a test that multiplies.
#[test]
fn a_payload_is_no_longer_than_its_frame() {
    let read = |size: &[u32], bytes: usize| {
        let mut w = Writer::default();
        w.put(5, 0);
        w.put(5, 11);
        // No offset nor anything else, and nothing on what to do with it.
        w.put(5, 1);
        for (n, v) in size.iter().enumerate() {
            w.put(8, *v);
            w.put(1, (n + 1 < size.len()) as u32);
        }
        (0..bytes).for_each(|n| w.put(8, n as u32 + 1));
        framed(&w.data)
    };
    let found = |d: Vec<u8>| objects::payloads(&d).into_iter().map(|p| (p.0, p.1.len())).collect::<Vec<_>>();
    assert_eq!(found(read(&[8], 8)), [(0, 8)]);
    assert_eq!(found(read(&[9], 8)), []);
    assert_eq!(objects::variable(&mut Bits::new(&[0x1e, 0xff, 0x7f, 0xe0, 0]), 8, 4), 0x2000_0000);
    assert_eq!(found(read(&[0x1e, 0xfe, 0xff, 0], 8)), []);
}

/// Units that are missing are told by the output time; not where another stream was joined on, whose times only happen to be
/// later: then its first sync comes where the first stream would have none.
#[test]
fn missing_units_or_another_stream() {
    let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
    let units = random_stream(&mut Rng(3), Plan { rate_code: 0, assignment: 0, units: 1, spare: 0, loud: false, kind });
    // Syncs this far apart, as many units after the first, and how many are left out before a sync.
    let after = |every: usize, units_before: usize, left_out: usize| {
        let mut d = Decoder::new();
        d.decode(&units[0], &mut Vec::new()).unwrap();
        d.joined();
        for n in 0..units_before {
            let sync = n % every == 0;
            d.keep_time(sync.then_some(40 * n as u16), sync);
            assert_eq!(d.missing(), 0);
        }
        d.keep_time(Some(40 * (units_before + left_out) as u16), true);
        d.missing() / 40
    };
    // From unit 100 on up to the next sync, and from 96 on, which had one itself.
    assert_eq!([after(16, 100, 12), after(16, 96, 16), after(16, 96, 0), after(128, 1000, 24)], [12, 16, 0, 24]);
    assert_eq!([after(16, 100, 11), after(16, 100, 7), after(128, 1000, 100)], [0; 3]);
    // Where it isn't known how far apart they are the time is believed.
    assert_eq!(after(16, 60, 7), 7);
}
