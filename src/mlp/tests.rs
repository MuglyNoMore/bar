//! The decoder against FFmpeg's: on streams made up at random, which use every feature of the
//! format, and on what FFmpeg's encoder makes. FFmpeg is only used here, as a check.

use super::made::*;
use super::*;
use ffmpeg_next as ff;

/// FFmpeg's samples for a row of access units, as barfoo gives them.
pub fn by_ffmpeg(units: &[Vec<u8>]) -> Vec<i32> {
    ff::init().unwrap();
    let truehd = units[0].get(4..8) == Some(&SYNC_TRUEHD);
    let codec = ff::decoder::find(if truehd { ff::codec::Id::TRUEHD } else { ff::codec::Id::MLP }).expect("FFmpeg's decoder");
    let mut dec = ff::codec::context::Context::new_with_codec(codec).decoder().audio().unwrap();
    let mut frame = ff::frame::Audio::empty();
    let mut out = Vec::new();
    for (n, u) in units.iter().enumerate() {
        dec.send_packet(&ff::Packet::copy(u)).unwrap_or_else(|e| panic!("FFmpeg at unit {n} of {}: {e}, {:x?}", units.len(), &units[0][..40]));
        while dec.receive_frame(&mut frame).is_ok() {
            let n = frame.samples() * frame.channels() as usize;
            match frame.format() {
                ff::format::Sample::I32(_) => out.extend(frame.data(0)[..4 * n].chunks_exact(4).map(|b| i32::from_ne_bytes(b.try_into().unwrap()))),
                _ => out.extend(frame.data(0)[..2 * n].chunks_exact(2).map(|b| (i16::from_ne_bytes(b.try_into().unwrap()) as i32) << 16)),
            }
        }
    }
    out
}

fn by_barfoo(units: &[Vec<u8>]) -> Vec<i32> {
    let mut d = Decoder::new();
    let mut out = Vec::new();
    for (n, u) in units.iter().enumerate() {
        d.decode(u, &mut out).unwrap_or_else(|e| panic!("unit {n}: {e}"));
    }
    out
}

#[test]
fn random_streams_as_ffmpeg() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for round in 0..630 {
        let plan = Plan {
            rate_code: [0, 1, 2, 8, 9, 10][round / 21 % 6],
            assignment: (round % 21) as u8,
            units: 40,
            // FFmpeg takes no others.
            spare: 0,
            loud: false, kind: MLP,
        };
        let units = random_stream(&mut rng, plan);
        let (ours, theirs) = (by_barfoo(&units), by_ffmpeg(&units));
        assert!(ours.iter().any(|v| *v != 0), "round {round}: silence");
        assert_eq!(ours.len(), theirs.len(), "round {round}: length");
        if let Some(at) = ours.iter().zip(&theirs).position(|(a, b)| a != b) {
            panic!("round {round}, assignment {}: sample {at} is {} and not {}", plan.assignment, ours[at], theirs[at]);
        }
    }
}

#[test]
fn random_truehd_as_ffmpeg() {
    let mut rng = Rng(0x9876_5432_1fed_cba1);
    let mut most = 0;
    for round in 0..800 {
        let kind = Kind::random(&mut rng);
        let rate_code = [0, 1, 2, 8, 9, 10][round % 6];
        let units = random_stream(&mut rng, Plan { rate_code, assignment: 0, units: 40, spare: 0, loud: false, kind });
        let (ours, theirs) = (by_barfoo(&units), by_ffmpeg(&units));
        let channels = ours.len() / 40 / (40 << (rate_code & 7));
        most = most.max(channels);
        assert!(ours.iter().any(|v| *v != 0), "round {round}: silence");
        assert_eq!((ours.len(), round), (theirs.len(), round), "{kind:?}");
        if let Some(at) = ours.iter().zip(&theirs).position(|(a, b)| a != b) {
            panic!("round {round}, {kind:?}: sample {at} of {channels} channels is {:x} and not {:x}", ours[at], theirs[at]);
        }
    }
    assert_eq!(most, 8);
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
        // As made for processors with AVX-512 or large ARM cores, for the others, and plain. The
        // last one moves between large and small ARM cores as it goes.
        let mut ways = [Decoder::new(), Decoder::new(), Decoder::new(), Decoder::new()];
        ways.iter_mut().for_each(|d| d.unchecked = round % 4 == 3);
        for (i, way) in ways.iter_mut().enumerate() {
            let fast = way.fast.as_mut().unwrap();
            fast.asked = u32::MAX;
            fast.wide = i != 1 && (fast.wide || cfg!(target_arch = "aarch64"));
        }
        ways[2].fast = None;
        let mut out = [vec![], vec![], vec![], vec![]];
        for (n, unit) in units.iter().enumerate() {
            if cfg!(target_arch = "aarch64") && rng.one_in(2) {
                let wide = &mut ways[3].fast.as_mut().unwrap().wide;
                *wide = !*wide;
            }
            let got: Vec<_> = ways.iter_mut().zip(&mut out).map(|(d, out)| (d.decode(unit, out), d.mismatched())).collect();
            assert!(got.iter().all(|g| *g == got[2]), "round {round}, unit {n}: {got:?}");
            errors += got[0].0.is_err() as u32;
            loud += (round % 6 == 0 && got[0].0.is_ok()) as u32;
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
        let mut out = Vec::new();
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
            out.resize(40 * channels + SPARE, 0);
            let _ = d.segment(1, &noise[4..], false, &format, Some(&mut out));
            let _ = s.header(&mut Bits::new(&noise));
        }
    }
}

/// What FFmpeg's encoder makes gives back the samples it was given, and meets its own checks.
/// Skipped where FFmpeg has no such encoder.
#[test]
fn ffmpegs_files_come_back() {
    ff::init().unwrap();
    for (truehd, (rate, layout, wide)) in [false, true].into_iter().flat_map(|t| [
        (44100, ff::ChannelLayout::STEREO, false),
        (48000, ff::ChannelLayout::MONO, true),
        (96000, ff::ChannelLayout::_5POINT1_BACK, true),
        (88200, ff::ChannelLayout::_5POINT0_BACK, false),
        (192000, ff::ChannelLayout::STEREO, true),
    ].map(|f| (t, f))) {
        // The two have other names for the same surrounds.
        let layout = match layout {
            l if truehd && l == ff::ChannelLayout::_5POINT1_BACK => ff::ChannelLayout::_5POINT1,
            l if truehd && l == ff::ChannelLayout::_5POINT0_BACK => ff::ChannelLayout::_5POINT0,
            l => l,
        };
        let Some((units, samples)) = encoded(truehd, rate, layout, wide, 30000) else { return };
        let mut d = Decoder::new();
        let mut out = Vec::new();
        for (n, u) in units.iter().enumerate() {
            d.decode(u, &mut out).unwrap_or_else(|e| panic!("unit {n}: {e}"));
            assert!(!d.mismatched(), "unit {n}'s check");
        }
        assert_eq!(d.format().unwrap().rate, rate as u32);
        assert!(out.len() >= samples.len());
        assert!(out[..samples.len()] == samples[..], "{rate} Hz");
        assert!(out == by_ffmpeg(&units), "{rate} Hz");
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
        // As in `assembly_as_the_plain_loops`.
        let mut ways: [Decoder; 4] = std::array::from_fn(|_| Decoder::with_objects());
        for (i, way) in ways.iter_mut().enumerate() {
            way.unchecked = round % 4 == 3;
            let fast = way.fast.as_mut().unwrap();
            fast.asked = u32::MAX;
            fast.wide = i != 1 && (fast.wide || cfg!(target_arch = "aarch64"));
        }
        ways[2].fast = None;
        for (n, unit) in units.iter().enumerate() {
            if cfg!(target_arch = "aarch64") && rng.one_in(2) {
                let wide = &mut ways[3].fast.as_mut().unwrap().wide;
                *wide = !*wide;
            }
            let mut out: [Vec<i32>; 4] = Default::default();
            let got: Vec<_> = ways.iter_mut().zip(&mut out).map(|(d, out)| (d.decode(unit, out), d.mismatched())).collect();
            assert!(got.iter().all(|g| *g == got[2]), "round {round}, unit {n}: {got:?}");
            assert!(out.iter().all(|o| *o == out[2]), "round {round}, unit {n}");
            if got[0].0.is_err() {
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
