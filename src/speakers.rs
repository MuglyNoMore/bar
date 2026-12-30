//! Speaker IDs are mask bit positions, in stream order. WAV defines the first
//! 18. Keep -1 for channels with no speaker and preserve non-mask orders.
use ffmpeg_sys_next::{self as ffi, AVChannelLayout, AVChannelOrder::*};

/// The first layout for a count is the codec default. Formats such as FLAC
/// and DVD-Audio carry their own assignments, which take precedence.
const LAYOUTS: &[(u64, &str)] = &[
    (0x4, "1.0"), (0x3, "2.0"),
    (0xb, "2.1"), (0x7, "3.0"), (0x103, "3.0(back)"),
    (0x107, "4.0"), (0x33, "4.0 (quad)"), (0x603, "quad(side)"), (0xf, "3.1"),
    (0x37, "5.0"), (0x607, "5.0(side)"), (0x10f, "4.1"),
    (0x3f, "5.1"), (0x60f, "5.1(side)"), (0x707, "6.0"), (0x6c3, "6.0(front)"),
    (0x500f, "3.1.2"), (0x137, "hexagonal"),
    (0x70f, "6.1"), (0x13f, "6.1(back)"), (0x6cb, "6.1(front)"), (0x637, "7.0"), (0x6c7, "7.0(front)"),
    (0x63f, "7.1"), (0xff, "7.1(wide)"), (0x6cf, "7.1(wide-side)"),
    (0x560f, "5.1.2"), (0x503f, "5.1.2(back)"), (0x737, "octagonal"), (0x2d033, "cube"),
    (0x2d60f, "5.1.4"), (0x2fe0f, "5.1.6"), (0x563f, "7.1.2"), (0x2d63f, "7.1.4"),
    (0x2fe3f, "7.1.6"), (0x80001563f, "7.2.3"), (0x2d6ff, "9.1.4"),
    (0x300002d6ff, "9.1.6"), (0x18003f737, "hexadecagonal"),
    (0x6000000000000000, "binaural"), (0x60000000, "downmix"), (0x1f80003ffff, "22.2"),
];

pub fn default_mask(channels: usize) -> u64 {
    LAYOUTS.iter().find(|(m, _)| m.count_ones() as usize == channels).map_or(0, |&(m, _)| m)
}

fn mask(ids: &[i32]) -> Option<u64> {
    let mut bits = 0;
    for &id in ids {
        let bit = 1u64.checked_shl(id as u32)?;
        if bits & bit != 0 { return None; }
        bits |= bit;
    }
    Some(bits)
}

pub fn name(ids: &[i32]) -> Option<&'static str> {
    let bits = mask(ids)?;
    LAYOUTS.iter().find(|(m, _)| *m == bits).map(|&(_, name)| name)
}

/// The set of WAV speakers, even when the source needs reordering first.
pub fn wav_mask(ids: &[i32]) -> u32 {
    mask(ids).filter(|m| m >> 18 == 0).unwrap_or(0) as u32
}

pub fn positions(mut bits: u64) -> impl Iterator<Item = i32> {
    std::iter::from_fn(move || {
        if bits == 0 { return None; }
        let id = bits.trailing_zeros();
        bits &= bits - 1;
        Some(id as i32)
    })
}

/// WavPack can leave the last few speakers unspecified.
pub fn order(mask: u64, channels: usize) -> Vec<i32> {
    positions(mask).chain(std::iter::repeat(-1)).take(channels).collect()
}

/// The speakers to mix a source by: where none of its channels names one, as in a plain WAV, those that FLAC has for so many.
pub fn named(ids: &[i32]) -> Vec<i32> {
    const MASKS: [u64; 8] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f];
    match MASKS.get(ids.len().wrapping_sub(1)) {
        Some(&mask) if ids.iter().all(|&id| id < 0) => positions(mask).collect(),
        _ => ids.to_vec(),
    }
}

/// At the codec boundary, create a mask layout with no owned channel map.
pub fn codec_layout(channels: usize, mask: u32) -> AVChannelLayout {
    let mask = if mask.count_ones() as usize == channels { mask as u64 } else { default_mask(channels) };
    AVChannelLayout {
        order: if mask == 0 { AV_CHANNEL_ORDER_UNSPEC } else { AV_CHANNEL_ORDER_NATIVE },
        nb_channels: channels as i32,
        u: ffi::AVChannelLayout__bindgen_ty_1 { mask },
        opaque: std::ptr::null_mut(),
    }
}

/// The caller must keep the FFmpeg layout and its custom map live throughout.
pub unsafe fn codec_order(layout: &AVChannelLayout) -> Vec<i32> {
    let n = layout.nb_channels.max(0) as usize;
    match layout.order {
        AV_CHANNEL_ORDER_NATIVE => order(layout.u.mask, n),
        AV_CHANNEL_ORDER_CUSTOM => {
            // An ID can be one that the enum doesn't name: read the number without creating a Rust enum.
            let map = layout.u.map;
            (0..n).map(|i| std::ptr::addr_of!((*map.add(i)).id).cast::<i32>().read()).collect()
        }
        // No speakers are named, or it is ambisonic sound, which has none.
        _ => vec![-1; n],
    }
}

#[cfg(any(windows, target_os = "linux", test))]
/// A channel layout to offer the device: the mask of its speakers, and for each device channel the
/// source channel feeding it (None: silence).
type Layout = (u32, Vec<Option<usize>>);

#[cfg(any(windows, target_os = "linux", test))]
/// The layouts that carry `chmap` without changing a sample, best first, their channels in
/// ascending mask order, as WASAPI wants them; speaker IDs are the bit numbers of the same mask.
/// After the source's own layout come the standard ones, as HDMI devices often take only
/// those: side and back surrounds stand in for each other, channels the source lacks are
/// silent, and mono goes to both fronts.
pub fn device_layouts(chmap: &[i32], channels: usize) -> Vec<Layout> {
    let own = wav_mask(chmap);
    if own == 0 || chmap.len() != channels {
        return vec![(0, (0..channels).map(Some).collect())];
    }
    let find = |c: i32| chmap.iter().position(|s| *s == c);
    let mut all: Vec<Layout> = Vec::new();
    for mask in [own, 0x3, 0x3f, 0x60f, 0x63f] {
        let ids = positions(mask.into());
        let map: Vec<Option<usize>> = ids
            .map(|c| {
                let twin = match c {
                    4 | 5 => c + 5,
                    9 | 10 => c - 5,
                    _ => return find(c).or(if own == 0x4 && mask == 0x3 { Some(0) } else { None }),
                };
                // The twin only stands in when it has no place of its own.
                find(c).or_else(|| if mask & (1 << twin) == 0 { find(twin) } else { None })
            })
            .collect();
        let complete = (0..channels).all(|s| map.contains(&Some(s)));
        if complete && !all.iter().any(|l| l.0 == mask) {
            all.push((mask, map));
        }
    }
    all
}

/// For a device that doesn't take `channels`, as HDMI on Linux takes even numbers only: the speakers of the first
/// layout whose number of channels `takes` agrees to, and for each the source channel feeding it. The speaker is -1
/// where there is none.
#[cfg(any(target_os = "linux", test))]
pub fn padded(chmap: &[i32], channels: usize, mut takes: impl FnMut(usize) -> bool) -> Option<(Vec<i32>, Vec<Option<usize>>)> {
    for (mask, map) in device_layouts(chmap, channels) {
        if map.len() > channels && takes(map.len()) {
            return Some((positions(mask.into()).collect(), map));
        }
    }
    // Speakers that no such layout has, or unknown ones: one silent channel more.
    takes(channels + 1).then(|| {
        let ids = if chmap.len() == channels { chmap.to_vec() } else { vec![-1; channels] };
        (ids.into_iter().chain([-1]).collect(), (0..channels).map(Some).chain([None]).collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unnamed_channels_get_speakers() {
        for n in 1..=8 {
            let ids = named(&vec![-1; n]);
            assert_eq!((ids.len(), wav_mask(&ids).count_ones() as usize), (n, n));
        }
        assert_eq!((named(&[-1, -1]), named(&[-1; 4])), (vec![0, 1], vec![0, 1, 4, 5]));
        for as_it_is in [&[1, 0][..], &[0, 1, -1], &[-1; 9], &[]] {
            assert_eq!(named(as_it_is), as_it_is);
        }
    }

    #[test]
    fn layouts_keep_every_channel() {
        let some = |v: &[usize]| v.iter().map(|i| Some(*i)).collect::<Vec<_>>();
        let masks = |m: &[i32]| device_layouts(m, m.len()).iter().map(|l| l.0).collect::<Vec<_>>();
        assert_eq!(device_layouts(&[0, 1], 2)[0], (0x3, some(&[0, 1])));
        assert_eq!(masks(&[0, 1]), [0x3, 0x3f, 0x60f, 0x63f]);
        // Centre first, as AAC orders 5.0; then 5.1 with a silent LFE.
        let l = device_layouts(&[2, 0, 1, 4, 5], 5);
        assert_eq!(l[0], (0x37, some(&[1, 2, 0, 3, 4])));
        assert_eq!(l[1], (0x3f, vec![Some(1), Some(2), Some(0), None, Some(3), Some(4)]));
        // Side surrounds on a device that calls them back.
        assert_eq!(device_layouts(&[0, 1, 2, 3, 9, 10], 6)[1], (0x3f, some(&[0, 1, 2, 3, 4, 5])));
        // 7.1 fits nothing smaller, and mono goes to both fronts.
        assert_eq!(masks(&[0, 1, 2, 3, 4, 5, 9, 10]), [0x63f]);
        assert_eq!(device_layouts(&[2], 1)[1], (0x3, vec![Some(0), Some(0)]));
        // Layouts the mask can't describe stay as they are.
        assert_eq!(device_layouts(&[0, 40], 2), [(0, some(&[0, 1]))]);
        assert_eq!(device_layouts(&[], 2), [(0, some(&[0, 1]))]);
    }

    /// A device that takes only 2, 4, 6 and 8 channels.
    #[test]
    fn odd_numbers_of_channels_are_padded() {
        let even = |m: &[i32], n: usize| padded(m, n, |n| [2, 4, 6, 8].contains(&n));
        let some = |v: &[i32]| v.iter().map(|i| usize::try_from(*i).ok()).collect::<Vec<_>>();
        // Mono on both sides, 3.0 and 5.0 as 5.1, 2.1 too.
        assert_eq!(even(&[2], 1), Some((vec![0, 1], some(&[0, 0]))));
        assert_eq!(even(&[0, 1, 2], 3), Some((vec![0, 1, 2, 3, 4, 5], some(&[0, 1, 2, -1, -1, -1]))));
        assert_eq!(even(&[0, 1, 3], 3), Some((vec![0, 1, 2, 3, 4, 5], some(&[0, 1, -1, 2, -1, -1]))));
        assert_eq!(even(&[0, 1, 2, 4, 5], 5), Some((vec![0, 1, 2, 3, 4, 5], some(&[0, 1, 2, -1, 3, 4]))));
        assert_eq!(even(&[0, 1, 2, 9, 10], 5), Some((vec![0, 1, 2, 3, 4, 5], some(&[0, 1, 2, -1, 3, 4]))));
        // 6.1 has a speaker of its own behind, and unknown ones stay in their order.
        assert_eq!(even(&[0, 1, 2, 3, 8, 9, 10], 7), Some((vec![0, 1, 2, 3, 8, 9, 10, -1], some(&[0, 1, 2, 3, 4, 5, 6, -1]))));
        assert_eq!(even(&[], 3), Some((vec![-1; 4], some(&[0, 1, 2, -1]))));
        // Nothing holds nine, and stereo only is no place for five.
        assert_eq!(even(&[-1; 9], 9), None);
        assert_eq!(padded(&[0, 1, 2, 4, 5], 5, |n| n == 2), None);
    }

    #[test]
    fn standard_layouts_match_ffmpeg() {
        // SAFETY: standard layouts have static lifetime. The description
        // buffer is large enough for every standard name.
        unsafe {
            let mut it = std::ptr::null_mut();
            let mut count = 0;
            while let Some(layout) = ffi::av_channel_layout_standard(&mut it).as_ref() {
                let ids = codec_order(layout);
                let reference: Vec<_> = (0..layout.nb_channels as u32)
                    .map(|i| ffi::av_channel_layout_channel_from_index(layout, i) as i32).collect();
                assert_eq!(ids, reference);
                assert_eq!(mask(&ids), Some(layout.u.mask));
                let mut buf = [0; 128];
                let len = ffi::av_channel_layout_describe(layout, buf.as_mut_ptr(), buf.len());
                assert!(len > 0 && (len as usize) < buf.len());
                let label = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
                let display = match label { "mono" => "1.0", "stereo" => "2.0", "quad" => "4.0 (quad)", _ => label };
                assert_eq!(name(&ids), Some(display));
                count += 1;
            }
            assert_eq!(count, LAYOUTS.len());
            for n in 1..=64 {
                let mut expected = std::mem::zeroed();
                ffi::av_channel_layout_default(&mut expected, n);
                let actual = codec_layout(n as usize, 0);
                assert_eq!(ffi::av_channel_layout_compare(&actual, &expected), 0, "{n} channels");
            }
        }
    }

    #[test]
    fn explicit_partial_and_unordered_layouts() {
        assert_eq!(order(0x33, 6), [0, 1, 4, 5, -1, -1]);
        assert_eq!(wav_mask(&[2, 0, 1]), 7);
        assert_eq!(wav_mask(&[0, 0]), 0);
        assert_eq!(wav_mask(&[0, 18]), 0);
        // SAFETY: FFmpeg owns each parsed layout until uninit below.
        unsafe {
            for (description, expected) in [
                (c"FC+FL+FR+LFE", vec![2, 0, 1, 3]),
                (c"ambisonic 1", vec![-1; 4]),
                (c"3C", vec![-1; 3]),
            ] {
                let mut layout = std::mem::zeroed();
                assert_eq!(ffi::av_channel_layout_from_string(&mut layout, description.as_ptr()), 0);
                assert_eq!(codec_order(&layout), expected);
                ffi::av_channel_layout_uninit(&mut layout);
            }
        }
    }
}
