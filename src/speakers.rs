//! Speaker IDs are mask bit positions, in stream order. WAV defines the first
//! 18. Keep -1 for channels with no speaker and preserve non-mask orders.
use ffmpeg_next::ffi::{self, AVChannelLayout, AVChannelOrder::*};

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

/// Same lifetime requirements as codec_order. A channel count alone cannot
/// tell whether a Blu-ray track has an LFE.
pub unsafe fn has_lfe(layout: &AVChannelLayout) -> Option<bool> {
    match layout.order {
        AV_CHANNEL_ORDER_UNSPEC => None,
        AV_CHANNEL_ORDER_NATIVE | AV_CHANNEL_ORDER_AMBISONIC => Some(layout.u.mask & (1 << 3) != 0),
        _ => Some(codec_order(layout).contains(&3)),
    }
}

/// The caller must keep the FFmpeg layout and its custom map live throughout.
pub unsafe fn codec_order(layout: &AVChannelLayout) -> Vec<i32> {
    let n = layout.nb_channels.max(0) as usize;
    match layout.order {
        AV_CHANNEL_ORDER_NATIVE => order(layout.u.mask, n),
        AV_CHANNEL_ORDER_CUSTOM => {
            // An ambisonic ID can be between the enum's named endpoints.
            // Read the integer representation without creating a Rust enum.
            let map = layout.u.map;
            (0..n).map(|i| std::ptr::addr_of!((*map.add(i)).id).cast::<i32>().read()).collect()
        }
        AV_CHANNEL_ORDER_AMBISONIC => {
            let mask = layout.u.mask;
            let ambi = n.saturating_sub(mask.count_ones() as usize);
            let base = ffi::AVChannel::AV_CHAN_AMBISONIC_BASE as i32;
            (base..).take(ambi).chain(positions(mask)).take(n).collect()
        }
        _ => vec![-1; n],
    }
}

#[cfg(any(windows, test))]
/// A channel layout to offer the device: its WASAPI mask, and for each device channel the
/// source channel feeding it (None: silence).
type Layout = (u32, Vec<Option<usize>>);

#[cfg(any(windows, test))]
/// The layouts that carry `chmap` without changing a sample, best first. WASAPI wants channels
/// in ascending mask order; speaker IDs are the bit numbers of the same mask.
/// After the source's own layout come the standard ones, as HDMI devices often take only
/// those: side and back surrounds stand in for each other, channels the source lacks are
/// silent, and mono goes to both fronts.
pub fn wasapi_layouts(chmap: &[i32], channels: usize) -> Vec<Layout> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_keep_every_channel() {
        let some = |v: &[usize]| v.iter().map(|i| Some(*i)).collect::<Vec<_>>();
        let masks = |m: &[i32]| wasapi_layouts(m, m.len()).iter().map(|l| l.0).collect::<Vec<_>>();
        assert_eq!(wasapi_layouts(&[0, 1], 2)[0], (0x3, some(&[0, 1])));
        assert_eq!(masks(&[0, 1]), [0x3, 0x3f, 0x60f, 0x63f]);
        // Centre first, as AAC orders 5.0; then 5.1 with a silent LFE.
        let l = wasapi_layouts(&[2, 0, 1, 4, 5], 5);
        assert_eq!(l[0], (0x37, some(&[1, 2, 0, 3, 4])));
        assert_eq!(l[1], (0x3f, vec![Some(1), Some(2), Some(0), None, Some(3), Some(4)]));
        // Side surrounds on a device that calls them back.
        assert_eq!(wasapi_layouts(&[0, 1, 2, 3, 9, 10], 6)[1], (0x3f, some(&[0, 1, 2, 3, 4, 5])));
        // 7.1 fits nothing smaller, and mono goes to both fronts.
        assert_eq!(masks(&[0, 1, 2, 3, 4, 5, 9, 10]), [0x63f]);
        assert_eq!(wasapi_layouts(&[2], 1)[1], (0x3, vec![Some(0), Some(0)]));
        // Layouts the mask can't describe stay as they are.
        assert_eq!(wasapi_layouts(&[0, 40], 2), [(0, some(&[0, 1]))]);
        assert_eq!(wasapi_layouts(&[], 2), [(0, some(&[0, 1]))]);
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
                assert_eq!(has_lfe(layout), Some(reference.contains(&3)));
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
                let expected = ffmpeg_next::ChannelLayout::default(n);
                let actual = codec_layout(n as usize, 0);
                assert_eq!(ffi::av_channel_layout_compare(&actual, &expected.0), 0, "{n} channels");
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
                (c"ambisonic 1+stereo", vec![1024, 1025, 1026, 1027, 0, 1]),
                (c"3C", vec![-1; 3]),
            ] {
                let mut layout = std::mem::zeroed();
                assert_eq!(ffi::av_channel_layout_from_string(&mut layout, description.as_ptr()), 0);
                assert_eq!(codec_order(&layout), expected);
                assert_eq!(has_lfe(&layout), (expected[0] != -1).then(|| expected.contains(&3)));
                ffi::av_channel_layout_uninit(&mut layout);
            }
        }
    }
}
