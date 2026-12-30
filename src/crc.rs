//! Checksums that several formats have: CRCs with the top bit first, by tables, and LAME's CRC-16. The CRC-32 of ZIP files
//! is `crc32fast`'s, FLAC's two are in `flac::crc`.

/// What a byte becomes, and what it becomes when up to seven others follow it, in a CRC that takes the top bit first. One of
/// fewer than 32 bits is in the upper ones, and so is its polynomial.
pub type Tables = [[u32; 256]; 8];

pub const fn tables(polynomial: u32) -> Tables {
    let mut t = [[0; 256]; 8];
    let mut n = 0;
    while n < 8 * 256 {
        let (k, i) = (n / 256, n % 256);
        let mut c = if k == 0 { (i as u32) << 24 } else { t[k - 1][i] };
        let mut bit = 0;
        while bit < 8 {
            c = c << 1 ^ if c >> 31 == 1 { polynomial } else { 0 };
            bit += 1;
        }
        t[k][i] = c;
        n += 1;
    }
    t
}

/// Goes on with a CRC.
pub fn more(t: &Tables, mut crc: u32, data: &[u8]) -> u32 {
    let (eights, rest) = data.as_chunks::<8>();
    for b in eights {
        let a = (crc ^ u32::from_be_bytes([b[0], b[1], b[2], b[3]])).to_be_bytes();
        crc = t[7][a[0] as usize] ^ t[6][a[1] as usize] ^ t[5][a[2] as usize] ^ t[4][a[3] as usize]
            ^ t[3][b[4] as usize] ^ t[2][b[5] as usize] ^ t[1][b[6] as usize] ^ t[0][b[7] as usize];
    }
    rest.iter().fold(crc, |c, b| c << 8 ^ t[0][(c >> 24) as usize ^ usize::from(*b)])
}

/// Goes on with the CRC-32 of Ogg's pages, which begins with 0, and of a transport stream's tables, which begins with all ones.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    static TABLES: Tables = tables(0x04c1_1db7);
    more(&TABLES, crc, data)
}

/// Goes on with the CRC-16 of LAME's tag: polynomial 0x8005, the lowest bit first, from 0 on.
pub fn crc16(mut crc: u16, data: &[u8]) -> u16 {
    static T: [[u16; 256]; 8] = {
        let mut t = [[0; 256]; 8];
        let mut n = 0;
        while n < 8 * 256 {
            let (k, i) = (n / 256, n % 256);
            let mut c = if k == 0 { i as u16 } else { t[k - 1][i] };
            let mut bit = 0;
            while bit < 8 {
                c = c >> 1 ^ if c & 1 != 0 { 0xa001 } else { 0 };
                bit += 1;
            }
            t[k][i] = c;
            n += 1;
        }
        t
    };
    let (eights, rest) = data.as_chunks::<8>();
    for b in eights {
        let [low, high] = crc.to_le_bytes();
        crc = T[7][(b[0] ^ low) as usize] ^ T[6][(b[1] ^ high) as usize] ^ T[5][b[2] as usize] ^ T[4][b[3] as usize]
            ^ T[3][b[4] as usize] ^ T[2][b[5] as usize] ^ T[1][b[6] as usize] ^ T[0][b[7] as usize];
    }
    rest.iter().fold(crc, |c, b| c >> 8 ^ T[0][(c as u8 ^ b) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All lengths as a bit at a time, and what the catalogues of CRCs have for these digits: "MPEG-2", "ARC".
    #[test]
    fn eight_bytes_at_a_time_as_one() {
        assert_eq!((crc32(!0, b"123456789"), crc16(0, b"123456789")), (0x0376_e6e7, 0xbb3d));
        let data: Vec<u8> = (0..1000u32).map(|n| (n.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let (mut top, mut low) = (0x1234_5678u32, 0x1234u16);
        for (n, b) in data.iter().enumerate() {
            assert_eq!((crc32(0x1234_5678, &data[..n]), crc16(0x1234, &data[..n])), (top, low), "{n} bytes");
            assert_eq!(crc32(crc32(0x1234_5678, &data[..n / 3]), &data[n / 3..n]), top, "{n} bytes");
            top = (0..8).fold(top ^ u32::from(*b) << 24, |c, _| c << 1 ^ if c >> 31 == 1 { 0x04c1_1db7 } else { 0 });
            low = (0..8).fold(low ^ u16::from(*b), |c, _| c >> 1 ^ if c & 1 == 1 { 0xa001 } else { 0 });
        }
    }
}
