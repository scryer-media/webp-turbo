//! The decoder's entry points against libwebp, on images libwebp encoded and
//! on damaged copies of them.

use libwebp_oracle::{self as libwebp, Rgba, Source as Pixels};

use super::*;

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// Images that bring out different transforms and codes: a gradient with
/// noise and see-through parts, a few flat areas, and palettes.
fn image(kind: usize, width: u32, height: u32) -> Vec<u8> {
    let mut rng = 0x6b8b_4567 + kind as u32;
    let mut out = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let noise = xorshift(&mut rng);
            let pixel = match kind {
                0 => [
                    (x * 3) as u8,
                    (y * 5) as u8,
                    (x + y + noise % 5) as u8,
                    if x > y { 0xff } else { (x * 9) as u8 },
                ],
                1 => [(x / 9 * 40) as u8, (y / 7 * 30) as u8, 90, 255],
                2 => noise.to_le_bytes(),
                _ => {
                    let colors = [2, 4, 16, 200][kind - 3];
                    let i = (x / 3 + y / 2 + (noise % 11) / 10) % colors;
                    [(i * 83) as u8, (i * 29) as u8, (i * 7) as u8, 255]
                }
            };
            out.extend(pixel);
        }
    }
    out
}

const KINDS: usize = 7;

fn encode(kind: usize, width: u32, height: u32, method: i32, quality: f32) -> Vec<u8> {
    let mut config = libwebp::config();
    config.lossless = 1;
    config.exact = 1;
    config.method = method;
    config.quality = quality;
    let pixels = image(kind, width, height);
    libwebp::encode(&config, width, height, Pixels::Rgba(&pixels)).unwrap()
}

/// The data of the VP8L chunk, which libwebp writes first or after a VP8X.
fn vp8l_payload(file: &[u8]) -> Vec<u8> {
    let at = file.windows(4).position(|w| w == b"VP8L").unwrap();
    let size = u32::from_le_bytes(file[at + 4..at + 8].try_into().unwrap()) as usize;
    file[at + 8..at + 8 + size].to_vec()
}

fn riff(payload: &[u8]) -> Vec<u8> {
    let padding = payload.len() % 2;
    let mut file = b"RIFF".to_vec();
    file.extend((12 + payload.len() as u32 + padding as u32).to_le_bytes());
    file.extend(b"WEBPVP8L");
    file.extend((payload.len() as u32).to_le_bytes());
    file.extend(payload);
    file.resize(file.len() + padding, 0);
    file
}

/// Compares every output with libwebp's, or that both refuse the data. Gives
/// whether they accept it.
fn check(payload: &[u8], width: u32, height: u32, what: &str) -> bool {
    // libwebp goes on reading into the chunk's padding, so give both an even
    // size.
    let mut payload = payload.to_vec();
    payload.resize(payload.len().next_multiple_of(2), 0);
    let payload = &payload[..];
    let expected: Option<Rgba> = libwebp::decode_rgba(&riff(payload));
    let num_pixels = (width * height) as usize;
    let mut rgba = vec![0; 4 * num_pixels];
    let result = LosslessDecoder::new(payload).decode_frame(width, height, false, &mut rgba);
    assert_eq!(result.is_ok(), expected.is_some(), "{what}: {result:?}");
    let Some(expected) = expected else {
        return false;
    };
    assert_eq!((expected.width, expected.height), (width, height));
    assert!(rgba == expected.data, "{what}: pixels differ");

    let mut rgb = vec![0; 3 * num_pixels];
    LosslessDecoder::new(payload)
        .decode_frame_rgb(width, height, &mut rgb)
        .unwrap();
    assert!(
        rgb.chunks(3).eq(rgba.chunks(4).map(|p| &p[..3])),
        "{what}: RGB differs"
    );

    // The same stream without its header is that of an alpha chunk.
    let mut alpha = vec![0; num_pixels];
    LosslessDecoder::new(&payload[FRAME_HEADER_SIZE..])
        .decode_alpha(width, height, &mut |first_row, rows| {
            alpha[first_row * width as usize..][..rows.len()].copy_from_slice(rows);
        })
        .unwrap();
    assert!(
        alpha.iter().eq(rgba.iter().skip(1).step_by(4)),
        "{what}: alpha differs"
    );
    true
}

#[test]
fn every_output_matches_libwebp() {
    for kind in 0..KINDS {
        for (width, height) in [(1, 1), (1, 40), (17, 9), (64, 64), (150, 35)] {
            for (method, quality) in [(0, 0.), (4, 75.)] {
                let payload = vp8l_payload(&encode(kind, width, height, method, quality));
                let what = format!("image {kind}, {width}x{height}, method {method}");
                assert!(check(&payload, width, height, &what));
            }
        }
    }
}

#[test]
fn damaged_data_is_refused_when_libwebp_refuses_it() {
    let mut rng = 0x327b_23c6;
    let mut accepted = 0;
    for kind in 0..KINDS {
        let (width, height) = (47, 37);
        let payload = vp8l_payload(&encode(kind, width, height, 4, 75.));
        // Most of a stream is pixels, but most ways to go wrong are in what
        // comes before them.
        for i in 0..60 {
            let mut damaged = payload.clone();
            let range = if i % 3 == 0 { payload.len() } else { 60 };
            let range = range.min(payload.len()) - FRAME_HEADER_SIZE;
            for _ in 0..1 + i % 2 {
                let bit = xorshift(&mut rng) as usize % (8 * range);
                damaged[FRAME_HEADER_SIZE + bit / 8] ^= 1 << (bit % 8);
            }
            let what = format!("image {kind}, damage {i}");
            accepted += usize::from(check(&damaged, width, height, &what));
        }
        for i in 0..20 {
            let len = FRAME_HEADER_SIZE
                + xorshift(&mut rng) as usize % (payload.len() - FRAME_HEADER_SIZE);
            let what = format!("image {kind}, cut {i} at {len}");
            accepted += usize::from(check(&payload[..len], width, height, &what));
        }
    }
    assert!(accepted > 0);
}

/// Writes bits, least significant first.
#[derive(Default)]
struct BitWriter(Vec<bool>);

impl BitWriter {
    fn put(&mut self, value: u32, n_bits: u32) -> &mut Self {
        self.0.extend((0..n_bits).map(|i| value >> i & 1 != 0));
        self
    }

    /// A code with the one or two symbols given.
    fn put_simple_code(&mut self, symbols: &[u32]) -> &mut Self {
        self.put(1, 1).put(symbols.len() as u32 - 1, 1).put(1, 1);
        for &symbol in symbols {
            self.put(symbol, 8);
        }
        self
    }

    fn header(width: u32, height: u32) -> Self {
        let mut w = Self::default();
        w.put(MAGIC_BYTE, 8)
            .put(width - 1, IMAGE_SIZE_BITS)
            .put(height - 1, IMAGE_SIZE_BITS)
            .put(0, 1 + VERSION_BITS);
        w
    }

    fn bytes(&self) -> Vec<u8> {
        let byte = |bits: &[bool]| (0..bits.len()).map(|i| u8::from(bits[i]) << i).sum();
        self.0.chunks(8).map(byte).collect()
    }
}

#[test]
fn unusual_simple_codes_are_read_like_libwebp() {
    // Distance codes: a symbol the alphabet does not have, alone and beside
    // one it has, and the same symbol twice.
    for (distance, valid) in [
        (&[200][..], false),
        (&[3, 200], true),
        (&[3, 3], true),
        (&[3, 4], true),
        (&[41, 40], false),
    ] {
        let mut w = BitWriter::header(5, 4);
        // No transform, no colour cache and one group of codes.
        w.put(0, 3)
            .put_simple_code(&[7, 9])
            .put_simple_code(&[1])
            .put_simple_code(&[2, 2])
            .put_simple_code(&[255])
            .put_simple_code(distance)
            .put(0b1011_0010_1110_0101_1010, 20)
            .put(0, 32);
        let what = format!("distance symbols {distance:?}");
        assert_eq!(check(&w.bytes(), 5, 4, &what), valid, "{what}");
    }
}

#[test]
fn groups_of_codes_not_in_use_are_read_but_not_kept() {
    // Group 1500 is the only one in use; the others only have to be valid.
    for unused_distance in [0, 200] {
        let mut w = BitWriter::header(9, 6);
        w.put(0, 2).put(1, 1).put(0, 3);
        // The image of group numbers, red and green being the high and low
        // bytes. Every pixel is the same.
        w.put(0, 1)
            .put_simple_code(&[1500 & 0xff])
            .put_simple_code(&[1500 >> 8])
            .put_simple_code(&[0])
            .put_simple_code(&[0])
            .put_simple_code(&[0]);
        for group in 0..=1500 {
            let distance = if group == 700 { unused_distance } else { 0 };
            w.put_simple_code(&[group & 0xff])
                .put_simple_code(&[11])
                .put_simple_code(&[12])
                .put_simple_code(&[13])
                .put_simple_code(&[distance]);
        }
        w.put(0, 32);
        let valid = check(&w.bytes(), 9, 6, "unused groups");
        assert_eq!(valid, unused_distance == 0);
    }
}

#[test]
fn a_short_buffer_or_a_wrong_size_is_an_error() {
    let payload = vp8l_payload(&encode(0, 17, 9, 0, 0.));
    let decode = |width, height, len| {
        LosslessDecoder::new(&payload[..]).decode_frame(width, height, false, &mut vec![0; len])
    };
    assert!(decode(17, 9, 17 * 9 * 4).is_ok());
    assert!(matches!(
        decode(17, 9, 17 * 9 * 4 - 1),
        Err(DecodingError::ImageTooLarge)
    ));
    assert!(matches!(
        decode(9, 17, 17 * 9 * 4),
        Err(DecodingError::InconsistentImageSizes)
    ));
    let mut data = &payload[..4];
    assert!(matches!(
        LosslessDecoder::new(&mut data).decode_frame(17, 9, false, &mut [0; 17 * 9 * 4]),
        Err(DecodingError::BitStreamError)
    ));
}

/// Copies from as far back as the format allows, in an image with more pixels
/// than are kept while decoding.
#[test]
fn far_copies_in_a_large_image() {
    let (width, height) = (1000, 2300);
    assert!(window_len(width * height) < width * height);
    let mut rng = 0x1234_5678;
    // Noise that is repeated 1040 rows further down, except for some pixels.
    let mut pixels: Vec<[u8; 4]> = Vec::new();
    for i in 0..width * height {
        let noise = xorshift(&mut rng);
        let pixel = if i >= 1040 * width && noise % 1000 != 0 {
            pixels[i - 1040 * width]
        } else {
            let [r, g, b, _] = (noise & 0x0007_0f07).to_le_bytes();
            [r * 30, g * 16, b * 20, 255]
        };
        pixels.push(pixel);
    }
    let mut config = libwebp::config();
    config.lossless = 1;
    config.method = 0;
    config.quality = 100.;
    let encode_rows = |rows: usize| {
        let pixels = Pixels::Rgba(pixels[..rows * width].as_flattened());
        libwebp::encode(&config, width as u32, rows as u32, pixels).unwrap()
    };
    let file = encode_rows(height);
    // The repeated rows take next to no space, so they are far copies.
    let noise_len = encode_rows(1040).len();
    assert!(
        file.len() < noise_len / 10 * 11,
        "{} {noise_len}",
        file.len()
    );
    let (width, height) = (width as u32, height as u32);
    assert!(check(&vp8l_payload(&file), width, height, "far copies"));
}
