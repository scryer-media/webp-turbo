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

/// All of an image as RGBA.
fn whole(width: u32, height: u32) -> Output {
    Output::new(PixelLayout::RGBA, Window::full(width, height))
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
    let result = LosslessDecoder::new(payload, Budget::UNLIMITED).decode_frame(
        width,
        height,
        whole(width, height),
        &mut rgba,
    );
    assert_eq!(result.is_ok(), expected.is_some(), "{what}: {result:?}");
    let Some(expected) = expected else {
        return false;
    };
    assert_eq!((expected.width, expected.height), (width, height));
    assert!(rgba == expected.data, "{what}: pixels differ");

    // Into a buffer that cannot hold pixels.
    let mut bytes = vec![0; 4 * num_pixels + 1];
    let unaligned = usize::from(bytes.as_ptr().addr().is_multiple_of(4));
    let unaligned = &mut bytes[unaligned..][..4 * num_pixels];
    LosslessDecoder::new(payload, Budget::UNLIMITED)
        .decode_frame(width, height, whole(width, height), unaligned)
        .unwrap();
    assert!(unaligned == rgba, "{what}: unaligned pixels differ");

    let mut rgb = vec![0; 3 * num_pixels];
    let rgb_output = Output::new(PixelLayout::RGB, Window::full(width, height));
    LosslessDecoder::new(payload, Budget::UNLIMITED)
        .decode_frame(width, height, rgb_output, &mut rgb)
        .unwrap();
    assert!(
        rgb.chunks(3).eq(rgba.chunks(4).map(|p| &p[..3])),
        "{what}: RGB differs"
    );

    // The same stream without its header is that of an alpha chunk.
    let mut alpha = vec![0; num_pixels];
    let data = &payload[FRAME_HEADER_SIZE..];
    let rows = height as usize;
    let mut image = AlphaImage::new(data, width, height, rows, Budget::UNLIMITED).unwrap();
    image
        .decode(data, rows, &mut |first_row, rows| {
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

    /// A code given by the length for each symbol, from the first on.
    fn put_code(&mut self, lengths: &[u32]) -> &mut Self {
        // The code for the lengths: 4 bits each for 0 to 15, and no repeats.
        self.put(0, 1).put(CODE_LENGTH_CODES as u32 - 4, 4);
        for symbol in CODE_LENGTH_CODE_ORDER {
            self.put(if symbol < 16 { 4 } else { 0 }, 3);
        }
        self.put(1, 1).put(4, 3).put(lengths.len() as u32 - 2, 10);
        for &len in lengths {
            self.put(len.reverse_bits() >> 28, 4);
        }
        self
    }

    /// A code with two symbols, the first being that of a zero bit.
    fn put_two(&mut self, first: usize, second: usize) -> &mut Self {
        let mut lengths = vec![0; second + 1];
        lengths[first] = 1;
        lengths[second] = 1;
        self.put_code(&lengths)
    }

    /// Codes with one symbol, for blue, alpha and distances.
    fn put_rest(&mut self) -> &mut Self {
        self.put_simple_code(&[3])
            .put_simple_code(&[255])
            .put_simple_code(&[0])
    }

    /// Bits without a pattern.
    fn put_noise(&mut self, n_bits: usize) -> &mut Self {
        let mut rng = 0x2545_f491;
        self.0
            .extend((0..n_bits).map(|_| xorshift(&mut rng) & 0x400 != 0));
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
        LosslessDecoder::new(&payload[..], Budget::UNLIMITED).decode_frame(
            width,
            height,
            whole(width, height),
            &mut vec![0; len],
        )
    };
    assert!(decode(17, 9, 17 * 9 * 4).is_ok());
    assert!(matches!(
        decode(17, 9, 17 * 9 * 4 - 1),
        Err(DecodeError::BufferLength { .. })
    ));
    assert!(matches!(
        decode(9, 17, 17 * 9 * 4),
        Err(DecodeError::Malformed(Malformed::ImageSize))
    ));
    let data = &payload[..4];
    assert!(matches!(
        LosslessDecoder::new(data, Budget::UNLIMITED).decode_frame(
            17,
            9,
            whole(17, 9),
            &mut [0; 17 * 9 * 4]
        ),
        Err(DecodeError::Malformed(Malformed::Lossless(
            LosslessError::Data
        )))
    ));
}

/// Copies from as far back as the format allows, in an image with more pixels
/// than are kept while decoding.
#[test]
fn far_copies_in_a_large_image() {
    let (width, height) = (1000, 2300);
    assert!(2 * MAX_DISTANCE < width * height);
    let mut rng = 0x1234_5678;
    // Noise that is repeated 1040 rows further down, except for some pixels.
    let mut pixels: Vec<[u8; 4]> = Vec::new();
    for i in 0..width * height {
        let noise = xorshift(&mut rng);
        let pixel = if i >= 1040 * width && !noise.is_multiple_of(1000) {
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

/// Copies from the furthest pixel that a distance symbol can reach, in an image
/// with more pixels than are kept while decoding.
#[test]
fn the_furthest_pixel_of_every_distance_symbol_is_kept() {
    let mut rng = 0x7a5c_3b1d;
    for width in [2, 5, 41] {
        let num_pixels = width * (30_000 / width);
        for symbol in 0..=24 {
            for cache_bits in [0, 3] {
                let mut w = BitWriter::header(width as u32, (num_pixels / width) as u32);
                w.put(0, 1).put(u32::from(cache_bits > 0), 1);
                if cache_bits > 0 {
                    w.put(cache_bits, 4);
                }
                w.put(0, 1);
                // 12 literals, and copies of 1, 2, 4 or 33 to 48 pixels.
                let mut lengths = vec![0; NUM_LITERAL_CODES + 11];
                (0..12).for_each(|i| lengths[20 * i] = 4);
                for i in [0, 1, 3, 10] {
                    lengths[NUM_LITERAL_CODES + i] = 4;
                }
                w.put_code(&lengths).put_simple_code(&[1, 2]);
                w.put_simple_code(&[3]).put_simple_code(&[255]);
                w.put_simple_code(&[symbol]);
                let extra_bits = (symbol.max(2) - 2) >> 1;
                let last_code = match symbol {
                    0..4 => symbol + 1,
                    _ => (3 + (symbol & 1)) << extra_bits,
                };
                let mut hdr = Metadata::EMPTY;
                hdr.last_dist_symbol = symbol as usize;
                let longest = hdr.longest_distance(width);
                assert!(longest >= plane_code_to_distance(width, last_code as usize));
                assert!(hdr.window_len(width, num_pixels / width) < num_pixels);
                let mut pos = 0;
                while pos < num_pixels {
                    let random = xorshift(&mut rng) >> 4;
                    let can_copy = pos >= longest && num_pixels - pos >= 48;
                    let i = if can_copy { random % 16 } else { random % 12 };
                    w.put(i.reverse_bits() >> 28, 4);
                    if i < 12 {
                        w.put(random >> 8 & 1, 1);
                        pos += 1;
                        continue;
                    }
                    let extra = random >> 9 & 15;
                    if i == 15 {
                        w.put(extra, 4);
                    }
                    pos += [1, 2, 4, 33 + extra as usize][i as usize - 12];
                    // Most are from as far as can be.
                    let nearer = if random >> 13 & 7 == 0 {
                        random >> 16
                    } else {
                        0
                    };
                    w.put(!nearer, extra_bits);
                }
                let what = format!("width {width}, symbol {symbol}, {cache_bits} cache bits");
                let height = (num_pixels / width) as u32;
                assert!(check(&w.bytes(), width as u32, height, &what), "{what}");
            }
        }
    }
}

/// Codes as long as they can be, so that a pixel takes 60 bits, in data that
/// ends anywhere.
#[test]
fn the_longest_codes_are_read_up_to_the_end_of_the_data() {
    let lengths: Vec<u32> = (1..=15).chain([15]).collect();
    let (width, height) = (7, 5);
    for ones in [true, false] {
        // Without and with bits for alpha.
        for alpha in [false, true] {
            let mut w = BitWriter::header(width, height);
            w.put(0, 3)
                .put_code(&lengths)
                .put_code(&lengths)
                .put_code(&lengths);
            if alpha {
                w.put_code(&lengths);
            } else {
                w.put_simple_code(&[255]);
            }
            w.put_simple_code(&[0]);
            let start = w.bytes().len();
            if ones {
                w.0.resize(w.0.len() + 60 * 35, true);
            } else {
                w.put_noise(60 * 35);
            }
            let bytes = w.bytes();
            assert!(check(&bytes, width, height, "all of the data"));
            let mut refused = 0;
            for len in start..bytes.len() {
                let what = format!("ones {ones}, alpha {alpha}, {len} bytes");
                refused += usize::from(!check(&bytes[..len], width, height, &what));
            }
            assert!(refused > 0);
        }
    }
}

/// Images large enough for tables that give several channels, whole and cut near
/// the end and elsewhere.
#[test]
fn large_images_are_read_like_libwebp() {
    let (width, height) = (230, 190);
    for kind in 0..KINDS {
        for (method, quality) in [(0, 0.), (4, 75.)] {
            let payload = vp8l_payload(&encode(kind, width, height, method, quality));
            let what = format!("image {kind}, method {method}");
            assert!(check(&payload, width, height, &what));
            for cut in [1, 9, 26, payload.len() / 2] {
                let len = payload.len().saturating_sub(cut).max(FRAME_HEADER_SIZE + 1);
                check(
                    &payload[..len],
                    width,
                    height,
                    &format!("{what}, {len} bytes"),
                );
            }
        }
    }

    // Codes of every length, some too long for such a table.
    let lengths: Vec<u32> = (1..=15).chain([15]).collect();
    for alpha in [false, true] {
        let mut w = BitWriter::header(width, height);
        w.put(0, 3)
            .put_code(&lengths)
            .put_code(&lengths)
            .put_code(&lengths);
        if alpha {
            w.put_code(&lengths);
        } else {
            w.put_simple_code(&[255]);
        }
        w.put_simple_code(&[0]);
        w.put_noise(12 * (width * height) as usize);
        let what = format!("codes of every length, alpha {alpha}");
        assert!(check(&w.bytes(), width, height, &what));
    }

    // Codes of 3 bits for green and red, so that all, most or few pixels fit
    // whole in such a table.
    for blue in [3, 6, 7, 8] {
        for alpha in [false, true] {
            let mut w = BitWriter::header(width, height);
            w.put(0, 3).put_code(&[3; 8]).put_code(&[3; 8]);
            // Half of the pixels have a short code for blue.
            let mut lengths = vec![1];
            lengths.resize(1 + (1 << (blue - 1)), blue);
            w.put_code(&lengths);
            if alpha {
                w.put_code(&[2; 4]);
            } else {
                w.put_simple_code(&[200]);
            }
            w.put_simple_code(&[0]);
            w.put_noise(16 * (width * height) as usize);
            let what = format!("blue codes of {blue} bits, alpha {alpha}");
            assert!(check(&w.bytes(), width, height, &what));
        }
    }
}

/// Going back from the last pixel leaves the same colours as inserting all in
/// order.
#[test]
fn a_small_colour_cache_has_the_last_colour_of_each_key() {
    let mut rng = 0x1357_9bdf;
    for bits in 1..=MAX_CACHE_BITS {
        let mut memory = Budget::UNLIMITED;
        let mut cache = ColorCache::new(bits, &mut memory).unwrap();
        let mut in_order = cache.clone();
        assert_eq!(cache.as_small().is_some(), bits <= 5);
        let Some(mut small) = cache.as_small() else {
            continue;
        };
        for num_colors in [1, 2, 5, 40] {
            // Transparent black is what an unused key has.
            let mut colors = vec![0];
            colors.resize_with(num_colors, || xorshift(&mut rng));
            for len in 0..200 {
                let mut color = || colors[(xorshift(&mut rng) >> 8) as usize % num_colors];
                let first = color();
                small.insert(first);
                in_order.insert(first);
                let pixels: Vec<u32> = (0..len).map(|_| color()).collect();
                for &pixel in &pixels {
                    small.expect(pixel);
                }
                small.insert_all(pixels.iter().copied());
                in_order.insert_all(pixels.iter().copied());
                for key in 0..1 << bits {
                    assert_eq!(small.get(key), in_order.get(key), "{bits} bits, key {key}");
                }
            }
        }
    }
}

/// Copies from before the image and past its end are refused, and those that
/// repeat a pattern are as in libwebp.
#[test]
fn copies_stay_inside_the_image() {
    const LEN: usize = 20 * 10;
    let distances = (1..=17).chain([31, 32, 33, 34, 35, 63, 64, 65, 72]);
    for distance in distances {
        for literals in [0, distance - 1, distance, distance + 1, 90] {
            for length in [33, 40, 47, 48] {
                // In the middle or up to the end, and one pixel past that.
                for before in [literals, LEN - length, LEN - length + 1] {
                    let mut w = BitWriter::header(20, 10);
                    // Green is a zero bit, and then red is a bit. A length has
                    // four more bits.
                    w.put(0, 3)
                        .put_two(5, 256 + 10)
                        .put_simple_code(&[1, 2])
                        .put_simple_code(&[3])
                        .put_simple_code(&[255])
                        .put_simple_code(&[13, 14]);
                    let mut rng = 0x1357_9bdf;
                    let mut put_literals = |w: &mut BitWriter, n: usize| {
                        for _ in 0..n {
                            w.put(0, 1).put(xorshift(&mut rng) >> 9 & 1, 1);
                        }
                    };
                    put_literals(&mut w, before);
                    w.put(1, 1).put(length as u32 - 33, 4);
                    // The first 120 distance codes are for pixels nearby.
                    if distance <= 8 {
                        w.put(0, 1).put(distance as u32 + 23, 5);
                    } else {
                        w.put(1, 1).put(distance as u32 - 9, 6);
                    }
                    put_literals(&mut w, LEN.saturating_sub(before + length));
                    w.put(0, 32).put(0, 32);
                    let what = format!("{length} from {distance} back at {before}");
                    let valid = check(&w.bytes(), 20, 10, &what);
                    assert_eq!(
                        valid,
                        distance <= before && before + length <= LEN,
                        "{what}"
                    );
                }
            }
        }
    }
}

/// The alphabet of the green symbols ends with the colours of the cache.
#[test]
fn a_code_has_no_symbols_past_the_colour_cache() {
    for cache_bits in 0..=12 {
        let size = if cache_bits == 0 { 0 } else { 1 << cache_bits };
        for past_the_end in [0, 1] {
            let last = LEN_CODE_LIMIT + size - 1 + past_the_end;
            let mut w = BitWriter::header(9, 6);
            w.put(0, 1);
            if cache_bits == 0 {
                w.put(0, 1);
            } else {
                w.put(1, 1).put(cache_bits, 4);
            }
            w.put(0, 1);
            // Up to 1025 lengths can be asked for with 10 bits.
            if last < 1025 {
                w.put_two(5, last);
            } else {
                w.put_simple_code(&[5, 6]);
            }
            // With no cache the last symbol is a copy, here of 3073 pixels or
            // more, so none is used.
            w.put_simple_code(&[1]).put_rest();
            if cache_bits == 0 {
                w.0.resize(w.0.len() + 200, false);
            } else {
                w.put_noise(200);
            }
            let what = format!("{cache_bits} bits, symbol {last}");
            let valid = check(&w.bytes(), 9, 6, &what);
            let expected = cache_bits <= MAX_CACHE_BITS && (last >= 1025 || past_the_end == 0);
            assert_eq!(valid, expected, "{what}");
        }
    }
}

/// Colours of the cache between literals and copies, some of them from before
/// anything was put there.
#[test]
fn cached_colours_and_copies_are_read_like_libwebp() {
    const WIDTH: usize = 20;
    const HEIGHT: usize = 300;
    let mut rng = 0x4d59_5df4;
    // Without a palette, and with one and nothing but indices, which can be the
    // same as a colour that was never put in the cache.
    for (cache_bits, palette, rest) in [1, 2, 3, 4, 7, 10]
        .into_iter()
        .flat_map(|bits| [(bits, false, 0), (bits, true, 0), (bits, true, 9)])
    {
        // 16 green symbols of 4 bits: colours of the cache, copies of 1, 2, 4
        // or 33 to 48 pixels, and literals.
        let cached = 8.min(1 << cache_bits);
        let step = ((1 << cache_bits) / cached).min(90);
        let mut symbols: Vec<usize> = (0..12 - cached).map(|i| 7 * i).collect();
        let num_literals = symbols.len();
        symbols.extend([0, 1, 3, 10].map(|i| NUM_LITERAL_CODES + i));
        symbols.extend((0..cached).map(|i| LEN_CODE_LIMIT + i * step));
        let lengths = |symbols: &[usize], len: u32| {
            let mut lengths = vec![0; symbols[symbols.len() - 1] + 1];
            for &symbol in symbols {
                lengths[symbol] = len;
            }
            lengths
        };
        // How many of 16 pixels are copies.
        for copies in [0, 1, 4, 12] {
            let mut w = BitWriter::header(WIDTH as u32, HEIGHT as u32);
            if palette {
                // 200 colours, each a little more than the one before.
                w.put(1, 1).put(3, 2).put(199, 8).put(0, 1);
                w.put_simple_code(&[1, 7])
                    .put_simple_code(&[2])
                    .put_rest()
                    .put_noise(200);
            }
            w.put(0, 1).put(1, 1).put(cache_bits, 4).put(0, 1);
            w.put_code(&lengths(&symbols, 4));
            if palette {
                w.put_simple_code(&[rest])
                    .put_simple_code(&[0])
                    .put_simple_code(&[rest]);
            } else {
                w.put_simple_code(&[1, 2])
                    .put_simple_code(&[3])
                    .put_simple_code(&[255]);
            }
            w
                // The pixel above, the one before, the one above that, and 9 to
                // 72 pixels back.
                .put_code(&lengths(&[0, 1, 2, 14], 2));
            let start = w.bytes().len();
            let mut pos = 0;
            while pos < WIDTH * HEIGHT {
                let random = xorshift(&mut rng) as usize >> 4;
                let left = WIDTH * HEIGHT - pos;
                let mut i = random % 12;
                if i >= num_literals {
                    i += 4;
                }
                if pos >= 80 && left >= 48 && random >> 8 & 15 < copies {
                    i = num_literals + (random >> 12 & 3);
                }
                w.put((i as u32).reverse_bits() >> 28, 4);
                if i < num_literals {
                    if !palette {
                        w.put(random as u32 >> 14 & 1, 1);
                    }
                    pos += 1;
                } else if i < num_literals + 4 {
                    let extra = random >> 14 & 15;
                    if i == num_literals + 3 {
                        w.put(extra as u32, 4);
                    }
                    pos += [1, 2, 4, 33 + extra][i - num_literals];
                    let distance = random as u32 >> 18 & 3;
                    w.put(distance.reverse_bits() >> 30, 2);
                    if distance == 3 {
                        w.put(random as u32 >> 20 & 63, 6);
                    }
                } else {
                    pos += 1;
                }
            }
            let bytes = w.bytes();
            let what = format!("{cache_bits} bits, {copies} copies, {palette} {rest}");
            let (width, height) = (WIDTH as u32, HEIGHT as u32);
            assert!(check(&bytes, width, height, &what), "{what}");
            for len in [start + 1, (start + bytes.len()) / 2, bytes.len() - 3] {
                let what = format!("{what}, {len} bytes");
                assert!(!check(&bytes[..len], width, height, &what), "{what}");
            }
        }
    }
}

#[test]
fn codes_that_are_not_complete_are_refused() {
    for (lengths, valid) in [
        (&[0, 0][..], false),
        (&[0, 1], true),
        (&[0, 15], true),
        (&[1, 2], false),
        (&[1, 1], true),
        (&[1, 1, 1], false),
        (&[1, 1, 15], false),
        (&[2, 2, 2], false),
        (&[2, 2, 2, 2], true),
        (&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], false),
        (&[15; 40], false),
    ] {
        for at in 0..4 {
            let mut w = BitWriter::header(9, 6);
            w.put(0, 3);
            for i in 0..4 {
                w.put_code(if i == at { lengths } else { &[1, 1] });
            }
            w.put_simple_code(&[0]).put_noise(4 * 15 * 54);
            let what = format!("lengths {lengths:?} for channel {at}");
            assert_eq!(check(&w.bytes(), 9, 6, &what), valid, "{what}");
        }
    }
}

/// Tiles of every size, for transforms and for groups of codes, in images that
/// are smaller and a little larger than one.
#[test]
fn tiles_of_every_size_are_read_like_libwebp() {
    for bits in 0..8 {
        let tile = 4 << bits;
        for (width, height) in [
            (1, 1),
            (tile - 1, 2),
            (tile, 3),
            (tile + 1, 5),
            (3, tile + 1),
        ] {
            for kind in 0..3 {
                let mut w = BitWriter::header(width, height);
                if kind == 2 {
                    // No transform, no colour cache, two groups of codes.
                    w.put(0, 2).put(1, 1).put(bits, 3);
                    w.put(0, 1).put_simple_code(&[0, 1]).put_simple_code(&[0]);
                } else {
                    w.put(1, 1).put(kind, 2).put(bits, 3);
                    w.put(0, 1)
                        .put_simple_code(&[11, 13])
                        .put_simple_code(&[2, 200]);
                }
                w.put_rest();
                let across = width.div_ceil(tile);
                let tiles = across * height.div_ceil(tile);
                let mut groups = 1;
                if kind == 2 {
                    for i in 0..tiles {
                        w.put(i % 2, 1);
                    }
                    groups = tiles.min(2);
                } else {
                    w.put_noise(2 * tiles as usize).put(0, 3);
                }
                for _ in 0..groups {
                    w.put_simple_code(&[7, 90])
                        .put_simple_code(&[1, 130])
                        .put_rest();
                }
                w.put_noise((2 * width * height) as usize + 64);
                let what = format!("kind {kind}, tiles of {tile}, {width}x{height}");
                assert!(check(&w.bytes(), width, height, &what), "{what}");
            }
        }
    }
}

/// An index the palette does not have stands for transparent black.
#[test]
fn an_index_past_the_palette_is_transparent_black() {
    for num_colors in [1, 2, 3, 4, 5, 15, 16, 17, 200, 256] {
        let (width, height) = (13, 6);
        let mut w = BitWriter::header(width, height);
        w.put(1, 1).put(3, 2).put(num_colors - 1, 8);
        // Every colour is a little more than the one before it.
        w.put(0, 1)
            .put_simple_code(&[1])
            .put_simple_code(&[2])
            .put_rest();
        // Any byte can be the index, or the indices packed in it.
        w.put(0, 3)
            .put_code(&[8; 256])
            .put_simple_code(&[1])
            .put_rest()
            .put_noise(8 * 13 * 6 + 64);
        let bytes = w.bytes();
        let what = format!("{num_colors} colours");
        assert!(check(&bytes, width, height, &what), "{what}");
        let mut rgba = vec![0; 4 * 13 * 6];
        LosslessDecoder::new(&bytes, Budget::UNLIMITED)
            .decode_frame(width, height, whole(width, height), &mut rgba)
            .unwrap();
        // The first colour is not black, so black is from past the end.
        let past_the_end = rgba.as_chunks().0.contains(&[0; 4]);
        assert_eq!(
            past_the_end,
            !matches!(num_colors, 2 | 4 | 16 | 256),
            "{what}"
        );
    }
}

/// An alpha plane that ends before the image does.
#[test]
fn a_short_alpha_plane_is_refused() {
    let (width, height) = (17, 9);
    for kind in [0, 2, 5] {
        let payload = vp8l_payload(&encode(kind, width, height, 4, 75.));
        let mut chunk = vec![1];
        chunk.extend(&payload[FRAME_HEADER_SIZE..]);
        let decode = |data: &[u8], height: u32| {
            let mut rgba = vec![0; (4 * width * height) as usize];
            crate::extended::decode_alpha_chunk(
                data,
                width,
                height,
                whole(width, height),
                &mut rgba,
                Budget::UNLIMITED,
            )
        };
        decode(&chunk, height).unwrap();
        // More rows than the data has.
        assert!(decode(&chunk, 4 * height).is_err(), "image {kind}");
        for len in 0..chunk.len() - 4 {
            assert!(
                decode(&chunk[..len], height).is_err(),
                "image {kind}, {len}"
            );
        }
    }
}
