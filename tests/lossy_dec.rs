//! Compares the lossy decoder with libwebp: on the same file, both give the same
//! pixels.

// libwebp, which these compare with, is not built for WebAssembly.
#![cfg(not(target_family = "wasm"))]

use std::io::Cursor;
use std::path::Path;

use libwebp_oracle::lossy_dec::{decode_rgba_point_sampled, use_c_transforms};
use libwebp_oracle::{Rgba, Source};
use webp_turbo::vp8::Vp8Decoder;
use webp_turbo::{DecodingError, UpsamplingMethod, WebPDecoder};

/// Numbers with a fixed seed.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 8) as usize % n
    }
}

/// A picture with smooth, textured and noisy parts and hard edges, as RGBA.
fn picture(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut rng = Rng(0x9e37_79b9 ^ (seed + 1));
    let mut data = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let noise = rng.next();
            let pixel = match (x / 24 + y / 20 + seed) % 5 {
                0 => [x * 3 + y, y * 2, !x, 255],
                1 => [noise, noise >> 8, noise >> 16, 255 - (noise >> 28)],
                2 => [((x / 3 + y / 5) % 2) * 220, 40, 200 + 3 * y, 128],
                3 => [128 + (noise & 7), 90 + x, 60 + (noise >> 5 & 7), x * 8 + y],
                _ => [230, 20 + seed * 9, 10, (x + y) % 2 * 255],
            };
            data.extend(pixel.map(|c| c as u8));
        }
    }
    data
}

fn drop_alpha(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks_exact(4)
        .flat_map(|p| &p[..3])
        .copied()
        .collect()
}

/// This crate's pixels, as RGBA whatever the file holds.
fn decode(file: &[u8], method: UpsamplingMethod) -> Result<Rgba, DecodingError> {
    let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    decoder.set_lossy_upsampling(method);
    let (width, height) = decoder.dimensions();
    let mut data = vec![0; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut data)?;
    if !decoder.has_alpha() {
        data = data
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect();
    }
    Ok(Rgba {
        width,
        height,
        data,
    })
}

#[track_caller]
fn assert_same(ours: &Rgba, theirs: &Rgba, what: &str) {
    let size = (ours.width, ours.height);
    assert_eq!(size, (theirs.width, theirs.height), "{what}");
    let pixels = ours.data.chunks_exact(4).zip(theirs.data.chunks_exact(4));
    for (i, (a, b)) in (0..).zip(pixels) {
        let at = (i % ours.width, i / ours.width);
        assert_eq!(a, b, "{what}: pixel {at:?} of {size:?}");
    }
}

#[track_caller]
fn check_file(file: &[u8], what: &str) {
    let theirs = libwebp_oracle::decode_rgba(file).expect(what);
    let ours = decode(file, UpsamplingMethod::Bilinear).expect(what);
    assert_same(&ours, &theirs, what);
    let theirs = decode_rgba_point_sampled(file).expect(what);
    let ours = decode(file, UpsamplingMethod::Simple).expect(what);
    assert_same(&ours, &theirs, &format!("{what}, point sampled"));
}

/// The chunks in `data`, as (fourcc, payload).
fn chunks(mut data: &[u8]) -> Vec<(&[u8], &[u8])> {
    let mut found = Vec::new();
    while data.len() >= 8 {
        let size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let end = (8 + size).min(data.len());
        found.push((&data[..4], &data[8..end]));
        data = &data[(end + size % 2).min(data.len())..];
    }
    found
}

fn chunk(fourcc: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = [fourcc, &(payload.len() as u32).to_le_bytes(), payload].concat();
    out.resize(out.len().next_multiple_of(2), 0);
    out
}

fn riff(body: &[u8]) -> Vec<u8> {
    chunk(b"RIFF", &[b"WEBP", body].concat())
}

/// The lossy still pictures in a file: itself, or its frames.
fn lossy_stills(file: &[u8]) -> Vec<Vec<u8>> {
    let chunks_of_file = chunks(&file[12..]);
    if chunks_of_file.iter().any(|c| c.0 == b"VP8 ") {
        return vec![file.to_vec()];
    }
    let mut stills = Vec::new();
    for (_, frame) in chunks_of_file.iter().filter(|c| c.0 == b"ANMF") {
        let inner = chunks(&frame[16..]);
        let Some(vp8) = inner.iter().find(|c| c.0 == b"VP8 ") else {
            continue;
        };
        let mut body = Vec::new();
        if let Some(alpha) = inner.iter().find(|c| c.0 == b"ALPH") {
            let vp8x = [&[0x10, 0, 0, 0], &frame[6..12]].concat();
            body.extend(chunk(b"VP8X", &vp8x));
            body.extend(chunk(b"ALPH", alpha.1));
        }
        body.extend(chunk(b"VP8 ", vp8.1));
        stills.push(riff(&body));
    }
    stills
}

fn webp_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            webp_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "webp") {
            out.push(path);
        }
    }
}

#[test]
fn test_images_match_libwebp() {
    let mut files = Vec::new();
    webp_files(Path::new("tests/images"), &mut files);
    files.sort();
    let mut checked = 0;
    for path in files {
        let file = std::fs::read(&path).unwrap();
        for (n, still) in lossy_stills(&file).iter().enumerate() {
            check_file(still, &format!("{} #{n}", path.display()));
            checked += 1;
        }
    }
    assert!(checked >= 15, "only {checked} lossy pictures");
}

const SIZES: [(u32, u32); 9] = [
    (1, 1),
    (2, 3),
    (15, 17),
    (16, 16),
    (17, 32),
    (33, 65),
    (64, 9),
    (131, 47),
    (320, 70),
];

/// A file made by libwebp from a synthetic picture. `n` picks the settings.
fn encoded(n: usize, width: u32, height: u32, alpha: bool) -> (Vec<u8>, String) {
    let mut config = libwebp_oracle::config();
    config.quality = [0.0, 12.0, 35.0, 60.0, 82.0, 95.0, 100.0][n % 7];
    config.method = (n % 5) as i32 + (n % 3) as i32;
    config.filter_type = (n / 2 % 2) as i32;
    config.filter_strength = [0, 20, 60, 100, 45][n % 5];
    config.filter_sharpness = (n % 8) as i32;
    config.segments = (n % 4) as i32 + 1;
    config.partitions = (n / 3 % 4) as i32;
    config.alpha_filtering = (n % 3) as i32;
    config.alpha_compression = (n / 2 % 2) as i32;
    config.alpha_quality = [100, 60][n / 5 % 2];
    assert!(libwebp_oracle::validate(&config), "settings {n}");
    let rgba = picture(width, height, n as u32 % 11);
    let what = format!("{width}x{height}, settings {n}, alpha {alpha}");
    let file = if alpha {
        libwebp_oracle::encode(&config, width, height, Source::Rgba(&rgba))
    } else {
        libwebp_oracle::encode(&config, width, height, Source::Rgb(&drop_alpha(&rgba)))
    };
    (file.expect(&what), what)
}

#[test]
fn encoded_pictures_match_libwebp() {
    for n in 0..168 {
        let (width, height) = SIZES[n % SIZES.len()];
        for alpha in [false, true] {
            let (file, what) = encoded(n, width, height, alpha);
            check_file(&file, &what);
        }
    }
}

#[test]
fn every_filter_setting_matches_libwebp() {
    let rgb = drop_alpha(&picture(50, 37, 3));
    for filter_type in 0..=1 {
        for sharpness in 0..=7 {
            for segments in 1..=4 {
                let mut config = libwebp_oracle::config();
                config.quality = 20.0;
                config.filter_type = filter_type;
                config.filter_strength = 25 * segments;
                config.filter_sharpness = sharpness;
                config.segments = segments;
                config.partitions = sharpness % 4;
                let file = libwebp_oracle::encode(&config, 50, 37, Source::Rgb(&rgb)).unwrap();
                let what =
                    format!("type {filter_type}, sharpness {sharpness}, {segments} segments");
                check_file(&file, &what);
            }
        }
    }
}

fn vp8_payload(file: &[u8]) -> &[u8] {
    let found = chunks(&file[12..]);
    found.iter().find(|c| c.0 == b"VP8 ").unwrap().1
}

#[test]
fn planes_match_libwebp() {
    for (n, (width, height)) in SIZES.into_iter().enumerate() {
        let (file, what) = encoded(3 * n + 1, width, height, false);
        let theirs = libwebp_oracle::decode_yuv(&file).unwrap();
        let ours = Vp8Decoder::decode_frame(vp8_payload(&file)).unwrap();
        let stride = width.next_multiple_of(16) as usize;
        let rows = height.next_multiple_of(16) as usize;
        assert_eq!(ours.ybuf.len(), stride * rows, "{what}");
        assert_eq!(ours.ubuf.len(), stride * rows / 4, "{what}");
        assert_eq!(ours.vbuf.len(), stride * rows / 4, "{what}");
        let crop = |plane: &[u8], stride: usize, width: u32, height: u32| -> Vec<u8> {
            let rows = plane.chunks(stride).take(height as usize);
            rows.flat_map(|row| &row[..width as usize])
                .copied()
                .collect()
        };
        let (uv_width, uv_height) = (width.div_ceil(2), height.div_ceil(2));
        assert!(
            crop(&ours.ybuf, stride, width, height) == theirs.y,
            "{what}"
        );
        let u = crop(&ours.ubuf, stride / 2, uv_width, uv_height);
        assert!(u == theirs.u, "{what}");
        let v = crop(&ours.vbuf, stride / 2, uv_width, uv_height);
        assert!(v == theirs.v, "{what}");
    }
}

#[test]
fn shortened_files_are_refused_or_whole() {
    for (n, alpha) in [(5, false), (10, true), (27, false)] {
        let (file, what) = encoded(n, 40, 50, alpha);
        // libwebp refuses a file that is shorter than its header says. Here one
        // that lacks only bytes nothing depends on is decoded.
        let whole = libwebp_oracle::decode_rgba(&file).unwrap();
        for len in 0..file.len() {
            if let Ok(ours) = decode(&file[..len], UpsamplingMethod::Bilinear) {
                assert!(
                    len + 8 > file.len(),
                    "{what}, {len} of {} bytes",
                    file.len()
                );
                assert_same(&ours, &whole, &what);
            }
        }
        // The same with chunk sizes that are right. libwebp is given the frame
        // without its chunk, because it would read on into the padding.
        let payload = vp8_payload(&file);
        for len in 0..payload.len() {
            let short = riff(&chunk(b"VP8 ", &payload[..len]));
            let ours = decode(&short, UpsamplingMethod::Bilinear);
            match libwebp_oracle::decode_rgba(&payload[..len]) {
                Some(theirs) => assert_same(&ours.expect(&what), &theirs, &what),
                None => assert!(ours.is_err(), "{what}, {len} bytes of VP8"),
            }
        }
    }
}

#[test]
fn damaged_files_give_what_libwebp_gives() {
    // Damage can give coefficients for which libwebp's result depends on the
    // CPU. The reference is its C code.
    use_c_transforms();
    let mut rng = Rng(0x0bad_cafe);
    let mut decoded = 0;
    for n in 0..12 {
        let (file, what) = encoded(n, 45, 39, false);
        let payload = vp8_payload(&file);
        for round in 0..60 {
            let mut data = payload.to_vec();
            for _ in 0..=round % 3 {
                // Half of them in the headers, with the size left alone.
                let at = match round % 2 {
                    0 => 10 + rng.below(40.min(data.len() - 10)),
                    _ => 10 + rng.below(data.len() - 10),
                };
                data[at] ^= 1 << rng.below(8);
            }
            let damaged = riff(&chunk(b"VP8 ", &data));
            let what = format!("{what}, round {round}");
            let ours = decode(&damaged, UpsamplingMethod::Bilinear);
            if let Err(DecodingError::ColorSpaceInvalid(_)) = ours {
                continue; // libwebp ignores this field
            }
            match libwebp_oracle::decode_rgba(&data) {
                Some(theirs) => {
                    assert_same(&ours.expect(&what), &theirs, &what);
                    decoded += 1;
                }
                None => assert!(ours.is_err(), "{what}"),
            }
        }
    }
    assert!(decoded > 100, "only {decoded} damaged files decoded");
}

#[test]
fn damage_anywhere_does_no_harm() {
    let mut rng = Rng(0xfeed_beef);
    for n in 0..8 {
        let (file, _) = encoded(n, 21, 34, true);
        // The size of the canvas is left alone, so that buffers stay small.
        for _ in 0..80 {
            let mut data = file.clone();
            let at = 30 + rng.below(data.len() - 30);
            data[at] ^= 1 << rng.below(8);
            let _ = decode(&data, UpsamplingMethod::Bilinear);
        }
    }
}

#[test]
fn a_size_without_the_data_for_it_is_refused() {
    let (file, _) = encoded(4, 33, 65, false);
    let mut data = vp8_payload(&file).to_vec();
    data[6..10].copy_from_slice(&[0xff, 0x3f, 0xff, 0x3f]);
    assert!(Vp8Decoder::decode_frame(&data[..]).is_err());
    for zero in [6, 8] {
        let mut data = vp8_payload(&file).to_vec();
        data[zero..zero + 2].fill(0);
        assert!(Vp8Decoder::decode_frame(&data[..]).is_err());
    }
}

#[test]
fn a_size_other_than_the_canvas_is_refused() {
    let (file, _) = encoded(13, 20, 20, true);
    let mut wrong = file.clone();
    wrong[24] += 1; // the canvas width in the VP8X chunk
    assert!(matches!(
        decode(&wrong, UpsamplingMethod::Bilinear),
        Err(DecodingError::InconsistentImageSizes)
    ));
}
