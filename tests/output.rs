//! Compares the layouts of pixels with libwebp's.

use std::io::Cursor;

use libwebp_oracle::decode::{self as oracle, Image, Mode, Request};
use libwebp_oracle::mux::AnimDecoder;
use stills::FORMATS;
use webp_turbo::{DecodingError, OutputFormat, UpsamplingMethod, WebPDecodeOptions, WebPDecoder};

mod stills;

fn decode(
    file: &[u8],
    format: OutputFormat,
    upsampling: UpsamplingMethod,
) -> Result<Image, DecodingError> {
    let mut decoder = WebPDecoder::new(Cursor::new(file))?;
    decoder.set_lossy_upsampling(upsampling);
    decoder.set_output_format(Some(format))?;
    let (width, height) = decoder.dimensions();
    let mut data = vec![7; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut data)?;
    Ok(Image {
        width,
        height,
        data,
    })
}

#[track_caller]
fn assert_same(actual: &Image, expected: &Image, bytes: usize, what: &str) {
    let size = (actual.width, actual.height);
    assert_eq!(size, (expected.width, expected.height), "{what}");
    let pixels = (actual.data.chunks_exact(bytes)).zip(expected.data.chunks_exact(bytes));
    for (i, (a, b)) in (0..).zip(pixels) {
        let at = (i % actual.width, i / actual.width);
        assert_eq!(a, b, "{what}: pixel {at:?} of {size:?}");
    }
    assert_eq!(actual.data.len(), expected.data.len(), "{what}");
}

#[test]
fn every_layout_matches_libwebp() {
    for (name, file) in stills::files().into_iter().chain(stills::encoded()) {
        for (format, mode) in FORMATS {
            for upsampling in [UpsamplingMethod::Bilinear, UpsamplingMethod::Simple] {
                let mut request = Request::new(mode);
                request.no_fancy_upsampling = matches!(upsampling, UpsamplingMethod::Simple);
                let expected = oracle::decode(&file, &request).unwrap();
                let actual = decode(&file, format, upsampling).unwrap();
                assert_eq!(format.bytes_per_pixel(), mode.bytes());
                assert_same(
                    &actual,
                    &expected,
                    mode.bytes(),
                    &format!("{name}, {format:?}"),
                );
            }
        }
    }
}

const ANIMATIONS: [&str; 4] = [
    "dispose_background",
    "random_lossless",
    "random_lossy",
    "reset_animation",
];

fn animation(name: &str) -> Vec<u8> {
    std::fs::read(format!("tests/images/animated/{name}.webp")).unwrap()
}

#[test]
fn animations_match_libwebp_in_every_layout() {
    for name in ANIMATIONS {
        let file = animation(name);
        for (format, mode) in FORMATS {
            let mut decoder = WebPDecoder::new(Cursor::new(&file)).unwrap();
            let result = decoder.set_output_format(Some(format));
            // Without alpha, the colors are those of the canvas that has it.
            let canvas_mode = match mode {
                Mode::Rgb => Mode::Rgba,
                Mode::Bgr => Mode::Bgra,
                mode => mode,
            };
            let Some(mut expected) = AnimDecoder::with_mode(&file, canvas_mode) else {
                assert!(matches!(result, Err(DecodingError::UnsupportedFeature(_))));
                continue;
            };
            result.unwrap();
            let mut canvas = vec![0; decoder.output_buffer_size().unwrap()];
            let bytes = format.bytes_per_pixel();
            for n in 0..decoder.num_frames() {
                decoder.read_frame(&mut canvas).unwrap();
                let (pixels, _) = expected.next_frame().unwrap();
                assert!(
                    canvas
                        .chunks_exact(bytes)
                        .eq(pixels.chunks_exact(4).map(|pixel| &pixel[..bytes])),
                    "{name}, {format:?}, frame {n}"
                );
            }
        }
    }
}

/// The layout can change between two frames, which are those of an animation
/// that was in that layout from the start.
#[test]
fn the_layout_of_an_animation_can_change() {
    let layouts = [
        None,
        Some(OutputFormat::BgraPremultiplied),
        Some(OutputFormat::Rgb),
        Some(OutputFormat::Bgra),
    ];
    for name in ANIMATIONS {
        let file = animation(name);
        let new = || WebPDecoder::new(Cursor::new(&file)).unwrap();
        let mut decoder = new();
        for background in [[0; 4], [200, 100, 50, 128]] {
            decoder.reset_animation();
            decoder.set_background_color(background).unwrap();
            for n in 0..decoder.num_frames() {
                let format = layouts[n as usize % layouts.len()];
                decoder.set_output_format(format).unwrap();
                let mut canvas = vec![0; decoder.output_buffer_size().unwrap()];
                decoder.read_frame(&mut canvas).unwrap();

                let mut fresh = new();
                fresh.set_background_color(background).unwrap();
                fresh.set_output_format(format).unwrap();
                let mut expected = vec![0; canvas.len()];
                for _ in 0..=n {
                    fresh.read_frame(&mut expected).unwrap();
                }
                assert!(canvas == expected, "{name}, frame {n}, {format:?}");
                // An image between two frames changes nothing.
                decoder.read_image(&mut canvas).unwrap();
            }
        }
    }
}

#[test]
fn the_options_of_an_animation_are_checked() {
    let file = animation("random_lossy");
    let mut options = WebPDecodeOptions::default();
    options.output_format = Some(OutputFormat::Argb);
    assert!(WebPDecoder::new_with_options(Cursor::new(&file), options).is_err());
}
