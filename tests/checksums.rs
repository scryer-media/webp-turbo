//! Files written and pixels read, by their checksums.
//!
//! This is how a target that libwebp is not built for, such as WebAssembly, is
//! held to libwebp's output: where libwebp is there, the test also asks it for
//! each file, and everywhere the files and their pixels have to give the
//! checksums below. The kernels that run are those of the target and of
//! `WEBP_TURBO_CPU`.
//!
//! When a change is meant to alter a file, the failure prints the new table.

use std::num::NonZeroU32;

use webp_turbo::{
    AlphaFilter, AlphaOutput, Coding, Crop, DecodeLimits, DecodeOptions, EncodeOptions,
    IncrementalDecoder, LoopFilter, Lossless, Lossy, PixelFormat, Pixels, Target, Upsampling, read,
};

/// FNV-1a, 64 bits.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// What a test picture looks like.
#[derive(Clone, Copy, PartialEq)]
enum Look {
    /// Smooth areas, texture, noise and hard edges in all colours.
    Photo,
    /// The same with every kind of alpha.
    Transparent,
    /// Bars and steps in eleven colours.
    Drawing,
    /// A corner of the first.
    Corner,
}

impl Look {
    /// The width and height.
    fn size(self) -> (u32, u32) {
        if self == Look::Corner {
            (31, 23)
        } else {
            (131, 101)
        }
    }
}

/// The picture as RGBA. Whole numbers only, so that it is the same everywhere.
fn picture(look: Look) -> Vec<u8> {
    let mut noise = 0x2545_f491_u32;
    let (width, height) = look.size();
    let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    pixels
        .flat_map(|(x, y)| {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            if look == Look::Drawing {
                let step = (x / 9 + (y / 7) * 3 + u32::from((x + y) % 23 == 0)) % 11;
                return [step * 23, 250 - step * 19, (step * step) % 251, 255].map(|v| v as u8);
            }
            let grain = noise % if x > 80 { 60 } else { 6 };
            let ripple = (x * x + y * y * 2) / 37 % 64;
            let edge = if (x + 2 * y) % 61 < 9 { 90 } else { 0 };
            let colour = [
                x + ripple + grain,
                y * 2 + ripple / 2 + edge,
                255 - x + grain / 2 + edge / 2,
            ];
            let alpha = match (look, x / 26) {
                (Look::Photo | Look::Corner, _) | (_, 0) => 255,
                (_, 1) => 0,
                (_, 2) => 2 * y,
                (_, 3) => noise >> 24,
                _ => 128 + 16 * (y / 13),
            };
            let [r, g, b] = colour.map(|v| v.min(255) as u8);
            [r, g, b, alpha.min(255) as u8]
        })
        .collect()
}

/// Settings by their names in libwebp.
struct Settings {
    lossless: bool,
    quality: f32,
    method: u8,
    simple_filter: bool,
    pass: u8,
    target_size: u32,
    use_sharp_yuv: bool,
    alpha_filtering: AlphaFilter,
    alpha_quality: u8,
    near_lossless: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            lossless: false,
            quality: 75.0,
            method: 4,
            simple_filter: false,
            pass: 1,
            target_size: 0,
            use_sharp_yuv: false,
            alpha_filtering: AlphaFilter::Fast,
            alpha_quality: 100,
            near_lossless: 100,
        }
    }
}

impl Settings {
    fn coding(&self) -> Coding {
        if self.lossless {
            let lossless = Lossless::new()
                .with_method(self.method)
                .with_effort(self.quality)
                .with_near_lossless(self.near_lossless);
            return lossless.into();
        }
        let filter = LoopFilter::default().with_luma_only(self.simple_filter);
        let mut lossy = Lossy::new(self.quality)
            .with_method(self.method)
            .with_loop_filter(filter)
            .with_passes(self.pass)
            .with_sharp_yuv(self.use_sharp_yuv)
            .with_alpha_filter(self.alpha_filtering)
            .with_alpha_quality(self.alpha_quality);
        if let Some(size) = NonZeroU32::new(self.target_size) {
            lossy = lossy.with_target(Target::Size(size));
        }
        lossy.into()
    }
}

struct Case {
    name: &'static str,
    look: Look,
    settings: fn(&mut Settings),
    /// The checksums of the file, and of its pixels with smooth and with plain
    /// upsampling.
    expected: [u64; 3],
}

const fn case(
    name: &'static str,
    look: Look,
    settings: fn(&mut Settings),
    expected: [u64; 3],
) -> Case {
    Case {
        name,
        look,
        settings,
        expected,
    }
}

const CASES: &[Case] = &[
    case(
        "method 0",
        Look::Photo,
        |c| c.method = 0,
        [
            0x2775_076e_4066_d747,
            0x4f14_be1b_b146_9428,
            0x51fb_26da_f6c7_9029,
        ],
    ),
    case(
        "method 2",
        Look::Photo,
        |c| c.method = 2,
        [
            0xfe4f_1763_35bc_3ab3,
            0x7434_dcbf_742d_3d48,
            0x216e_5a1a_c489_acbd,
        ],
    ),
    case(
        "method 4",
        Look::Photo,
        |_| (),
        [
            0x3437_b975_685f_0648,
            0xb98b_5d3c_f14e_be9f,
            0x53a0_fdbf_ed87_f788,
        ],
    ),
    case(
        "method 5, quality 30",
        Look::Photo,
        |c| (c.method, c.quality) = (5, 30.0),
        [
            0x186f_d493_10b3_6987,
            0x74f1_6adc_66a6_ffa9,
            0x6881_3354_793c_f731,
        ],
    ),
    case(
        "method 6, quality 95",
        Look::Photo,
        |c| (c.method, c.quality) = (6, 95.0),
        [
            0x2670_3ae7_adf9_1a57,
            0x26df_efd0_ed32_7ada,
            0x3064_38c3_7e1a_dc15,
        ],
    ),
    case(
        "simple filter",
        Look::Photo,
        |c| (c.simple_filter, c.quality) = (true, 40.0),
        [
            0x3de8_5a51_f86c_9b35,
            0x88be_a598_2898_f27f,
            0x2624_a252_f1e6_280c,
        ],
    ),
    case(
        "three passes",
        Look::Photo,
        |c| (c.pass, c.target_size) = (3, 4000),
        [
            0x8726_de9f_28a3_8790,
            0xcdfa_7af2_4141_40b5,
            0x5da9_c4ab_e65e_ad0d,
        ],
    ),
    case(
        "sharp YUV",
        Look::Photo,
        |c| c.use_sharp_yuv = true,
        [
            0x496b_eacb_4344_eeed,
            0x60bc_6299_0f82_b910,
            0xb1a6_cc30_ddb5_9bf1,
        ],
    ),
    case(
        "a drawing",
        Look::Drawing,
        |c| c.quality = 90.0,
        [
            0x12b2_d5b5_ef24_4a67,
            0x19ae_d1af_6ae7_cec9,
            0xc2e6_08c2_f963_6489,
        ],
    ),
    case(
        "alpha",
        Look::Transparent,
        |_| (),
        [
            0x65dc_9215_8ec7_73ed,
            0x0000_3b01_a032_5877,
            0x5a1d_35d0_9f07_2a93,
        ],
    ),
    case(
        "alpha, best filter, quality 40",
        Look::Transparent,
        |c| (c.alpha_filtering, c.alpha_quality) = (AlphaFilter::Best, 40),
        [
            0x8a01_a904_f335_7bbe,
            0x3c2f_3339_9d08_8dc4,
            0x3562_1be6_2823_ff5c,
        ],
    ),
    case(
        "lossless, method 0",
        Look::Photo,
        |c| (c.lossless, c.method) = (true, 0),
        [
            0x5c0e_4a57_7484_db91,
            0x3fdf_e121_7d8f_cb24,
            0x3fdf_e121_7d8f_cb24,
        ],
    ),
    case(
        "lossless",
        Look::Photo,
        |c| c.lossless = true,
        [
            0x27f4_072b_25d5_4443,
            0x3fdf_e121_7d8f_cb24,
            0x3fdf_e121_7d8f_cb24,
        ],
    ),
    case(
        "lossless, method 6",
        Look::Photo,
        |c| (c.lossless, c.method) = (true, 6),
        [
            0xbb27_ed15_0ffa_1061,
            0x3fdf_e121_7d8f_cb24,
            0x3fdf_e121_7d8f_cb24,
        ],
    ),
    case(
        "lossless, most effort",
        Look::Corner,
        |c| (c.lossless, c.method, c.quality) = (true, 6, 100.0),
        [
            0xc567_3907_70d0_cf5c,
            0x1440_231d_19fa_0e9b,
            0x1440_231d_19fa_0e9b,
        ],
    ),
    case(
        "lossless drawing",
        Look::Drawing,
        |c| c.lossless = true,
        [
            0x256d_74d0_52a3_50a6,
            0x4d87_2a9b_2a68_04c7,
            0x4d87_2a9b_2a68_04c7,
        ],
    ),
    case(
        "lossless drawing, method 6",
        Look::Drawing,
        |c| (c.lossless, c.method) = (true, 6),
        [
            0x256d_74d0_52a3_50a6,
            0x4d87_2a9b_2a68_04c7,
            0x4d87_2a9b_2a68_04c7,
        ],
    ),
    case(
        "lossless alpha",
        Look::Transparent,
        |c| c.lossless = true,
        [
            0x1480_6210_58a0_aba4,
            0x81e8_afe5_4a64_243a,
            0x81e8_afe5_4a64_243a,
        ],
    ),
    case(
        "near lossless",
        Look::Photo,
        |c| (c.lossless, c.near_lossless) = (true, 40),
        [
            0xe244_881e_b9d1_6330,
            0x3c98_dfed_a5fb_4850,
            0x3c98_dfed_a5fb_4850,
        ],
    ),
];

fn encode(settings: &Settings, look: Look, rgba: &[u8]) -> Vec<u8> {
    let (width, height) = look.size();
    let pixels = if look == Look::Transparent {
        Pixels::new(rgba, width, height, PixelFormat::Rgba8)
    } else {
        Pixels::new(opaque(rgba), width, height, PixelFormat::Rgb8)
    };
    webp_turbo::encode(pixels, &EncodeOptions::new(settings.coding())).unwrap()
}

fn opaque(rgba: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect()
}

fn decode(file: &[u8], upsampling: Upsampling) -> Vec<u8> {
    let image = read(file, DecodeLimits::default()).unwrap();
    let options = DecodeOptions::new(image.native_format()).with_upsampling(upsampling);
    image.to_pixels(&options).unwrap()
}

/// The file libwebp writes with the same settings, and the pixels it reads.
#[cfg(not(target_family = "wasm"))]
fn check_with_libwebp(case: &Case, settings: &Settings, rgba: &[u8], file: &[u8], pixels: &[u8]) {
    use libwebp_oracle::Source;

    let mut c = libwebp_oracle::config();
    c.lossless = settings.lossless.into();
    c.quality = settings.quality;
    c.method = settings.method.into();
    c.filter_type = i32::from(!settings.simple_filter);
    c.pass = settings.pass.into();
    c.target_size = settings.target_size as i32;
    c.use_sharp_yuv = settings.use_sharp_yuv.into();
    c.alpha_filtering = if settings.alpha_filtering == AlphaFilter::Best {
        2
    } else {
        1
    };
    c.alpha_quality = settings.alpha_quality.into();
    c.near_lossless = settings.near_lossless.into();
    let rgb = opaque(rgba);
    let (width, height) = case.look.size();
    let source = if case.look == Look::Transparent {
        Source::Rgba(rgba)
    } else {
        Source::Rgb(&rgb)
    };
    // Only a picture that starts as ARGB is converted as the settings say.
    let theirs = if settings.use_sharp_yuv {
        let argb = |&[r, g, b, a]: &[u8; 4]| u32::from_be_bytes([a, r, g, b]);
        let argb: Vec<u32> = rgba.as_chunks().0.iter().map(argb).collect();
        libwebp_oracle::mux::encode_argb(&c, width, height, &argb).unwrap()
    } else {
        libwebp_oracle::encode(&c, width, height, source).unwrap()
    };
    assert!(file == theirs, "{}: not libwebp's file", case.name);
    let theirs = libwebp_oracle::decode_rgba(file).unwrap().data;
    let theirs = if case.look == Look::Transparent {
        theirs
    } else {
        opaque(&theirs)
    };
    assert!(pixels == theirs, "{}: not libwebp's pixels", case.name);
}

#[test]
fn files_and_pixels_have_known_checksums() {
    let mut wrong = Vec::new();
    for case in CASES {
        let rgba = picture(case.look);
        let mut settings = Settings::default();
        (case.settings)(&mut settings);
        let file = encode(&settings, case.look, &rgba);
        let smooth = decode(&file, Upsampling::Fancy);
        let plain = decode(&file, Upsampling::Nearest);
        #[cfg(not(target_family = "wasm"))]
        check_with_libwebp(case, &settings, &rgba, &file, &smooth);
        let actual = [&file, &smooth, &plain].map(|bytes| checksum(bytes));
        if actual != case.expected {
            wrong.push(format!("{}: {actual:#018x?}", case.name));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

type Layout = (PixelFormat, AlphaOutput);

const fn straight(format: PixelFormat) -> Layout {
    (format, AlphaOutput::Straight)
}

const fn premultiplied(format: PixelFormat) -> Layout {
    (format, AlphaOutput::Premultiplied)
}

/// Decoding a picture into another layout, or a part of it.
struct View {
    look: Look,
    lossless: bool,
    layout: Layout,
    /// Left, top, width and height.
    crop: Option<(u32, u32, u32, u32)>,
    upsampling: Upsampling,
    /// The checksum of the pixels.
    expected: u64,
}

const fn view(
    look: Look,
    lossless: bool,
    layout: Layout,
    crop: Option<(u32, u32, u32, u32)>,
    expected: u64,
) -> View {
    View {
        look,
        lossless,
        layout,
        crop,
        upsampling: Upsampling::Fancy,
        expected,
    }
}

const PART: Option<(u32, u32, u32, u32)> = Some((13, 18, 97, 71));

const VIEWS: &[View] = &[
    view(
        Look::Photo,
        false,
        straight(PixelFormat::Bgr8),
        None,
        0xd3bf_3fd7_2978_7188,
    ),
    view(
        Look::Photo,
        false,
        straight(PixelFormat::Rgb8),
        PART,
        0x8447_d96c_9117_6b6a,
    ),
    View {
        upsampling: Upsampling::Nearest,
        ..view(
            Look::Photo,
            false,
            straight(PixelFormat::Argb8),
            PART,
            0xa5a3_8f61_af13_68d0,
        )
    },
    view(
        Look::Transparent,
        false,
        straight(PixelFormat::Bgra8),
        None,
        0x46f0_bbb3_50a6_7580,
    ),
    view(
        Look::Transparent,
        false,
        premultiplied(PixelFormat::Bgra8),
        PART,
        0x5a97_2d03_33b5_2899,
    ),
    view(
        Look::Transparent,
        false,
        premultiplied(PixelFormat::Argb8),
        None,
        0xc6e2_ee39_1d67_53d7,
    ),
    view(
        Look::Transparent,
        true,
        straight(PixelFormat::Bgr8),
        None,
        0xf959_8f79_023c_55ee,
    ),
    view(
        Look::Transparent,
        true,
        straight(PixelFormat::Argb8),
        PART,
        0x932f_841a_ec0e_fe82,
    ),
    view(
        Look::Transparent,
        true,
        premultiplied(PixelFormat::Rgba8),
        None,
        0x1471_8a0d_977d_cb2b,
    ),
    view(
        Look::Drawing,
        true,
        straight(PixelFormat::Bgra8),
        None,
        0x293c_1639_6254_b6d6,
    ),
    view(
        Look::Drawing,
        true,
        straight(PixelFormat::Bgr8),
        PART,
        0x51e5_baf5_c375_1644,
    ),
];

/// The pixels libwebp reads.
#[cfg(not(target_family = "wasm"))]
fn viewed_by_libwebp(view: &View, file: &[u8]) -> Vec<u8> {
    use libwebp_oracle::decode::{Mode, Request, decode};

    let mode = match view.layout {
        (PixelFormat::Rgb8, _) => Mode::Rgb,
        (PixelFormat::Bgr8, _) => Mode::Bgr,
        (PixelFormat::Bgra8, AlphaOutput::Straight) => Mode::Bgra,
        (PixelFormat::Argb8, AlphaOutput::Straight) => Mode::Argb,
        (PixelFormat::Rgba8, AlphaOutput::Premultiplied) => Mode::RgbaPremultiplied,
        (PixelFormat::Bgra8, AlphaOutput::Premultiplied) => Mode::BgraPremultiplied,
        (PixelFormat::Argb8, AlphaOutput::Premultiplied) => Mode::ArgbPremultiplied,
        _ => unreachable!("no view has it"),
    };
    let mut request = Request::new(mode);
    request.crop = view.crop;
    request.no_fancy_upsampling = matches!(view.upsampling, Upsampling::Nearest);
    decode(file, &request).unwrap().data
}

/// At once, and in pieces of 100 bytes as if the file were still arriving.
#[test]
fn layouts_parts_and_pieces_have_known_checksums() {
    let mut wrong = Vec::new();
    for (i, view) in VIEWS.iter().enumerate() {
        let settings = Settings {
            lossless: view.lossless,
            method: 2,
            ..Settings::default()
        };
        let file = encode(&settings, view.look, &picture(view.look));
        let (format, alpha) = view.layout;
        let mut options = DecodeOptions::new(format)
            .with_alpha(alpha)
            .with_upsampling(view.upsampling);
        if let Some((x, y, width, height)) = view.crop {
            options = options.with_crop(Crop::new(x, y, width, height));
        }
        let image = read(&file, DecodeLimits::default()).unwrap();
        let pixels = image.to_pixels(&options).unwrap();
        #[cfg(not(target_family = "wasm"))]
        assert!(
            pixels == viewed_by_libwebp(view, &file),
            "{i}: not libwebp's pixels"
        );

        let mut decoder = IncrementalDecoder::new(DecodeLimits::default(), &options);
        for piece in file.chunks(100) {
            decoder.push(piece).unwrap();
        }
        decoder.finish().unwrap();
        assert!(
            decoder.into_pixels() == pixels,
            "{i}: other pixels in pieces"
        );

        let actual = checksum(&pixels);
        if actual != view.expected {
            wrong.push(format!("{i}: {actual:#018x}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
