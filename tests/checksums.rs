//! Files written and pixels read, by their checksums.
//!
//! This is how a target that libwebp is not built for, such as WebAssembly, is
//! held to libwebp's output: where libwebp is there, the test also asks it for
//! each file, and everywhere the files and their pixels have to give the
//! checksums below. The kernels that run are those of the target and of
//! `WEBP_TURBO_CPU`.
//!
//! When a change is meant to alter a file, the failure prints the new table.

use std::io::Cursor;

use webp_turbo::{ColorType, EncoderConfig, UpsamplingMethod, WebPDecoder, WebPEncoder};

const WIDTH: u32 = 131;
const HEIGHT: u32 = 101;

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
}

/// The picture as RGBA. Whole numbers only, so that it is the same everywhere.
fn picture(look: Look) -> Vec<u8> {
    let mut noise = 0x2545_f491_u32;
    let pixels = (0..HEIGHT).flat_map(|y| (0..WIDTH).map(move |x| (x, y)));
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
                (Look::Photo, _) | (_, 0) => 255,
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

struct Case {
    name: &'static str,
    look: Look,
    settings: fn(&mut EncoderConfig),
    /// The checksums of the file, and of its pixels with smooth and with plain
    /// upsampling.
    expected: [u64; 3],
}

const fn case(
    name: &'static str,
    look: Look,
    settings: fn(&mut EncoderConfig),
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
        |c| (c.filter_type, c.quality) = (webp_turbo::FilterType::Simple, 40.0),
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
        |c| (c.alpha_filtering, c.alpha_quality) = (webp_turbo::AlphaFiltering::Best, 40),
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
        "lossless, most effort",
        Look::Photo,
        |c| (c.lossless, c.method, c.quality) = (true, 6, 100.0),
        [
            0x0d9c_72fd_0fd6_530e,
            0x3fdf_e121_7d8f_cb24,
            0x3fdf_e121_7d8f_cb24,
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
        "lossless drawing, most effort",
        Look::Drawing,
        |c| (c.lossless, c.method, c.quality) = (true, 6, 100.0),
        [
            0x3021_8f0c_43d3_2cf7,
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

fn encode(config: &EncoderConfig, look: Look, rgba: &[u8]) -> Vec<u8> {
    let mut file = Vec::new();
    let mut encoder = WebPEncoder::new(&mut file);
    encoder.set_config(config.clone());
    if look == Look::Transparent {
        encoder
            .encode(rgba, WIDTH, HEIGHT, ColorType::Rgba8)
            .unwrap();
    } else {
        encoder
            .encode(&opaque(rgba), WIDTH, HEIGHT, ColorType::Rgb8)
            .unwrap();
    }
    file
}

fn opaque(rgba: &[u8]) -> Vec<u8> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect()
}

fn decode(file: &[u8], upsampling: UpsamplingMethod) -> Vec<u8> {
    let mut decoder = WebPDecoder::new(Cursor::new(file)).unwrap();
    decoder.set_lossy_upsampling(upsampling);
    let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut pixels).unwrap();
    pixels
}

/// The file libwebp writes with the same settings, and the pixels it reads.
#[cfg(not(target_family = "wasm"))]
fn check_with_libwebp(
    case: &Case,
    config: &EncoderConfig,
    rgba: &[u8],
    file: &[u8],
    pixels: &[u8],
) {
    use libwebp_oracle::Source;

    let mut c = libwebp_oracle::config();
    c.lossless = config.lossless.into();
    c.quality = config.quality;
    c.method = config.method.into();
    c.filter_type = i32::from(config.filter_type == webp_turbo::FilterType::Strong);
    c.pass = config.pass.into();
    c.target_size = config.target_size as i32;
    c.use_sharp_yuv = config.use_sharp_yuv.into();
    c.alpha_filtering = if config.alpha_filtering == webp_turbo::AlphaFiltering::Best {
        2
    } else {
        1
    };
    c.alpha_quality = config.alpha_quality.into();
    c.near_lossless = config.near_lossless.into();
    let rgb = opaque(rgba);
    let source = if case.look == Look::Transparent {
        Source::Rgba(rgba)
    } else {
        Source::Rgb(&rgb)
    };
    // Only a picture that starts as ARGB is converted as the settings say.
    let theirs = if config.use_sharp_yuv {
        let argb = |&[r, g, b, a]: &[u8; 4]| u32::from_be_bytes([a, r, g, b]);
        let argb: Vec<u32> = rgba.as_chunks().0.iter().map(argb).collect();
        libwebp_oracle::mux::encode_argb(&c, WIDTH, HEIGHT, &argb).unwrap()
    } else {
        libwebp_oracle::encode(&c, WIDTH, HEIGHT, source).unwrap()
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
        let mut config = EncoderConfig::default();
        (case.settings)(&mut config);
        let file = encode(&config, case.look, &rgba);
        let smooth = decode(&file, UpsamplingMethod::Bilinear);
        let plain = decode(&file, UpsamplingMethod::Simple);
        #[cfg(not(target_family = "wasm"))]
        check_with_libwebp(case, &config, &rgba, &file, &smooth);
        let actual = [&file, &smooth, &plain].map(|bytes| checksum(bytes));
        if actual != case.expected {
            wrong.push(format!("{}: {actual:#018x?}", case.name));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
