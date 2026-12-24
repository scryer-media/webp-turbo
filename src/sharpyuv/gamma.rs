// Ported from libwebp 1.6.0 (4fa2191): sharpyuv/sharpyuv_gamma.c
//
// Copyright 2022 Google Inc. All Rights Reserved.
// SPDX-License-Identifier: BSD-3-Clause
// The licence is in LICENSE-BSD-3-Clause and the patent grant in PATENTS, at
// the root of this crate.
//
// Changes from the original: translated to Rust.

//! Conversion between stored values and linear light.

use std::sync::LazyLock;

const GAMMA_TO_LINEAR_TAB_BITS: i32 = 10;
const GAMMA_TO_LINEAR_TAB_SIZE: usize = 1 << GAMMA_TO_LINEAR_TAB_BITS;
const LINEAR_TO_GAMMA_TAB_BITS: i32 = 9;
const LINEAR_TO_GAMMA_TAB_SIZE: usize = 1 << LINEAR_TO_GAMMA_TAB_BITS;
/// Fixed-point precision of linear values.
const GAMMA_TO_LINEAR_BITS: i32 = 16;

/// How stored values relate to light, numbered as in H.273.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransferFunction {
    Bt709 = 1,
    Bt470M = 4,
    Bt470Bg = 5,
    Bt601 = 6,
    Smpte240 = 7,
    Linear = 8,
    Log100 = 9,
    Log100Sqrt10 = 10,
    Iec61966 = 11,
    Bt1361 = 12,
    Srgb = 13,
    Bt2020TenBit = 14,
    Bt2020TwelveBit = 15,
    /// PQ.
    Smpte2084 = 16,
    Smpte428 = 17,
    Hlg = 18,
}

/// Interpolation tables for sRGB, with one extra entry so that rounding cannot
/// lead past the end.
struct Tables {
    gamma_to_linear: [u32; GAMMA_TO_LINEAR_TAB_SIZE + 2],
    linear_to_gamma: [u32; LINEAR_TO_GAMMA_TAB_SIZE + 2],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    const GAMMA_F: f64 = 1. / 0.45;
    const A: f64 = 0.09929682680944;
    const THRESH: f64 = 0.018053968510807;
    const FINAL_SCALE: f64 = (1 << GAMMA_TO_LINEAR_BITS) as f64;

    let mut tables = Tables {
        gamma_to_linear: [0; GAMMA_TO_LINEAR_TAB_SIZE + 2],
        linear_to_gamma: [0; LINEAR_TO_GAMMA_TAB_SIZE + 2],
    };
    let norm = 1. / GAMMA_TO_LINEAR_TAB_SIZE as f64;
    let a_rec = 1. / (1. + A);
    for v in 0..=GAMMA_TO_LINEAR_TAB_SIZE {
        let g = norm * v as f64;
        let value = if g <= THRESH * 4.5 {
            g / 4.5
        } else {
            (a_rec * (g + A)).powf(GAMMA_F)
        };
        tables.gamma_to_linear[v] = (value * FINAL_SCALE + 0.5) as u32;
    }
    tables.gamma_to_linear[GAMMA_TO_LINEAR_TAB_SIZE + 1] =
        tables.gamma_to_linear[GAMMA_TO_LINEAR_TAB_SIZE];

    let scale = 1. / LINEAR_TO_GAMMA_TAB_SIZE as f64;
    for v in 0..=LINEAR_TO_GAMMA_TAB_SIZE {
        let g = scale * v as f64;
        let value = if g <= THRESH {
            4.5 * g
        } else {
            (1. + A) * g.powf(1. / GAMMA_F) - A
        };
        tables.linear_to_gamma[v] = (FINAL_SCALE * value + 0.5) as u32;
    }
    tables.linear_to_gamma[LINEAR_TO_GAMMA_TAB_SIZE + 1] =
        tables.linear_to_gamma[LINEAR_TO_GAMMA_TAB_SIZE];
    tables
});

/// The bits of a value that [`DirectTables`] are for: 8-bit sources, with the
/// two that the conversion adds.
const DIRECT_BITS: u32 = 10;
/// The bits of a linear value between two in the table.
const STEP_BITS: u32 = (GAMMA_TO_LINEAR_BITS - LINEAR_TO_GAMMA_TAB_BITS) as u32;

/// sRGB for 10-bit values, with one lookup and little arithmetic in each
/// direction. Gives what interpolating in [`Tables`] gives.
pub(super) struct DirectTables {
    to_linear: [u16; 1 << DIRECT_BITS],
    /// The value at the start of each step in the upper bits, scaled by
    /// `1 << STEP_BITS` and with the rounding constant, and in the lower
    /// eight the difference to the next.
    from_linear: [u32; LINEAR_TO_GAMMA_TAB_SIZE],
}

static DIRECT_TABLES: LazyLock<DirectTables> = LazyLock::new(|| {
    let gamma = Gamma::new(TransferFunction::Srgb, DIRECT_BITS);
    let start = |i: usize| {
        let value_shift = GAMMA_TO_LINEAR_BITS as u32 - DIRECT_BITS;
        gamma.tables.linear_to_gamma[i] >> value_shift
    };
    DirectTables {
        to_linear: std::array::from_fn(|v| gamma.to_linear(v as u16) as u16),
        from_linear: std::array::from_fn(|i| {
            let step = start(i + 1) - start(i);
            ((start(i) << STEP_BITS) + (1 << (STEP_BITS - 1))) << 8 | step
        }),
    }
});

impl DirectTables {
    /// `v` has at most 10 bits.
    #[inline]
    pub(super) fn to_linear(&self, v: u16) -> u16 {
        self.to_linear[usize::from(v) % (1 << DIRECT_BITS)]
    }

    #[inline]
    #[allow(
        clippy::wrong_self_convention,
        reason = "the counterpart of `to_linear`: the value is linear, `self` holds the tables"
    )]
    pub(super) fn from_linear(&self, v: u16) -> u16 {
        let entry = self.from_linear[usize::from(v >> STEP_BITS)];
        let x = u32::from(v) % (1 << STEP_BITS);
        (((entry >> 8) + (entry & 0xFF) * x) >> STEP_BITS) as u16
    }
}

#[inline]
fn shift(v: u32, shift: i32) -> u32 {
    if shift >= 0 { v << shift } else { v >> -shift }
}

#[inline]
fn fixed_point_interpolation(
    v: u32,
    tab: &[u32],
    tab_pos_shift_right: i32,
    tab_value_shift: i32,
) -> u32 {
    let tab_pos = shift(v, -tab_pos_shift_right);
    let x = v - (tab_pos << tab_pos_shift_right); // The fractional part.
    let v0 = shift(tab[tab_pos as usize], tab_value_shift);
    let v1 = shift(tab[tab_pos as usize + 1], tab_value_shift);
    let v2 = (v1 - v0) * x; // v1 >= v0
    let half = if tab_pos_shift_right > 0 {
        1 << (tab_pos_shift_right - 1)
    } else {
        0
    };
    v0 + ((v2 + half) >> tab_pos_shift_right)
}

fn roundf(x: f32) -> f32 {
    if x < 0.0 {
        (x - 0.5).ceil()
    } else {
        (x + 0.5).floor()
    }
}

/// `pow`, computed in double precision.
fn powf(base: f32, exp: f32) -> f32 {
    f64::from(base).powf(f64::from(exp)) as f32
}

/// `log10`, computed in double precision.
fn log10f(x: f32) -> f32 {
    f64::from(x).log10() as f32
}

// The constants of BT.709 and its relatives.
#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
const ALPHA_709: f32 = 0.09929682680944;
#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
const BETA_709: f32 = 0.018053968510807;

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_709(gamma: f32) -> f32 {
    if gamma < 0. {
        0.
    } else if gamma < 4.5 * BETA_709 {
        gamma / 4.5
    } else if gamma < 1. {
        powf((gamma + ALPHA_709) / 1.09929682680944, 1. / 0.45)
    } else {
        1.
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_709(linear: f32) -> f32 {
    if linear < 0. {
        0.
    } else if linear < BETA_709 {
        linear * 4.5
    } else if linear < 1. {
        1.09929682680944 * powf(linear, 0.45) - ALPHA_709
    } else {
        1.
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_smpte240(gamma: f32) -> f32 {
    if gamma < 0. {
        0.
    } else if gamma < 4. * 0.022821585529445 {
        gamma / 4.
    } else if gamma < 1. {
        powf((gamma + 0.111572195921731) / 1.111572195921731, 1. / 0.45)
    } else {
        1.
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_smpte240(linear: f32) -> f32 {
    if linear < 0. {
        0.
    } else if linear < 0.022821585529445 {
        linear * 4.
    } else if linear < 1. {
        1.111572195921731 * powf(linear, 0.45) - 0.111572195921731
    } else {
        1.
    }
}

fn to_linear_log100(gamma: f32) -> f32 {
    // The function has no inverse here, so choose the middle of [0, 0.01].
    const MID_INTERVAL: f32 = 0.01 / 2.;
    if gamma <= 0. {
        MID_INTERVAL
    } else {
        powf(10., 2. * (gamma.min(1.) - 1.))
    }
}

fn from_linear_log100(linear: f32) -> f32 {
    if linear < 0.01 {
        0.
    } else {
        1. + log10f(linear.min(1.)) / 2.
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_log100_sqrt10(gamma: f32) -> f32 {
    // As above, with the interval [0, 0.00316227766].
    const MID_INTERVAL: f32 = 0.00316227766 / 2.;
    if gamma <= 0. {
        MID_INTERVAL
    } else {
        powf(10., 2.5 * (gamma.min(1.) - 1.))
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_log100_sqrt10(linear: f32) -> f32 {
    if linear < 0.00316227766 {
        0.
    } else {
        1. + log10f(linear.min(1.)) / 2.5
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_iec61966(gamma: f32) -> f32 {
    if gamma <= -4.5 * BETA_709 {
        powf((-gamma + ALPHA_709) / -1.09929682680944, 1. / 0.45)
    } else if gamma < 4.5 * BETA_709 {
        gamma / 4.5
    } else {
        powf((gamma + ALPHA_709) / 1.09929682680944, 1. / 0.45)
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_iec61966(linear: f32) -> f32 {
    if linear <= -BETA_709 {
        -1.09929682680944 * powf(-linear, 0.45) + ALPHA_709
    } else if linear < BETA_709 {
        linear * 4.5
    } else {
        1.09929682680944 * powf(linear, 0.45) - ALPHA_709
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_bt1361(gamma: f32) -> f32 {
    if gamma < -0.25 {
        -0.25
    } else if gamma < 0. {
        powf((gamma - 0.02482420670236) / -0.27482420670236, 1. / 0.45) / -4.
    } else {
        to_linear_709(gamma)
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_bt1361(linear: f32) -> f32 {
    if linear < -0.25 {
        -0.25
    } else if linear < 0. {
        -0.27482420670236 * powf(-4. * linear, 0.45) + 0.02482420670236
    } else {
        from_linear_709(linear)
    }
}

fn to_linear_pq(gamma: f32) -> f32 {
    if gamma > 0. {
        let pow_gamma = powf(gamma, 32. / 2523.);
        let num = (pow_gamma - 107. / 128.).max(0.);
        let den = (2413. / 128. - 2392. / 128. * pow_gamma).max(f32::MIN_POSITIVE);
        powf(num / den, 4096. / 653.)
    } else {
        0.
    }
}

fn from_linear_pq(linear: f32) -> f32 {
    if linear > 0. {
        let pow_linear = powf(linear, 653. / 4096.);
        let num = 107. / 128. + 2413. / 128. * pow_linear;
        let den = 1. + 2392. / 128. * pow_linear;
        powf(num / den, 2523. / 32.)
    } else {
        0.
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_smpte428(gamma: f32) -> f32 {
    powf(gamma.max(0.), 2.6) / 0.91655527974030934
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_smpte428(linear: f32) -> f32 {
    powf(0.91655527974030934 * linear.max(0.), 1. / 2.6)
}

// The conversion in BT.2100 needs all of R, G and B. This is a plain gamma
// correction instead.
#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn to_linear_hlg(gamma: f32) -> f32 {
    if gamma < 0. {
        0.
    } else if gamma <= 0.5 {
        powf((gamma * gamma) * (1. / 3.), 1.2)
    } else {
        let scene = ((gamma - 0.55991073) / 0.17883277).exp() + 0.28466892;
        powf(scene / 12., 1.2)
    }
}

#[allow(clippy::excessive_precision, reason = "the digits are libwebp's")]
fn from_linear_hlg(linear: f32) -> f32 {
    let linear = powf(linear, 1. / 1.2);
    if linear < 0. {
        0.
    } else if linear <= 1. / 12. {
        (3. * linear).sqrt()
    } else {
        0.17883277 * (12. * linear - 0.28466892).ln() + 0.55991073
    }
}

/// A transfer function for values of one bit depth.
pub(super) struct Gamma {
    transfer: TransferFunction,
    bit_depth: u32,
    tables: &'static Tables,
}

impl Gamma {
    /// `bit_depth` is from 10 to 14.
    pub(super) fn new(transfer: TransferFunction, bit_depth: u32) -> Gamma {
        debug_assert!((10..=14).contains(&bit_depth));
        Gamma {
            transfer,
            bit_depth,
            tables: &TABLES,
        }
    }

    /// Faster tables with the same results, if there are any for this
    /// function and bit depth.
    pub(super) fn direct(&self) -> Option<&'static DirectTables> {
        (self.transfer == TransferFunction::Srgb && self.bit_depth == DIRECT_BITS)
            .then(|| &*DIRECT_TABLES)
    }

    /// The light of a stored value, in 16-bit fixed point.
    #[inline]
    pub(super) fn to_linear(&self, v: u16) -> u32 {
        if self.transfer == TransferFunction::Srgb {
            return fixed_point_interpolation(
                v.into(),
                &self.tables.gamma_to_linear,
                self.bit_depth as i32 - GAMMA_TO_LINEAR_TAB_BITS,
                0,
            );
        }
        self.to_linear_f32(v)
    }

    /// The stored value for some light.
    #[inline]
    #[allow(
        clippy::wrong_self_convention,
        reason = "the counterpart of `to_linear`: the value is linear, `self` holds the tables"
    )]
    pub(super) fn from_linear(&self, v: u32) -> u16 {
        if self.transfer == TransferFunction::Srgb {
            return fixed_point_interpolation(
                v,
                &self.tables.linear_to_gamma,
                GAMMA_TO_LINEAR_BITS - LINEAR_TO_GAMMA_TAB_BITS,
                self.bit_depth as i32 - GAMMA_TO_LINEAR_BITS,
            ) as u16;
        }
        self.from_linear_f32(v)
    }

    fn to_linear_f32(&self, v: u16) -> u32 {
        let gamma = f32::from(v) / ((1 << self.bit_depth) - 1) as f32;
        let linear = match self.transfer {
            TransferFunction::Bt709
            | TransferFunction::Bt601
            | TransferFunction::Bt2020TenBit
            | TransferFunction::Bt2020TwelveBit
            | TransferFunction::Srgb => to_linear_709(gamma),
            TransferFunction::Bt470M => powf(gamma.clamp(0., 1.), 2.2),
            TransferFunction::Bt470Bg => powf(gamma.clamp(0., 1.), 2.8),
            TransferFunction::Smpte240 => to_linear_smpte240(gamma),
            TransferFunction::Linear => return v.into(),
            TransferFunction::Log100 => to_linear_log100(gamma),
            TransferFunction::Log100Sqrt10 => to_linear_log100_sqrt10(gamma),
            TransferFunction::Iec61966 => to_linear_iec61966(gamma),
            TransferFunction::Bt1361 => to_linear_bt1361(gamma),
            TransferFunction::Smpte2084 => to_linear_pq(gamma),
            TransferFunction::Smpte428 => to_linear_smpte428(gamma),
            TransferFunction::Hlg => to_linear_hlg(gamma),
        };
        roundf(linear * 65535.) as u32
    }

    #[allow(
        clippy::wrong_self_convention,
        reason = "the counterpart of `to_linear`: the value is linear, `self` holds the tables"
    )]
    fn from_linear_f32(&self, v: u32) -> u16 {
        let linear = v as f32 / 65535.;
        let gamma = match self.transfer {
            TransferFunction::Bt709
            | TransferFunction::Bt601
            | TransferFunction::Bt2020TenBit
            | TransferFunction::Bt2020TwelveBit
            | TransferFunction::Srgb => from_linear_709(linear),
            TransferFunction::Bt470M => powf(linear.clamp(0., 1.), 1. / 2.2),
            TransferFunction::Bt470Bg => powf(linear.clamp(0., 1.), 1. / 2.8),
            TransferFunction::Smpte240 => from_linear_smpte240(linear),
            TransferFunction::Linear => return v as u16,
            TransferFunction::Log100 => from_linear_log100(linear),
            TransferFunction::Log100Sqrt10 => from_linear_log100_sqrt10(linear),
            TransferFunction::Iec61966 => from_linear_iec61966(linear),
            TransferFunction::Bt1361 => from_linear_bt1361(linear),
            TransferFunction::Smpte2084 => from_linear_pq(linear),
            TransferFunction::Smpte428 => from_linear_smpte428(linear),
            TransferFunction::Hlg => from_linear_hlg(linear),
        };
        roundf(gamma * ((1 << self.bit_depth) - 1) as f32) as u16
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::picture as oracle;

    use super::*;

    #[test]
    fn direct_tables_interpolate_the_same() {
        let gamma = Gamma::new(TransferFunction::Srgb, DIRECT_BITS);
        let direct = gamma.direct().unwrap();
        for v in 0..1 << DIRECT_BITS {
            assert_eq!(u32::from(direct.to_linear(v)), gamma.to_linear(v), "{v}");
        }
        for v in 0..=u16::MAX {
            assert_eq!(direct.from_linear(v), gamma.from_linear(v.into()), "{v}");
        }
        assert!(Gamma::new(TransferFunction::Srgb, 12).direct().is_none());
    }

    #[test]
    fn srgb_and_linear_match_libwebp() {
        for transfer in [TransferFunction::Srgb, TransferFunction::Linear] {
            for bit_depth in [10, 12, 14] {
                let gamma = Gamma::new(transfer, bit_depth);
                for v in 0..1 << bit_depth {
                    let expected = oracle::sharp_yuv_gamma_to_linear(v, bit_depth, transfer as i32);
                    assert_eq!(gamma.to_linear(v), expected, "{transfer:?} {v}");
                }
                for v in (0..=1 << 16).step_by(7).chain([(1 << 16) - 1, 1 << 16]) {
                    let expected = oracle::sharp_yuv_linear_to_gamma(v, bit_depth, transfer as i32);
                    assert_eq!(gamma.from_linear(v), expected, "{transfer:?} {v}");
                }
            }
        }
    }

    /// These are computed in floating point, where a C compiler may fuse a
    /// multiplication and an addition, so the last bit of the result may
    /// differ from one build of libwebp to another. The end of the SMPTE 2084
    /// curve is steep enough to make that a difference of 3.
    #[test]
    fn other_transfer_functions_are_close_to_libwebp() {
        for transfer in [
            TransferFunction::Bt709,
            TransferFunction::Bt470M,
            TransferFunction::Bt470Bg,
            TransferFunction::Bt601,
            TransferFunction::Smpte240,
            TransferFunction::Log100,
            TransferFunction::Log100Sqrt10,
            TransferFunction::Iec61966,
            TransferFunction::Bt1361,
            TransferFunction::Bt2020TenBit,
            TransferFunction::Bt2020TwelveBit,
            TransferFunction::Smpte2084,
            TransferFunction::Smpte428,
            TransferFunction::Hlg,
        ] {
            let gamma = Gamma::new(transfer, 14);
            let tolerance = if transfer == TransferFunction::Smpte2084 {
                3
            } else {
                1
            };
            for v in (0..1 << 14).step_by(5).chain([(1 << 14) - 1]) {
                let expected = oracle::sharp_yuv_gamma_to_linear(v, 14, transfer as i32);
                let actual = gamma.to_linear(v);
                assert!(actual.abs_diff(expected) <= tolerance, "{transfer:?} {v}");
            }
            for v in (0..1 << 16).step_by(17).chain([(1 << 16) - 1]) {
                let expected = oracle::sharp_yuv_linear_to_gamma(v, 14, transfer as i32);
                let actual = gamma.from_linear(v);
                assert!(actual.abs_diff(expected) <= 1, "{transfer:?} {v}");
            }
        }
    }
}
