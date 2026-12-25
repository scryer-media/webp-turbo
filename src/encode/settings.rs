//! How a picture is compressed.

use std::num::NonZeroU32;

use super::error::{EncodeError, Setting};
use crate::enc::{AlphaFilter, Config, ConfigField, FilterType, Preset};

/// How to compress a picture: lossy or lossless, with the settings of either.
///
/// ```
/// use webp_turbo::{Coding, Lossless, Lossy};
///
/// let coding = Coding::from(Lossy::new(80.0));
/// assert_eq!(coding, Coding::Lossy(Lossy::new(80.0)));
/// let coding = Coding::from(Lossless::new());
/// ```
///
/// No other will be added: these are the codings of the format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coding {
    /// Smaller files, and a picture that looks about the same.
    Lossy(Lossy),
    /// Every visible pixel as it is.
    Lossless(Lossless),
}

impl From<Lossy> for Coding {
    fn from(lossy: Lossy) -> Self {
        Self::Lossy(lossy)
    }
}

impl From<Lossless> for Coding {
    fn from(lossless: Lossless) -> Self {
        Self::Lossless(lossless)
    }
}

impl Coding {
    /// The settings under libwebp's names, checked.
    pub(super) fn config(&self, threads: u16) -> Result<Config, EncodeError> {
        let mut config = match self {
            Self::Lossy(lossy) => lossy.config()?,
            Self::Lossless(lossless) => lossless.config()?,
        };
        config.thread_level = threads > 1;
        config.validate().map_err(|error| {
            EncodeError::Setting(match error.field() {
                ConfigField::Quality if config.lossless => Setting::Effort,
                ConfigField::Quality => Setting::Quality,
                ConfigField::TargetPsnr => Setting::TargetPsnr,
                ConfigField::Method => Setting::Method,
                ConfigField::Segments => Setting::Segments,
                ConfigField::SnsStrength => Setting::NoiseShaping,
                ConfigField::FilterStrength => Setting::FilterStrength,
                ConfigField::FilterSharpness => Setting::FilterSharpness,
                ConfigField::Pass => Setting::Passes,
                ConfigField::QualityRange => Setting::QualityRange,
                ConfigField::Partitions => Setting::Partitions,
                ConfigField::PartitionLimit => Setting::PartitionLimit,
                ConfigField::AlphaQuality => Setting::AlphaQuality,
                ConfigField::NearLossless => Setting::NearLossless,
                // The flags it is made of are all in range.
                ConfigField::Preprocessing => return EncodeError::Internal,
            })
        })?;
        Ok(config)
    }
}

/// What a lossy encode aims for in place of a quality.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Target {
    /// A file of about this many bytes, without the metadata.
    Size(NonZeroU32),
    /// A peak signal-to-noise ratio of about this many decibels. Common values are
    /// 30 to 45, and higher is closer to the original.
    Psnr(f32),
}

/// How a decoder smooths the edges of the blocks a lossy picture is coded in.
///
/// The file only says how. The work is done by every decoder of it, for every
/// strength but 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[must_use]
pub struct LoopFilter {
    strength: u8,
    sharpness: u8,
    luma_only: bool,
    search: bool,
}

impl LoopFilter {
    /// No smoothing, which is the fastest to decode.
    pub const OFF: Self = Self::new(0);

    /// Smooths by `strength`, from 0, which is off, to 100.
    pub const fn new(strength: u8) -> Self {
        Self {
            strength,
            sharpness: 0,
            luma_only: false,
            search: false,
        }
    }

    /// How much detail is spared, from 0, the default, to 7, which spares the
    /// most.
    pub const fn with_sharpness(mut self, sharpness: u8) -> Self {
        self.sharpness = sharpness;
        self
    }

    /// Uses the simple filter of the format, which leaves the colours alone and
    /// decodes faster.
    pub const fn with_luma_only(mut self, luma_only: bool) -> Self {
        self.luma_only = luma_only;
        self
    }

    /// Looks for the strength that brings the picture closest to the original,
    /// around the one that is given, also if that is 0. Encoding takes longer.
    pub const fn with_search(mut self, search: bool) -> Self {
        self.search = search;
        self
    }
}

impl Default for LoopFilter {
    /// A strength of 60, which is what [`Lossy::new`] has.
    fn default() -> Self {
        Self::new(60)
    }
}

/// Lossy compression, and its settings.
///
/// The settings are libwebp's, with its defaults, and the file is the one it
/// writes with the same settings. The ranges are checked when a picture is encoded,
/// and a value outside of one is
/// [`EncodeError::Setting`](crate::EncodeError::Setting).
///
/// [`with_method`](Self::with_method) trades time for size. The others are for
/// special cases:
///
/// ```
/// use webp_turbo::{LoopFilter, Lossy, Preset};
///
/// let thumbnail = Lossy::new(70.0).with_method(6);
/// let scan = Lossy::with_preset(80.0, Preset::Text)
///     .with_loop_filter(LoopFilter::new(20).with_sharpness(3));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Lossy {
    quality: f32,
    method: u8,
    target: Option<Target>,
    passes: u8,
    quality_range: (u8, u8),
    segments: u8,
    noise_shaping: u8,
    loop_filter: LoopFilter,
    alpha_quality: u8,
    alpha_filter: AlphaFilter,
    raw_alpha: bool,
    smooth_segments: bool,
    dithering: bool,
    sharp_yuv: bool,
    partitions: u8,
    partition_limit: u8,
    jpeg_like_size: bool,
    low_memory: bool,
    exact: bool,
}

impl Lossy {
    /// `quality` goes from 0, the smallest file, to 100, the best picture. 75 is
    /// what libwebp has by default.
    pub const fn new(quality: f32) -> Self {
        Self {
            quality,
            method: 4,
            target: None,
            passes: 1,
            quality_range: (0, 100),
            segments: 4,
            noise_shaping: 50,
            loop_filter: LoopFilter::new(60),
            alpha_quality: 100,
            alpha_filter: AlphaFilter::Fast,
            raw_alpha: false,
            smooth_segments: false,
            dithering: false,
            sharp_yuv: false,
            partitions: 1,
            partition_limit: 0,
            jpeg_like_size: false,
            low_memory: false,
            exact: false,
        }
    }

    /// The settings of [`new`](Self::new), changed to what libwebp recommends for a kind
    /// of picture.
    ///
    /// That is another noise shaping and loop filter, and for some kinds dithering
    /// or fewer segments. Each can be set again afterwards.
    pub fn with_preset(quality: f32, preset: Preset) -> Self {
        let config = Config::preset(preset, quality);
        Self {
            segments: config.segments,
            noise_shaping: config.sns_strength,
            loop_filter: LoopFilter::new(config.filter_strength)
                .with_sharpness(config.filter_sharpness),
            dithering: config.preprocessing & 2 != 0,
            ..Self::new(quality)
        }
    }

    /// How hard to work, from 0, the fastest, to 6, which is the slowest and gives
    /// the smallest file for the quality. 4 by default.
    pub const fn with_method(mut self, method: u8) -> Self {
        self.method = method;
        self
    }

    /// Aims for a size or a distortion, starting from the quality.
    ///
    /// It takes effect with more than one [pass](Self::with_passes), each of which
    /// comes closer. The result can be off by some percent.
    pub const fn with_target(mut self, target: Target) -> Self {
        self.target = Some(target);
        self
    }

    /// How many times to go over the picture, from 1, the default, to 10. More of
    /// them refine the statistics it is coded with, or come closer to a
    /// [target](Self::with_target).
    pub const fn with_passes(mut self, passes: u8) -> Self {
        self.passes = passes;
        self
    }

    /// The lowest and the highest quality that may be used to get to a
    /// [target](Self::with_target), from 0 to 100, which both are by default.
    pub const fn with_quality_range(mut self, lowest: u8, highest: u8) -> Self {
        self.quality_range = (lowest, highest);
        self
    }

    /// How many groups the blocks of the picture may be divided into, each with a
    /// quality of its own: 1 to 4, the default.
    pub const fn with_segments(mut self, segments: u8) -> Self {
        self.segments = segments;
        self
    }

    /// How much of the file goes from busy areas, where losses show less, to
    /// smooth ones, from 0, which is off, to 100. 50 by default.
    pub const fn with_noise_shaping(mut self, strength: u8) -> Self {
        self.noise_shaping = strength;
        self
    }

    /// How decoders smooth the edges of blocks.
    pub const fn with_loop_filter(mut self, filter: LoopFilter) -> Self {
        self.loop_filter = filter;
        self
    }

    /// How closely alpha is kept, from 0 to 100. 100, the default, keeps it as it
    /// is, and lower values keep fewer levels of it.
    pub const fn with_alpha_quality(mut self, quality: u8) -> Self {
        self.alpha_quality = quality;
        self
    }

    /// How alpha is predicted before it is compressed. [`AlphaFilter::Fast`] by
    /// default.
    pub const fn with_alpha_filter(mut self, filter: AlphaFilter) -> Self {
        self.alpha_filter = filter;
        self
    }

    /// Stores alpha as it is, a byte for each pixel, in place of compressing it
    /// losslessly.
    pub const fn with_raw_alpha(mut self, raw: bool) -> Self {
        self.raw_alpha = raw;
        self
    }

    /// Smooths the division into [segments](Self::with_segments), so that fewer
    /// blocks are in another one than those around them.
    pub const fn with_smooth_segments(mut self, smooth: bool) -> Self {
        self.smooth_segments = smooth;
        self
    }

    /// Dithers the colours when they are made from RGB, which hides steps in smooth
    /// gradients. It is stronger at low quality.
    ///
    /// It makes no difference with [`with_sharp_yuv`](Self::with_sharp_yuv), or to
    /// [planes](crate::encode_planes).
    pub const fn with_dithering(mut self, dithering: bool) -> Self {
        self.dithering = dithering;
        self
    }

    /// Makes the colours from RGB in a slower way that keeps the edges between them
    /// sharp. The file can be a little larger, and much larger for drawings in flat
    /// colours. It makes no difference to [planes](crate::encode_planes).
    pub const fn with_sharp_yuv(mut self, sharp: bool) -> Self {
        self.sharp_yuv = sharp;
        self
    }

    /// Divides the data into 1, the default, 2, 4 or 8 partitions, for decoders
    /// that make use of them.
    ///
    /// It has an effect only with a [method](Self::with_method) below 3 or with
    /// [low memory](Self::with_low_memory).
    pub const fn with_partitions(mut self, partitions: u8) -> Self {
        self.partitions = partitions;
        self
    }

    /// How much quality may be lost, from 0, the default, to 100, to keep the first
    /// partition under the 512 KiB that the format allows. This matters for very
    /// large pictures.
    pub const fn with_partition_limit(mut self, limit: u8) -> Self {
        self.partition_limit = limit;
        self
    }

    /// Makes the file about the size of a JPEG file of the same quality.
    pub const fn with_jpeg_like_size(mut self, jpeg_like: bool) -> Self {
        self.jpeg_like_size = jpeg_like;
        self
    }

    /// Takes less memory and more time. The file can be a little larger.
    ///
    /// At the default [method](Self::with_method), an opaque picture takes about half as
    /// much memory beside its pixels. It makes no difference to the peak of a picture with
    /// alpha, most of which is for compressing the alpha.
    pub const fn with_low_memory(mut self, low_memory: bool) -> Self {
        self.low_memory = low_memory;
        self
    }

    /// Keeps the colour of fully transparent pixels as well as that of others. By
    /// default it is changed to what makes the file smallest.
    pub const fn with_exact(mut self, exact: bool) -> Self {
        self.exact = exact;
        self
    }

    fn config(&self) -> Result<Config, EncodeError> {
        let (target_size, target_psnr) = match self.target {
            None => (0, 0.0),
            Some(Target::Size(size)) => (size.get(), 0.0),
            Some(Target::Psnr(psnr)) if psnr.is_finite() && psnr > 0.0 => (0, psnr),
            Some(Target::Psnr(_)) => return Err(EncodeError::Setting(Setting::TargetPsnr)),
        };
        let partitions = match self.partitions {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => return Err(EncodeError::Setting(Setting::Partitions)),
        };
        Ok(Config {
            lossless: false,
            quality: self.quality,
            method: self.method,
            target_size,
            target_psnr,
            segments: self.segments,
            sns_strength: self.noise_shaping,
            filter_strength: self.loop_filter.strength,
            filter_sharpness: self.loop_filter.sharpness,
            filter_type: if self.loop_filter.luma_only {
                FilterType::Simple
            } else {
                FilterType::Strong
            },
            autofilter: self.loop_filter.search,
            alpha_compression: !self.raw_alpha,
            alpha_filtering: self.alpha_filter,
            alpha_quality: self.alpha_quality,
            pass: self.passes,
            preprocessing: u8::from(self.smooth_segments) | u8::from(self.dithering) << 1,
            partitions,
            partition_limit: self.partition_limit,
            emulate_jpeg_size: self.jpeg_like_size,
            low_memory: self.low_memory,
            exact: self.exact,
            use_sharp_yuv: self.sharp_yuv,
            qmin: self.quality_range.0,
            qmax: self.quality_range.1,
            ..Config::default()
        })
    }
}

/// Lossless compression, and its settings.
///
/// The settings are libwebp's, and the file is the one it writes with the same
/// settings. The ranges are checked when a picture is encoded, and a value outside
/// of one is [`EncodeError::Setting`](crate::EncodeError::Setting).
///
/// ```
/// use webp_turbo::Lossless;
///
/// let fast = Lossless::new().with_level(1);
/// let smallest = Lossless::new().with_level(9);
/// ```
///
/// The colour of fully transparent pixels is changed to what makes the file
/// smallest, unless it is [asked for](Self::with_exact).
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Lossless {
    method: u8,
    effort: f32,
    /// A level that is out of range.
    bad_level: bool,
    near_lossless: u8,
    exact: bool,
}

impl Lossless {
    /// [Level](Self::with_level) 6, which is libwebp's default.
    pub const fn new() -> Self {
        Self {
            method: 4,
            effort: 75.0,
            bad_level: false,
            near_lossless: 100,
            exact: false,
        }
    }

    /// Sets the [method](Self::with_method) and the [effort](Self::with_effort) to
    /// one of ten steps, from 0, the fastest, to 9, which gives the smallest file
    /// and takes much longer than 8.
    pub fn with_level(mut self, level: u8) -> Self {
        match Config::lossless_level(level) {
            Some((method, effort)) => {
                (self.method, self.effort, self.bad_level) = (method, effort, false);
            }
            None => self.bad_level = true,
        }
        self
    }

    /// How many ways of compressing to try, from 0, the fastest, to 6.
    pub const fn with_method(mut self, method: u8) -> Self {
        self.method = method;
        self
    }

    /// How hard each of them tries, from 0, the fastest, to 100. This is what
    /// libwebp calls the quality of a lossless picture.
    pub const fn with_effort(mut self, effort: f32) -> Self {
        self.effort = effort;
        self
    }

    /// How closely the pixels are kept, from 0 to 100. 100, the default, keeps them
    /// as they are, and lower values change them a little to make the file smaller.
    /// 60 is hard to tell from the original.
    ///
    /// It is for photographs and smooth gradients. Text and flat colours gain little or
    /// nothing, and can get larger.
    pub const fn with_near_lossless(mut self, level: u8) -> Self {
        self.near_lossless = level;
        self
    }

    /// Keeps the colour of fully transparent pixels too.
    pub const fn with_exact(mut self, exact: bool) -> Self {
        self.exact = exact;
        self
    }

    fn config(&self) -> Result<Config, EncodeError> {
        if self.bad_level {
            return Err(EncodeError::Setting(Setting::Level));
        }
        Ok(Config {
            lossless: true,
            quality: self.effort,
            method: self.method,
            near_lossless: self.near_lossless,
            exact: self.exact,
            ..Config::default()
        })
    }
}

impl Default for Lossless {
    fn default() -> Self {
        Self::new()
    }
}
