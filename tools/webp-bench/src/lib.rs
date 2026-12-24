//! What the programs of this package share: one set of settings for both
//! libraries, and this crate's calls with them.

use std::num::{NonZeroU16, NonZeroU32};

use libwebp_oracle::sys::{WebPAnimEncoderOptions, WebPConfig, WebPPreset};
use webp_turbo::{
    AlphaFilter, AnimationOptions, Coding, DecodeLimits, DecodeOptions, EncodeOptions, Image,
    LoopCount, LoopFilter, Lossless, Lossy, PixelFormat, Pixels, Rgba, Target, Upsampling,
};

/// The loop filter, by its name in libwebp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterType {
    Simple,
    Strong,
}

/// Settings of the encoder, by their names in libwebp's `WebPConfig`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub lossless: bool,
    pub quality: f32,
    pub method: u8,
    pub target_size: u32,
    pub target_psnr: f32,
    pub segments: u8,
    pub sns_strength: u8,
    pub filter_strength: u8,
    pub filter_sharpness: u8,
    pub filter_type: FilterType,
    pub autofilter: bool,
    pub alpha_compression: bool,
    pub alpha_filtering: AlphaFilter,
    pub alpha_quality: u8,
    pub pass: u8,
    pub preprocessing: u8,
    pub partitions: u8,
    pub partition_limit: u8,
    pub emulate_jpeg_size: bool,
    pub thread_level: bool,
    pub low_memory: bool,
    pub near_lossless: u8,
    pub exact: bool,
    pub use_sharp_yuv: bool,
    pub qmin: u8,
    pub qmax: u8,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            lossless: false,
            quality: 75.0,
            method: 4,
            target_size: 0,
            target_psnr: 0.0,
            segments: 4,
            sns_strength: 50,
            filter_strength: 60,
            filter_sharpness: 0,
            filter_type: FilterType::Strong,
            autofilter: false,
            alpha_compression: true,
            alpha_filtering: AlphaFilter::Fast,
            alpha_quality: 100,
            pass: 1,
            preprocessing: 0,
            partitions: 0,
            partition_limit: 0,
            emulate_jpeg_size: false,
            thread_level: false,
            low_memory: false,
            near_lossless: 100,
            exact: false,
            use_sharp_yuv: false,
            qmin: 0,
            qmax: 100,
        }
    }
}

impl Config {
    /// Takes what libwebp's preset sets.
    pub fn set_preset(&mut self, preset: WebPPreset) {
        let preset = libwebp_oracle::config_preset(preset, self.quality);
        let byte = |value| u8::try_from(value).expect("a setting of a preset");
        self.segments = byte(preset.segments);
        self.sns_strength = byte(preset.sns_strength);
        self.filter_strength = byte(preset.filter_strength);
        self.filter_sharpness = byte(preset.filter_sharpness);
        self.filter_type = if preset.filter_type == 0 {
            FilterType::Simple
        } else {
            FilterType::Strong
        };
        self.preprocessing = byte(preset.preprocessing);
    }

    /// The same without the settings that this crate has only for the other kind of
    /// coding. They matter where an animation tries both.
    #[must_use]
    pub fn of_one_coding(&self) -> Self {
        if self.lossless {
            Self {
                lossless: true,
                quality: self.quality,
                method: self.method,
                near_lossless: self.near_lossless,
                exact: self.exact,
                thread_level: self.thread_level,
                ..Self::default()
            }
        } else {
            Self {
                near_lossless: Self::default().near_lossless,
                ..self.clone()
            }
        }
    }

    /// The settings for this crate.
    pub fn coding(&self) -> Coding {
        if self.lossless {
            let lossless = Lossless::new()
                .with_method(self.method)
                .with_effort(self.quality)
                .with_near_lossless(self.near_lossless)
                .with_exact(self.exact);
            return lossless.into();
        }
        let filter = LoopFilter::new(self.filter_strength)
            .with_sharpness(self.filter_sharpness)
            .with_luma_only(self.filter_type == FilterType::Simple)
            .with_search(self.autofilter);
        let mut lossy = Lossy::new(self.quality)
            .with_method(self.method)
            .with_passes(self.pass)
            .with_quality_range(self.qmin, self.qmax)
            .with_segments(self.segments)
            .with_noise_shaping(self.sns_strength)
            .with_loop_filter(filter)
            .with_alpha_quality(self.alpha_quality)
            .with_alpha_filter(self.alpha_filtering)
            .with_raw_alpha(!self.alpha_compression)
            .with_smooth_segments(self.preprocessing & 1 != 0)
            .with_dithering(self.preprocessing & 2 != 0)
            .with_sharp_yuv(self.use_sharp_yuv || self.preprocessing & 4 != 0)
            .with_partitions(1 << self.partitions.min(7))
            .with_partition_limit(self.partition_limit)
            .with_jpeg_like_size(self.emulate_jpeg_size)
            .with_low_memory(self.low_memory)
            .with_exact(self.exact);
        if let Some(size) = NonZeroU32::new(self.target_size) {
            lossy = lossy.with_target(Target::Size(size));
        } else if self.target_psnr != 0.0 {
            lossy = lossy.with_target(Target::Psnr(self.target_psnr));
        }
        lossy.into()
    }

    /// The options for this crate.
    pub fn options(&self) -> EncodeOptions<'static> {
        let threads = if self.thread_level { 2 } else { 1 };
        EncodeOptions::new(self.coding()).with_threads(threads)
    }

    /// The same settings as libwebp's own struct.
    pub fn to_libwebp(&self) -> WebPConfig {
        let mut c = libwebp_oracle::config();
        c.lossless = self.lossless.into();
        c.quality = self.quality;
        c.method = self.method.into();
        c.target_size = i32::try_from(self.target_size).expect("a size that fits a C int");
        c.target_PSNR = self.target_psnr;
        c.segments = self.segments.into();
        c.sns_strength = self.sns_strength.into();
        c.filter_strength = self.filter_strength.into();
        c.filter_sharpness = self.filter_sharpness.into();
        c.filter_type = (self.filter_type == FilterType::Strong).into();
        c.autofilter = self.autofilter.into();
        c.alpha_compression = self.alpha_compression.into();
        c.alpha_filtering = match self.alpha_filtering {
            AlphaFilter::None => 0,
            AlphaFilter::Best => 2,
            _ => 1,
        };
        c.alpha_quality = self.alpha_quality.into();
        c.pass = self.pass.into();
        c.preprocessing = self.preprocessing.into();
        c.partitions = self.partitions.into();
        c.partition_limit = self.partition_limit.into();
        c.emulate_jpeg_size = self.emulate_jpeg_size.into();
        c.thread_level = self.thread_level.into();
        c.low_memory = self.low_memory.into();
        c.near_lossless = self.near_lossless.into();
        c.exact = self.exact.into();
        c.use_sharp_yuv = self.use_sharp_yuv.into();
        c.qmin = self.qmin.into();
        c.qmax = self.qmax.into();
        c
    }
}

/// Settings of an animation, by their names in libwebp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimConfig {
    pub background: Rgba,
    /// 0 is forever.
    pub loop_count: u16,
    pub minimize_size: bool,
    pub kmin: u32,
    pub kmax: u32,
    pub allow_mixed: bool,
}

impl Default for AnimConfig {
    fn default() -> Self {
        Self {
            background: Rgba::new(255, 255, 255, 255),
            loop_count: 0,
            minimize_size: false,
            // No limit.
            kmin: i32::MAX as u32 - 1,
            kmax: i32::MAX as u32,
            allow_mixed: false,
        }
    }
}

impl AnimConfig {
    /// The options for this crate.
    pub fn options(&self) -> AnimationOptions<'static> {
        let count = NonZeroU16::new(self.loop_count).map_or(LoopCount::Forever, LoopCount::Times);
        AnimationOptions::new()
            .with_background(self.background)
            .with_loop_count(count)
            .with_minimized_size(self.minimize_size)
            .with_key_frame_interval(self.kmin, self.kmax)
            .with_mixed_coding(self.allow_mixed)
    }

    /// The same settings as libwebp's own struct.
    pub fn to_libwebp(&self) -> WebPAnimEncoderOptions {
        let int = |value: u32| i32::try_from(value).expect("a number that fits a C int");
        let Rgba { r, g, b, a } = self.background;
        let mut options = libwebp_oracle::mux::anim_options();
        options.anim_params.bgcolor = u32::from_be_bytes([a, r, g, b]);
        options.anim_params.loop_count = self.loop_count.into();
        options.minimize_size = self.minimize_size.into();
        options.kmin = int(self.kmin);
        options.kmax = int(self.kmax);
        options.allow_mixed = self.allow_mixed.into();
        options
    }
}

/// Pixels of 1 channel for grey, 2 for grey with alpha, 3 for RGB and 4 for RGBA.
pub fn pixels(data: &[u8], width: u32, height: u32, channels: usize) -> Pixels<'_> {
    match channels {
        1 => Pixels::luma8(data, width, height),
        2 => Pixels::luma_alpha8(data, width, height),
        3 => Pixels::new(data, width, height, PixelFormat::Rgb8),
        _ => Pixels::new(data, width, height, PixelFormat::Rgba8),
    }
}

/// Reads the headers of a file of any size.
pub fn read(file: &[u8]) -> Result<Image<'_>, String> {
    webp_turbo::read(file, DecodeLimits::new(u64::MAX)).map_err(|e| describe(&e))
}

/// Decodes to RGB, or to RGBA if there is alpha.
pub fn decode(image: &Image<'_>, upsampling: Upsampling) -> Result<Vec<u8>, String> {
    let options = DecodeOptions::new(image.native_format()).with_upsampling(upsampling);
    image.to_pixels(&options).map_err(|e| describe(&e))
}

/// An error and what is behind it.
pub fn describe(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(error) = source {
        text += &format!(": {error}");
        source = error.source();
    }
    text
}
