//! What the encoder is asked to do: libwebp's `WebPConfig`, its presets and
//! its validation, ported from `src/enc/config_enc.c`.

use std::fmt;

/// What kind of image is being encoded: libwebp's `WebPImageHint`.
///
/// Accepted and ignored: libwebp only sizes a buffer by it, and the file does
/// not depend on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageHint {
    /// Nothing in particular.
    #[default]
    Default,
    /// A digital picture, such as a portrait or an indoor shot.
    Picture,
    /// An outdoor photograph with natural lighting.
    Photo,
    /// An image with few distinct tones, such as a graph or map tiles.
    Graph,
}

/// A starting point for the lossy settings: libwebp's `WebPPreset`. Give one
/// to [`EncoderConfig::preset`](crate::EncoderConfig::preset).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Preset {
    /// The settings of `EncoderConfig::default()`.
    #[default]
    Default,
    /// A digital picture, such as a portrait or an indoor shot.
    Picture,
    /// An outdoor photograph with natural lighting.
    Photo,
    /// A hand or line drawing with fine, high-contrast detail.
    Drawing,
    /// A small, colourful image.
    Icon,
    /// An image of text.
    Text,
}

/// Which deblocking filter a lossy image asks its decoder to apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilterType {
    /// The simple filter, which leaves colour alone and is faster to decode.
    Simple,
    /// The strong filter, which also smooths colour.
    #[default]
    Strong,
}

/// How the alpha of a lossy image is predicted before it is stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlphaFiltering {
    /// It is not predicted.
    None,
    /// One predictor, chosen by a quick estimate.
    #[default]
    Fast,
    /// Every predictor is tried and the smallest result kept. Slower.
    Best,
}

/// Every setting of the encoder. The names, ranges and defaults are those of
/// libwebp's `WebPConfig`, and the same settings give the file libwebp gives.
///
/// Start from [`default`](Self::default) or [`preset`](Self::preset), change
/// what matters, and give the result to
/// [`WebPEncoder::set_config`](crate::WebPEncoder::set_config):
///
/// ```
/// use webp_turbo::{ColorType, EncoderConfig, WebPEncoder};
///
/// let config = EncoderConfig {
///     quality: 80.0,
///     method: 6,
///     ..EncoderConfig::default()
/// };
/// let mut file = Vec::new();
/// let mut encoder = WebPEncoder::new(&mut file);
/// encoder.set_config(config);
/// encoder.encode(&[128; 8 * 8 * 3], 8, 8, ColorType::Rgb8)?;
/// # Ok::<(), webp_turbo::EncodingError>(())
/// ```
///
/// A setting out of its range is refused when encoding starts, or earlier by
/// [`validate`](Self::validate).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Encode losslessly. Default: false.
    pub lossless: bool,
    /// 0.0 to 100.0. For a lossy image, 0 gives the smallest file and 100 the
    /// best picture. For a lossless one, the effort to spend: 0 is fastest and
    /// 100 gives the smallest file. Default: 75.
    pub quality: f32,
    /// 0 to 6: how hard to work. 0 is fastest, 6 is slowest and gives the
    /// smallest file for the quality. Default: 4.
    pub method: u8,
    /// What kind of image this is. Accepted and ignored: it does not change
    /// the file.
    pub image_hint: ImageHint,
    /// The file size to aim for, in bytes, instead of using `quality`. 0 for
    /// none, the default. Wins over `target_psnr`, and takes effect with
    /// `pass` above 1. Lossy only.
    pub target_size: u32,
    /// The least distortion to aim for, as a PSNR in dB, instead of using
    /// `quality`. 0 for none, the default. Takes effect with `pass` above 1.
    /// Lossy only.
    pub target_psnr: f32,
    /// 1 to 4: how many groups the blocks of a lossy image may be divided
    /// into, each with its own quality. Default: 4.
    pub segments: u8,
    /// 0 to 100: how much detail to move from busy areas, where losses show
    /// less, to smooth ones. 0 is off. Default: 50. Lossy only.
    pub sns_strength: u8,
    /// 0 to 100: how strongly the decoder smooths the edges of blocks. 0 is
    /// off. Default: 60. Lossy only.
    pub filter_strength: u8,
    /// 0 to 7: how much that smoothing spares detail. 0 is the sharpest
    /// setting. Default: 0. Lossy only.
    pub filter_sharpness: u8,
    /// Which smoothing filter to use, if `filter_strength` or `autofilter`
    /// asks for one. Lossy only.
    pub filter_type: FilterType,
    /// Find the best `filter_strength` for the image. Slower. Default: false.
    /// Lossy only.
    pub autofilter: bool,
    /// Compress the alpha of a lossy image losslessly, instead of storing it
    /// as it is. Default: true.
    pub alpha_compression: bool,
    /// How the alpha of a lossy image is predicted.
    pub alpha_filtering: AlphaFiltering,
    /// 0 to 100: 100 keeps the alpha of a lossy image exactly, and lower
    /// values keep fewer levels of it. Default: 100.
    pub alpha_quality: u8,
    /// 1 to 10: how many times to go over a lossy image, to refine the
    /// statistics it is coded with or to reach a target. Default: 1.
    pub pass: u8,
    /// Accepted and ignored: this crate does not hand back the picture as the
    /// decoder will see it. It does not change the file.
    pub show_compressed: bool,
    /// 0 to 7, a sum of flags. 1 smooths the division into `segments`. 2
    /// dithers the colour when converting from RGB. 4 does what
    /// `use_sharp_yuv` does. Default: 0. Lossy only.
    pub preprocessing: u8,
    /// 0 to 3: the number of partitions the coded data is divided into, as a
    /// power of two. Has an effect only with a `method` below 3 or with
    /// `low_memory`. Default: 0. Lossy only.
    pub partitions: u8,
    /// 0 to 100: how much quality may be lost to keep the first partition
    /// under the 512 KiB the format allows, which matters for very large
    /// images. Default: 0. Lossy only.
    pub partition_limit: u8,
    /// Adjust the compression so that the file is about the size of a JPEG of
    /// the same quality. Default: false. Lossy only.
    pub emulate_jpeg_size: bool,
    /// Use a second thread where there is work for one, for less elapsed time
    /// and more memory. The file is the same. Default: false, which starts no
    /// thread.
    ///
    /// A lossy encode analyses the picture in two parts, and then compresses
    /// the alpha plane next to the colours. A lossless encode shares out the
    /// combinations of transforms it tries, of which there are several only
    /// with `method` 6 at quality 100, and with `method` 5 from quality 75
    /// for some images of few colours. Has no effect on WebAssembly.
    pub thread_level: bool,
    /// Use less memory and more time. Default: false. Lossy only.
    pub low_memory: bool,
    /// 0 to 100: how closely a lossless image is kept. 100 keeps it exactly,
    /// and lower values change pixels a little to make the file smaller.
    /// Default: 100. Lossless only.
    pub near_lossless: u8,
    /// Keep the colour of fully transparent pixels, which is otherwise
    /// changed to make the file smaller. Default: false.
    pub exact: bool,
    /// Convert from RGB in a slower way that keeps coloured edges sharp.
    /// Default: false. Lossy only.
    pub use_sharp_yuv: bool,
    /// 0 to 100, at most `qmax`: the lowest quality to use when aiming for a
    /// target. Default: 0. Lossy only.
    pub qmin: u8,
    /// 0 to 100: the highest one. Default: 100. Lossy only.
    pub qmax: u8,
}

/// A setting that can be refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigField {
    /// `quality`: 0 to 100.
    Quality,
    /// `target_psnr`: 0 or more.
    TargetPsnr,
    /// `method`: 0 to 6.
    Method,
    /// `segments`: 1 to 4.
    Segments,
    /// `sns_strength`: 0 to 100.
    SnsStrength,
    /// `filter_strength`: 0 to 100.
    FilterStrength,
    /// `filter_sharpness`: 0 to 7.
    FilterSharpness,
    /// `pass`: 1 to 10.
    Pass,
    /// `qmin` and `qmax`: 0 to 100, with `qmin` at most `qmax`.
    QualityRange,
    /// `preprocessing`: 0 to 7.
    Preprocessing,
    /// `partitions`: 0 to 3.
    Partitions,
    /// `partition_limit`: 0 to 100.
    PartitionLimit,
    /// `alpha_quality`: 0 to 100.
    AlphaQuality,
    /// `near_lossless`: 0 to 100.
    NearLossless,
    /// The level given to
    /// [`lossless_preset`](crate::EncoderConfig::lossless_preset): 0 to 9.
    LosslessLevel,
}

impl fmt::Display for ConfigField {
    /// The setting's name and range.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ConfigField::Quality => "quality must be 0 to 100",
            ConfigField::TargetPsnr => "target_psnr must be 0 or more",
            ConfigField::Method => "method must be 0 to 6",
            ConfigField::Segments => "segments must be 1 to 4",
            ConfigField::SnsStrength => "sns_strength must be 0 to 100",
            ConfigField::FilterStrength => "filter_strength must be 0 to 100",
            ConfigField::FilterSharpness => "filter_sharpness must be 0 to 7",
            ConfigField::Pass => "pass must be 1 to 10",
            ConfigField::QualityRange => "qmin and qmax must be 0 to 100 and in order",
            ConfigField::Preprocessing => "preprocessing must be 0 to 7",
            ConfigField::Partitions => "partitions must be 0 to 3",
            ConfigField::PartitionLimit => "partition_limit must be 0 to 100",
            ConfigField::AlphaQuality => "alpha_quality must be 0 to 100",
            ConfigField::NearLossless => "near_lossless must be 0 to 100",
            ConfigField::LosslessLevel => "the lossless level must be 0 to 9",
        })
    }
}

/// A configuration was refused because a setting is out of its range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidConfig(pub(crate) ConfigField);

impl InvalidConfig {
    /// The first setting found out of range.
    #[must_use]
    pub fn field(&self) -> ConfigField {
        self.0
    }
}

impl fmt::Display for InvalidConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for InvalidConfig {}

impl Default for Config {
    /// Lossy at quality 75 and method 4: libwebp's `WebPConfigInit`.
    fn default() -> Self {
        Config {
            lossless: false,
            quality: 75.0,
            method: 4,
            image_hint: ImageHint::Default,
            target_size: 0,
            target_psnr: 0.0,
            segments: 4,
            sns_strength: 50,
            filter_strength: 60,
            filter_sharpness: 0,
            filter_type: FilterType::Strong,
            autofilter: false,
            alpha_compression: true,
            alpha_filtering: AlphaFiltering::Fast,
            alpha_quality: 100,
            pass: 1,
            show_compressed: false,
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

/// `kLosslessPresets`: the method and quality of each `-z` level.
const LOSSLESS_PRESETS: [(u8, u8); 10] = [
    (0, 0),
    (1, 20),
    (2, 25),
    (3, 30),
    (3, 50),
    (4, 50),
    (4, 75),
    (4, 90),
    (5, 90),
    (6, 100),
];

impl Config {
    /// The settings libwebp recommends for a kind of lossy image, at
    /// `quality`: its `WebPConfigPreset`.
    ///
    /// # Errors
    ///
    /// When `quality` is not 0 to 100.
    pub fn preset(preset: Preset, quality: f32) -> Result<Config, InvalidConfig> {
        let mut config = Config {
            quality,
            ..Config::default()
        };
        match preset {
            Preset::Default => {}
            Preset::Picture => {
                config.sns_strength = 80;
                config.filter_sharpness = 4;
                config.filter_strength = 35;
                config.preprocessing &= !2;
            }
            Preset::Photo => {
                config.sns_strength = 80;
                config.filter_sharpness = 3;
                config.filter_strength = 30;
                config.preprocessing |= 2;
            }
            Preset::Drawing => {
                config.sns_strength = 25;
                config.filter_sharpness = 6;
                config.filter_strength = 10;
            }
            Preset::Icon => {
                config.sns_strength = 0;
                config.filter_strength = 0;
                config.preprocessing &= !2;
            }
            Preset::Text => {
                config.sns_strength = 0;
                config.filter_strength = 0;
                config.preprocessing &= !2;
                config.segments = 2;
            }
        }
        config.validate()?;
        Ok(config)
    }

    /// Switches to lossless and sets `method` and `quality` for a `level` of
    /// effort, from 0, the fastest, to 9, which gives the smallest file:
    /// libwebp's `WebPConfigLosslessPreset`. The other settings are kept.
    ///
    /// # Errors
    ///
    /// When `level` is above 9; nothing is changed then.
    pub fn lossless_preset(&mut self, level: u8) -> Result<(), InvalidConfig> {
        let &(method, quality) = LOSSLESS_PRESETS
            .get(usize::from(level))
            .ok_or(InvalidConfig(ConfigField::LosslessLevel))?;
        self.lossless = true;
        self.method = method;
        self.quality = f32::from(quality);
        Ok(())
    }

    /// Checks that every setting is in its range: libwebp's
    /// `WebPValidateConfig`. Encoding does this too.
    ///
    /// # Errors
    ///
    /// Names the first setting found out of range.
    pub fn validate(&self) -> Result<(), InvalidConfig> {
        let check = |ok: bool, field: ConfigField| {
            if ok {
                Ok(())
            } else {
                Err(InvalidConfig(field))
            }
        };
        // A NaN is refused here. libwebp lets one through, because both of its
        // comparisons against a NaN are false.
        check((0.0..=100.0).contains(&self.quality), ConfigField::Quality)?;
        check(self.target_psnr >= 0.0, ConfigField::TargetPsnr)?;
        check(self.method <= 6, ConfigField::Method)?;
        check((1..=4).contains(&self.segments), ConfigField::Segments)?;
        check(self.sns_strength <= 100, ConfigField::SnsStrength)?;
        check(self.filter_strength <= 100, ConfigField::FilterStrength)?;
        check(self.filter_sharpness <= 7, ConfigField::FilterSharpness)?;
        check((1..=10).contains(&self.pass), ConfigField::Pass)?;
        check(
            self.qmax <= 100 && self.qmin <= self.qmax,
            ConfigField::QualityRange,
        )?;
        check(self.preprocessing <= 7, ConfigField::Preprocessing)?;
        check(self.partitions <= 3, ConfigField::Partitions)?;
        check(self.partition_limit <= 100, ConfigField::PartitionLimit)?;
        check(self.alpha_quality <= 100, ConfigField::AlphaQuality)?;
        check(self.near_lossless <= 100, ConfigField::NearLossless)?;
        Ok(())
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use libwebp_oracle::sys;

    use super::*;
    use crate::enc::test_util::to_libwebp;

    /// Every setting, as a comparable tuple of what libwebp holds.
    fn fields(c: &sys::WebPConfig) -> [i64; 28] {
        [
            c.lossless.into(),
            c.quality.to_bits().into(),
            c.method.into(),
            c.image_hint as i64,
            c.target_size.into(),
            c.target_PSNR.to_bits().into(),
            c.segments.into(),
            c.sns_strength.into(),
            c.filter_strength.into(),
            c.filter_sharpness.into(),
            c.filter_type.into(),
            c.autofilter.into(),
            c.alpha_compression.into(),
            c.alpha_filtering.into(),
            c.alpha_quality.into(),
            c.pass.into(),
            c.show_compressed.into(),
            c.preprocessing.into(),
            c.partitions.into(),
            c.partition_limit.into(),
            c.emulate_jpeg_size.into(),
            c.thread_level.into(),
            c.low_memory.into(),
            c.near_lossless.into(),
            c.exact.into(),
            c.use_sharp_yuv.into(),
            c.qmin.into(),
            c.qmax.into(),
        ]
    }

    #[test]
    fn every_preset_matches_libwebp() {
        let presets = [
            (Preset::Default, sys::WebPPreset::WEBP_PRESET_DEFAULT),
            (Preset::Picture, sys::WebPPreset::WEBP_PRESET_PICTURE),
            (Preset::Photo, sys::WebPPreset::WEBP_PRESET_PHOTO),
            (Preset::Drawing, sys::WebPPreset::WEBP_PRESET_DRAWING),
            (Preset::Icon, sys::WebPPreset::WEBP_PRESET_ICON),
            (Preset::Text, sys::WebPPreset::WEBP_PRESET_TEXT),
        ];
        for (ours, theirs) in presets {
            for quality in [0.0, 37.5, 75.0, 100.0] {
                let config = Config::preset(ours, quality).unwrap();
                let reference = libwebp_oracle::config_preset(theirs, quality);
                assert_eq!(
                    fields(&to_libwebp(&config)),
                    fields(&reference),
                    "{ours:?} at {quality}"
                );
            }
        }
        assert_eq!(
            fields(&to_libwebp(&Config::default())),
            fields(&libwebp_oracle::config())
        );
    }

    #[test]
    fn every_lossless_level_matches_libwebp() {
        for level in 0..=9u8 {
            let mut config = Config::default();
            config.lossless_preset(level).unwrap();
            let mut reference = libwebp_oracle::config();
            assert!(libwebp_oracle::lossless_preset(
                &mut reference,
                level.into()
            ));
            assert_eq!(
                fields(&to_libwebp(&config)),
                fields(&reference),
                "level {level}"
            );
        }
        assert_eq!(
            Config::default().lossless_preset(10),
            Err(InvalidConfig(ConfigField::LosslessLevel))
        );
    }

    #[test]
    fn validation_agrees_with_libwebp() {
        let edits: [fn(&mut Config); 15] = [
            |c| c.quality = 100.5,
            |c| c.quality = -0.5,
            |c| c.target_psnr = -1.0,
            |c| c.method = 7,
            |c| c.segments = 0,
            |c| c.segments = 5,
            |c| c.sns_strength = 101,
            |c| c.filter_strength = 101,
            |c| c.filter_sharpness = 8,
            |c| c.pass = 0,
            |c| c.pass = 11,
            |c| c.qmin = 60,
            |c| c.preprocessing = 8,
            |c| c.partitions = 4,
            |c| c.near_lossless = 101,
        ];
        for (index, edit) in edits.iter().enumerate() {
            let mut config = Config::default();
            if index == 11 {
                config.qmax = 50;
            }
            edit(&mut config);
            assert!(config.validate().is_err(), "edit {index} should be refused");
            assert!(
                !libwebp_oracle::validate(&to_libwebp(&config)),
                "libwebp accepts edit {index}"
            );
        }
        let accepted = Config {
            qmin: 10,
            qmax: 90,
            partition_limit: 100,
            alpha_quality: 0,
            ..Config::default()
        };
        assert_eq!(accepted.validate(), Ok(()));

        let nan = Config {
            quality: f32::NAN,
            ..Config::default()
        };
        assert_eq!(nan.validate(), Err(InvalidConfig(ConfigField::Quality)));
        assert!(libwebp_oracle::validate(&to_libwebp(&accepted)));
    }
}
