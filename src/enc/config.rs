//! What the encoder is asked to do: libwebp's `WebPConfig`, its presets and
//! its validation, ported from `src/enc/config_enc.c`.

/// What kind of image is being encoded: `WebPImageHint`. Lossless only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ImageHint {
    /// `WEBP_HINT_DEFAULT`.
    #[default]
    Default,
    /// `WEBP_HINT_PICTURE`: a digital picture, such as a portrait or an
    /// indoor shot.
    Picture,
    /// `WEBP_HINT_PHOTO`: an outdoor photograph with natural lighting.
    Photo,
    /// `WEBP_HINT_GRAPH`: a discrete-tone image, such as a graph or map tiles.
    Graph,
}

/// A starting point for the lossy settings: `WebPPreset`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Preset {
    /// `WEBP_PRESET_DEFAULT`.
    #[default]
    Default,
    /// `WEBP_PRESET_PICTURE`.
    Picture,
    /// `WEBP_PRESET_PHOTO`.
    Photo,
    /// `WEBP_PRESET_DRAWING`.
    Drawing,
    /// `WEBP_PRESET_ICON`.
    Icon,
    /// `WEBP_PRESET_TEXT`.
    Text,
}

/// Which in-loop deblocking filter a lossy image asks its decoder for:
/// `filter_type`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum FilterType {
    /// 0: the simple filter.
    Simple,
    /// 1: the strong filter, which also filters chroma.
    #[default]
    Strong,
}

/// How the alpha plane is predicted before it is compressed:
/// `alpha_filtering`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AlphaFiltering {
    /// 0: no prediction.
    None,
    /// 1: one filter, chosen by a quick estimate.
    #[default]
    Fast,
    /// 2: every filter is tried and the smallest result kept.
    Best,
}

/// Encoder settings. Each field is the `WebPConfig` field of the same name
/// and means what libwebp's `encode.h` says it means; where libwebp uses an
/// `int` for a yes or no, this uses a `bool`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Config {
    /// Lossless when true, lossy when false.
    pub(crate) lossless: bool,
    /// 0.0..=100.0. Lossy: 0 is the smallest file, 100 the best quality.
    /// Lossless: the effort spent, 100 being the slowest and smallest.
    pub(crate) quality: f32,
    /// 0..=6: the speed against size trade-off, 6 being slowest and smallest.
    pub(crate) method: u8,
    /// The kind of image. Lossless only.
    pub(crate) image_hint: ImageHint,
    /// When non-zero, the file size in bytes to aim for. Overrides `quality`.
    pub(crate) target_size: u32,
    /// When non-zero, the PSNR in dB to aim for. Overrides `target_size`.
    pub(crate) target_psnr: f32,
    /// 1..=4: the most segments to use.
    pub(crate) segments: u8,
    /// 0..=100: spatial noise shaping strength.
    pub(crate) sns_strength: u8,
    /// 0..=100: deblocking filter strength, 0 being off.
    pub(crate) filter_strength: u8,
    /// 0..=7: deblocking filter sharpness, 0 being sharpest.
    pub(crate) filter_sharpness: u8,
    /// Which deblocking filter, when `filter_strength` or `autofilter` is on.
    pub(crate) filter_type: FilterType,
    /// Adjust the filter strength automatically.
    pub(crate) autofilter: bool,
    /// Compress the alpha plane losslessly; false stores it raw.
    pub(crate) alpha_compression: bool,
    /// How the alpha plane is predicted.
    pub(crate) alpha_filtering: AlphaFiltering,
    /// 0..=100: 100 keeps alpha exactly, lower values quantise its levels.
    pub(crate) alpha_quality: u8,
    /// 1..=10: entropy-analysis passes.
    pub(crate) pass: u8,
    /// Export the compressed picture back, without in-loop filtering.
    pub(crate) show_compressed: bool,
    /// 0..=7, a bit set: 1 is segment smoothing, 2 is pseudo-random
    /// dithering, 4 is libwebp's reserved third bit.
    pub(crate) preprocessing: u8,
    /// 0..=3: log2 of the number of token partitions.
    pub(crate) partitions: u8,
    /// 0..=100: quality degradation allowed to fit the first partition's
    /// 512 KiB limit.
    pub(crate) partition_limit: u8,
    /// Remap the settings to match the size a JPEG of this quality would be.
    pub(crate) emulate_jpeg_size: bool,
    /// Encode with more than one thread.
    pub(crate) thread_level: bool,
    /// Use less memory at the cost of more CPU time.
    pub(crate) low_memory: bool,
    /// 0..=100: near-lossless preprocessing, 100 being off and 0 the most
    /// loss.
    pub(crate) near_lossless: u8,
    /// Keep the RGB values under fully transparent pixels.
    pub(crate) exact: bool,
    /// Use the sharp, slower RGB to YUV conversion when one is needed.
    pub(crate) use_sharp_yuv: bool,
    /// 0..=100: the lowest quality factor a size or PSNR search may use.
    pub(crate) qmin: u8,
    /// 0..=100, at least `qmin`: the highest one.
    pub(crate) qmax: u8,
}

/// A setting that validation can refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum ConfigField {
    /// `quality`.
    Quality,
    /// `target_psnr`.
    TargetPsnr,
    /// `method`.
    Method,
    /// `segments`.
    Segments,
    /// `sns_strength`.
    SnsStrength,
    /// `filter_strength`.
    FilterStrength,
    /// `filter_sharpness`.
    FilterSharpness,
    /// `pass`.
    Pass,
    /// `qmin` and `qmax`.
    QualityRange,
    /// `preprocessing`.
    Preprocessing,
    /// `partitions`.
    Partitions,
    /// `partition_limit`.
    PartitionLimit,
    /// `alpha_quality`.
    AlphaQuality,
    /// `near_lossless`.
    NearLossless,
    /// The level given to [`Config::lossless_preset`].
    LosslessLevel,
}

/// A configuration that libwebp's `WebPValidateConfig` would refuse, and the
/// first setting found out of range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InvalidConfig(pub(crate) ConfigField);

impl Default for Config {
    /// `WebPConfigInit`: the default preset at quality 75.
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
    /// `WebPConfigPreset`: the settings of `preset` at `quality`.
    pub(crate) fn preset(preset: Preset, quality: f32) -> Result<Config, InvalidConfig> {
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

    /// `WebPConfigLosslessPreset`: switches to lossless at `level`, 0 being
    /// the fastest and 9 the smallest.
    pub(crate) fn lossless_preset(&mut self, level: u8) -> Result<(), InvalidConfig> {
        let &(method, quality) = LOSSLESS_PRESETS
            .get(usize::from(level))
            .ok_or(InvalidConfig(ConfigField::LosslessLevel))?;
        self.lossless = true;
        self.method = method;
        self.quality = f32::from(quality);
        Ok(())
    }

    /// `WebPValidateConfig`: the checks libwebp makes, in its order, less the
    /// ones the field types already make.
    pub(crate) fn validate(&self) -> Result<(), InvalidConfig> {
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

#[cfg(test)]
mod tests {
    use libwebp_oracle::sys;

    use super::*;

    /// The same settings as libwebp's own struct.
    fn to_libwebp(config: &Config) -> sys::WebPConfig {
        let mut c = libwebp_oracle::config();
        c.lossless = config.lossless.into();
        c.quality = config.quality;
        c.method = config.method.into();
        c.image_hint = match config.image_hint {
            ImageHint::Default => sys::WebPImageHint::WEBP_HINT_DEFAULT,
            ImageHint::Picture => sys::WebPImageHint::WEBP_HINT_PICTURE,
            ImageHint::Photo => sys::WebPImageHint::WEBP_HINT_PHOTO,
            ImageHint::Graph => sys::WebPImageHint::WEBP_HINT_GRAPH,
        };
        c.target_size = config.target_size as i32;
        c.target_PSNR = config.target_psnr;
        c.segments = config.segments.into();
        c.sns_strength = config.sns_strength.into();
        c.filter_strength = config.filter_strength.into();
        c.filter_sharpness = config.filter_sharpness.into();
        c.filter_type = match config.filter_type {
            FilterType::Simple => 0,
            FilterType::Strong => 1,
        };
        c.autofilter = config.autofilter.into();
        c.alpha_compression = config.alpha_compression.into();
        c.alpha_filtering = match config.alpha_filtering {
            AlphaFiltering::None => 0,
            AlphaFiltering::Fast => 1,
            AlphaFiltering::Best => 2,
        };
        c.alpha_quality = config.alpha_quality.into();
        c.pass = config.pass.into();
        c.show_compressed = config.show_compressed.into();
        c.preprocessing = config.preprocessing.into();
        c.partitions = config.partitions.into();
        c.partition_limit = config.partition_limit.into();
        c.emulate_jpeg_size = config.emulate_jpeg_size.into();
        c.thread_level = config.thread_level.into();
        c.low_memory = config.low_memory.into();
        c.near_lossless = config.near_lossless.into();
        c.exact = config.exact.into();
        c.use_sharp_yuv = config.use_sharp_yuv.into();
        c.qmin = config.qmin.into();
        c.qmax = config.qmax.into();
        c
    }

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
