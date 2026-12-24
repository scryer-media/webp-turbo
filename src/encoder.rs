//! Encoding of WebP images.
use std::io::{self, Write};

use quick_error::quick_error;

use crate::container::{Mux, MuxError};
use crate::enc::picture::{PixelLayout, YuvConversion};
use crate::enc::{self, Config, InvalidConfig, Picture};
use crate::lossless::{EncoderParams, encode_frame_lossless};

/// Color type of the image.
///
/// Note that the WebP format doesn't have a concept of color type. All images are encoded as RGBA
/// and some decoders may treat them as such. This enum is used to indicate the color type of the
/// input data provided to the encoder, which can help improve compression ratio.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColorType {
    /// Opaque image with a single luminance byte per pixel.
    L8,
    /// Image with a luminance and alpha byte per pixel.
    La8,
    /// Opaque image with a red, green, and blue byte per pixel.
    Rgb8,
    /// Image with a red, green, blue, and alpha byte per pixel.
    Rgba8,
}

impl ColorType {
    /// The number of bytes in the data of an image of this size.
    pub(crate) fn data_len(self, width: u32, height: u32) -> u64 {
        let bytes_per_pixel = match self {
            ColorType::L8 => 1,
            ColorType::La8 => 2,
            ColorType::Rgb8 => 3,
            ColorType::Rgba8 => 4,
        };
        (u64::from(width) * u64::from(height)).saturating_mul(bytes_per_pixel)
    }
}

quick_error! {
    /// Error that can occur during encoding.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum EncodingError {
        /// An IO error occurred.
        IoError(err: io::Error) {
            from()
            display("IO error: {}", err)
            source(err)
        }

        /// The image dimensions are not allowed by the WebP format.
        InvalidDimensions {
            display("Invalid dimensions")
        }

        /// A setting of the [`EncoderConfig`](crate::EncoderConfig) is out of
        /// its range.
        InvalidConfig(err: InvalidConfig) {
            from()
            display("Invalid configuration: {}", err)
            source(err)
        }

        /// The settings are valid, but this version of the crate cannot do
        /// what they ask for.
        Unsupported {
            display("The configuration is not supported")
        }

        /// There is not enough memory.
        OutOfMemory {
            display("Out of memory")
        }

        /// The first partition of a lossy image is over the 512 KiB the
        /// format allows. Raising `partition_limit` or lowering the quality
        /// can bring it under.
        Partition0Overflow {
            display("The first partition is over 512 KiB")
        }

        /// A partition of a lossy image is over the 16 MiB the format allows.
        /// Raising `partitions` or lowering the quality can bring it under.
        PartitionOverflow {
            display("A partition is over 16 MiB")
        }

        /// The file would be over 4 GiB.
        FileTooBig {
            display("The file would be over 4 GiB")
        }

        /// The metadata could not be added to the file.
        Container(err: MuxError) {
            from()
            display("Container error: {}", err)
            source(err)
        }
    }
}

/// Imports an image. `data` has the length `color` gives it.
pub(crate) fn import(
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    use_argb: bool,
) -> Result<Picture, EncodingError> {
    let conversion = (!use_argb).then_some(YuvConversion::Plain);
    import_as(data, width, height, color, conversion)
}

/// Imports an image, converted to YUV as `conversion` says or without one as
/// ARGB. `data` has the length `color` gives it.
fn import_as(
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
    conversion: Option<YuvConversion>,
) -> Result<Picture, EncodingError> {
    let side = |side| usize::try_from(side).map_err(|_| EncodingError::InvalidDimensions);
    let (width, height) = (side(width)?, side(height)?);
    if matches!(color, ColorType::L8 | ColorType::La8)
        && matches!(conversion, None | Some(YuvConversion::Plain))
    {
        let has_alpha = color == ColorType::La8;
        let use_argb = conversion.is_none();
        let picture = Picture::import_grey(width, height, data, has_alpha, use_argb)?;
        return Ok(picture);
    }

    let expanded: Vec<u8>;
    let (pixels, layout) = match color {
        ColorType::L8 => {
            expanded = data.iter().flat_map(|&p| [p, p, p]).collect();
            (&expanded[..], PixelLayout::Rgb)
        }
        ColorType::La8 => {
            let pixels = data.chunks_exact(2);
            expanded = pixels.flat_map(|p| [p[0], p[0], p[0], p[1]]).collect();
            (&expanded[..], PixelLayout::Rgba)
        }
        ColorType::Rgb8 => (data, PixelLayout::Rgb),
        ColorType::Rgba8 => (data, PixelLayout::Rgba),
    };
    let stride = width
        .checked_mul(layout.step())
        .ok_or(EncodingError::InvalidDimensions)?;
    Ok(match conversion {
        Some(conversion) => {
            Picture::import_yuva(width, height, pixels, stride, layout, conversion)?
        }
        None => Picture::import(width, height, pixels, stride, layout, true)?,
    })
}

/// Encodes an image to a complete WebP file without metadata.
fn encode_with_config(
    config: &Config,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
) -> Result<Vec<u8>, EncodingError> {
    config.validate()?;
    // libwebp converts from an ARGB picture when the conversion has settings.
    // Converting the caller's pixels gives the same planes for less memory.
    let conversion = (!config.lossless).then(|| config.yuv_conversion());
    let picture = import_as(data, width, height, color, conversion)?;
    Ok(enc::encode_owned(config, picture)?)
}

/// Whether [`enc::encode`] can encode losslessly. While it cannot,
/// [`EncoderParams`] encode losslessly with the older encoder in
/// `src/lossless/encoder/`, and store the alpha of a lossy image as it is.
const HAS_LOSSLESS_ENCODER: bool = true;

/// The configuration that does what `params` ask for.
fn config_for(params: &EncoderParams) -> Config {
    if params.use_lossy {
        Config {
            quality: params.lossy_quality.into(),
            alpha_compression: HAS_LOSSLESS_ENCODER,
            ..Config::default()
        }
    } else {
        Config {
            lossless: true,
            // These parameters have always kept every pixel as it is.
            exact: true,
            ..Config::default()
        }
    }
}

/// Encodes an image as `params` say, to what [`Mux::set_image`] takes: a WebP
/// file or the payload of a `VP8L` chunk.
fn encode_with_params(
    params: EncoderParams,
    data: &[u8],
    width: u32,
    height: u32,
    color: ColorType,
) -> Result<Vec<u8>, EncodingError> {
    if params.use_lossy || HAS_LOSSLESS_ENCODER {
        return encode_with_config(&config_for(&params), data, width, height, color);
    }
    let mut frame = Vec::new();
    encode_frame_lossless(&mut frame, data, width, height, color, params, false)?;
    Ok(frame)
}

/// A file of the encoder's, taken apart to be written with metadata. [`Mux`]
/// gives the same file, but holds two more copies of the image.
struct StillFile<'a> {
    size: (u32, u32),
    has_alpha: bool,
    /// The chunks of the image, each with its header and padding.
    chunks: &'a [u8],
}

impl<'a> StillFile<'a> {
    /// `None` if `file` is not a complete WebP file but a bare bitstream.
    fn parse(file: &'a [u8], size: (u32, u32)) -> Option<Self> {
        const ALPHA_FLAG: u8 = 0x10;
        let chunks = file.strip_prefix(b"RIFF")?.get(4..)?;
        let chunks = chunks.strip_prefix(b"WEBP")?;
        // The payload of the first chunk follows eight bytes of header.
        let (has_alpha, chunks) = match chunks.get(..4)? {
            b"VP8X" => (chunks.get(8)? & ALPHA_FLAG != 0, chunks.get(18..)?),
            // The flag follows a signature byte and 28 bits of size.
            b"VP8L" => (chunks.get(12)? & 0x10 != 0, chunks),
            _ => (false, chunks),
        };
        Some(StillFile {
            size,
            has_alpha,
            chunks,
        })
    }

    /// Writes the file with the metadata that is not empty, which is a colour
    /// profile, EXIF and XMP in this order.
    fn write_with(
        &self,
        metadata: &[([u8; 4], &Vec<u8>); 3],
        writer: &mut impl Write,
    ) -> Result<(), EncodingError> {
        let [(_, icc), (_, exif), (_, xmp)] = metadata;
        let mut flags = 0_u32;
        for (present, flag) in [
            (!icc.is_empty(), 0x20),
            (self.has_alpha, 0x10),
            (!exif.is_empty(), 0x08),
            (!xmp.is_empty(), 0x04),
        ] {
            if present {
                flags |= flag;
            }
        }

        let padded = |data: &[u8]| data.len() as u64 + data.len() as u64 % 2;
        let mut size = 4 + 18 + self.chunks.len() as u64;
        for (_, data) in metadata.iter().filter(|(_, data)| !data.is_empty()) {
            size += 8 + padded(data);
        }
        // The file, and so each chunk, has to fit 32 bits with its header.
        let size = u32::try_from(size + 8)
            .map_err(|_| MuxError::InvalidArgument)?
            .wrapping_sub(8);

        let mut header = Vec::with_capacity(30);
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&size.to_le_bytes());
        header.extend_from_slice(b"WEBPVP8X");
        header.extend_from_slice(&10_u32.to_le_bytes());
        header.extend_from_slice(&flags.to_le_bytes());
        header.extend_from_slice(&(self.size.0 - 1).to_le_bytes()[..3]);
        header.extend_from_slice(&(self.size.1 - 1).to_le_bytes()[..3]);
        writer.write_all(&header)?;

        let write_chunk = |writer: &mut dyn Write, (fourcc, data): &([u8; 4], &Vec<u8>)| {
            if data.is_empty() {
                return Ok(());
            }
            writer.write_all(fourcc)?;
            writer.write_all(&(data.len() as u32).to_le_bytes())?;
            writer.write_all(data)?;
            writer.write_all(&[0][..data.len() % 2])
        };
        write_chunk(writer, &metadata[0])?;
        writer.write_all(self.chunks)?;
        write_chunk(writer, &metadata[1])?;
        write_chunk(writer, &metadata[2])?;
        Ok(())
    }
}

/// What [`WebPEncoder`] was last told to use.
enum Settings {
    Params(EncoderParams),
    Config(Config),
}

/// WebP Encoder.
pub struct WebPEncoder<W> {
    writer: W,
    icc_profile: Vec<u8>,
    exif_metadata: Vec<u8>,
    xmp_metadata: Vec<u8>,
    settings: Settings,
}

impl<W: Write> WebPEncoder<W> {
    /// Create a new encoder that writes its output to `w`.
    pub fn new(w: W) -> Self {
        Self {
            writer: w,
            icc_profile: Vec::new(),
            exif_metadata: Vec::new(),
            xmp_metadata: Vec::new(),
            settings: Settings::Params(EncoderParams::default()),
        }
    }

    /// Set the ICC profile to use for the image.
    pub fn set_icc_profile(&mut self, icc_profile: Vec<u8>) {
        self.icc_profile = icc_profile;
    }

    /// Set the EXIF metadata to use for the image.
    pub fn set_exif_metadata(&mut self, exif_metadata: Vec<u8>) {
        self.exif_metadata = exif_metadata;
    }

    /// Set the XMP metadata to use for the image.
    pub fn set_xmp_metadata(&mut self, xmp_metadata: Vec<u8>) {
        self.xmp_metadata = xmp_metadata;
    }

    /// Set the `EncoderParams` to use, in place of any configuration.
    ///
    /// Lossy parameters stand for an [`EncoderConfig`](crate::EncoderConfig)
    /// with `lossy_quality` as its `quality` and defaults for the rest. In
    /// earlier versions they selected a simpler encoder, whose files differ.
    pub fn set_params(&mut self, params: EncoderParams) {
        self.settings = Settings::Params(params);
    }

    /// Set the configuration to use, in place of any `EncoderParams`. The
    /// file is then the one libwebp writes with the same settings.
    pub fn set_config(&mut self, config: Config) {
        self.settings = Settings::Config(config);
    }

    /// Encode image data with the indicated color type.
    ///
    /// The file uses the extended format only when it has metadata, or is
    /// lossy with transparency.
    ///
    /// # Panics
    ///
    /// Panics if the image data is not of the indicated dimensions.
    pub fn encode(
        mut self,
        data: &[u8],
        width: u32,
        height: u32,
        color: ColorType,
    ) -> Result<(), EncodingError> {
        assert_eq!(
            color.data_len(width, height),
            data.len() as u64,
            "width/height doesn't match data length of {} for the color type {:?}",
            data.len(),
            color
        );

        let image = match self.settings {
            Settings::Params(params) => encode_with_params(params, data, width, height, color)?,
            Settings::Config(config) => encode_with_config(&config, data, width, height, color)?,
        };
        let metadata = [
            (*b"ICCP", &self.icc_profile),
            (*b"EXIF", &self.exif_metadata),
            (*b"XMP ", &self.xmp_metadata),
        ];
        let has_metadata = metadata.iter().any(|(_, data)| !data.is_empty());
        if let Some(still) = StillFile::parse(&image, (width, height)) {
            if has_metadata {
                still.write_with(&metadata, &mut self.writer)?;
            } else {
                self.writer.write_all(&image)?;
            }
            return Ok(());
        }
        let mut mux = Mux::new();
        mux.set_image(&image[..])?;
        for (fourcc, metadata) in metadata {
            if !metadata.is_empty() {
                mux.set_chunk(fourcc, &metadata[..])?;
            }
        }
        self.writer.write_all(&mux.assemble()?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rand::RngCore;

    use libwebp_oracle::Source;
    use libwebp_oracle::mux::{self as oracle, Parts};

    use super::*;
    use crate::enc::ConfigField;
    use crate::enc::test_util::{Alpha, rgb, rgba, to_libwebp};

    const SIZE: (u32, u32) = (64, 48);

    fn encode(
        data: &[u8],
        color: ColorType,
        set_up: impl FnOnce(&mut WebPEncoder<&mut Vec<u8>>),
    ) -> Result<Vec<u8>, EncodingError> {
        let mut file = Vec::new();
        let mut encoder = WebPEncoder::new(&mut file);
        set_up(&mut encoder);
        encoder.encode(data, SIZE.0, SIZE.1, color)?;
        Ok(file)
    }

    fn libwebp(config: &Config, source: Source<'_>) -> Vec<u8> {
        libwebp_oracle::encode(&to_libwebp(config), SIZE.0, SIZE.1, source).unwrap()
    }

    /// Lossy, with alpha that needs no lossless encoder.
    fn lossy(quality: f32) -> Config {
        Config {
            quality,
            alpha_compression: false,
            ..Config::default()
        }
    }

    #[test]
    fn a_configuration_gives_the_file_of_libwebp() {
        let config = lossy(60.0);
        let ours = |data: &[u8], color| {
            encode(data, color, |encoder| encoder.set_config(config.clone())).unwrap()
        };
        let rgb = rgb(SIZE);
        let expected = libwebp(&config, Source::Rgb(&rgb));
        assert!(ours(&rgb, ColorType::Rgb8) == expected);

        let rgba = rgba(SIZE, Alpha::Holes);
        let expected = libwebp(&config, Source::Rgba(&rgba));
        assert!(ours(&rgba, ColorType::Rgba8) == expected);

        let grey: Vec<u8> = rgb.chunks_exact(3).map(|p| p[1]).collect();
        let expanded: Vec<u8> = grey.iter().flat_map(|&p| [p; 3]).collect();
        let expected = libwebp(&config, Source::Rgb(&expanded));
        assert!(ours(&grey, ColorType::L8) == expected);

        let grey: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[1], p[3]]).collect();
        let expanded = grey.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]);
        let expanded: Vec<u8> = expanded.collect();
        let expected = libwebp(&config, Source::Rgba(&expanded));
        assert!(ours(&grey, ColorType::La8) == expected);
    }

    #[test]
    fn default_and_lossless_configurations_give_the_file_of_libwebp() {
        let lossless = Config {
            lossless: true,
            ..Config::default()
        };
        let rgba = rgba(SIZE, Alpha::Holes);
        for config in [Config::default(), lossless] {
            let expected = libwebp(&config, Source::Rgba(&rgba));
            let ours = encode(&rgba, ColorType::Rgba8, |e| e.set_config(config)).unwrap();
            assert!(ours == expected);
        }
    }

    #[test]
    fn conversion_settings_apply() {
        let rgb = rgb(SIZE);
        let argb = rgb.chunks_exact(3);
        let argb = argb.map(|p| u32::from_be_bytes([255, p[0], p[1], p[2]]));
        let argb: Vec<u32> = argb.collect();
        let edits: [fn(&mut Config); 4] = [
            |c| c.use_sharp_yuv = true,
            |c| c.preprocessing = 2,
            |c| c.preprocessing = 4,
            |c| c.preprocessing = 1,
        ];
        for (index, edit) in edits.iter().enumerate() {
            let mut config = Config::default();
            edit(&mut config);
            let theirs = oracle::encode_argb(&to_libwebp(&config), SIZE.0, SIZE.1, &argb);
            let ours = encode(&rgb, ColorType::Rgb8, |encoder| encoder.set_config(config));
            assert!(ours.unwrap() == theirs.unwrap(), "edit {index}");
        }
    }

    #[test]
    fn metadata_is_laid_out_as_libwebp_does() {
        let (icc, exif, xmp) = (&b"profile"[..], &b"exif"[..], &b"xmp data!"[..]);
        let lossless = Config {
            lossless: true,
            ..Config::default()
        };
        for alpha in [Alpha::Opaque, Alpha::Holes] {
            let data = rgba(SIZE, alpha);
            for config in [lossy(75.0), lossless.clone()] {
                // Each of the three alone, and all of them.
                for present in [1, 2, 4, 7] {
                    let part = |bit: u8, data: &[u8]| {
                        let data = if present & bit != 0 { data } else { &[] };
                        data.to_vec()
                    };
                    let (icc, exif, xmp) = (part(1, icc), part(2, exif), part(4, xmp));
                    let ours = encode(&data, ColorType::Rgba8, |encoder| {
                        encoder.set_config(config.clone());
                        encoder.set_xmp_metadata(xmp.clone());
                        encoder.set_exif_metadata(exif.clone());
                        encoder.set_icc_profile(icc.clone());
                    });
                    let mut chunks = vec![(*b"ICCP", icc), (*b"EXIF", exif), (*b"XMP ", xmp)];
                    chunks.retain(|(_, data)| !data.is_empty());
                    let theirs = oracle::assemble(&Parts {
                        image: Some(libwebp(&config, Source::Rgba(&data))),
                        chunks,
                        ..Parts::default()
                    });
                    let lossless = config.lossless;
                    assert!(
                        ours.unwrap() == theirs.unwrap(),
                        "{alpha:?}, lossless {lossless}, {present}"
                    );
                }
            }
        }
    }

    #[test]
    fn lossy_params_stand_for_a_configuration() {
        let params = EncoderParams {
            use_lossy: true,
            lossy_quality: 80,
            ..EncoderParams::default()
        };
        let data = rgb(SIZE);
        let config = Config {
            quality: 80.0,
            ..Config::default()
        };
        let ours = encode(&data, ColorType::Rgb8, |e| e.set_params(params.clone()));
        assert!(ours.unwrap() == libwebp(&config, Source::Rgb(&data)));

        // Transparency survives.
        let data = rgba(SIZE, Alpha::Holes);
        let ours = encode(&data, ColorType::Rgba8, |e| e.set_params(params)).unwrap();
        let decoded = libwebp_oracle::decode_rgba(&ours).unwrap().data;
        let alpha = |data: &[u8]| data.iter().skip(3).step_by(4).copied().collect::<Vec<_>>();
        assert_eq!(alpha(&decoded), alpha(&data));
    }

    #[test]
    fn errors_are_typed() {
        let data = rgb(SIZE);
        let bad = |config: Config| encode(&data, ColorType::Rgb8, |e| e.set_config(config));
        let config = Config {
            segments: 0,
            ..Config::default()
        };
        assert!(matches!(
            bad(config),
            Err(EncodingError::InvalidConfig(error)) if error.field() == ConfigField::Segments
        ));
        let params = EncoderParams {
            use_lossy: true,
            lossy_quality: 101,
            ..EncoderParams::default()
        };
        assert!(matches!(
            encode(&data, ColorType::Rgb8, |e| e.set_params(params)),
            Err(EncodingError::InvalidConfig(error)) if error.field() == ConfigField::Quality
        ));
        for (width, height) in [(16384, 1), (0, 0)] {
            let mut encoder = WebPEncoder::new(Vec::new());
            encoder.set_config(Config::default());
            let data = vec![0; (width * height) as usize];
            let result = encoder.encode(&data, width, height, ColorType::L8);
            assert!(matches!(result, Err(EncodingError::InvalidDimensions)));
        }
    }

    #[test]
    fn write_webp() {
        let mut img = vec![0; 256 * 256 * 4];
        rand::thread_rng().fill_bytes(&mut img);

        let mut output = Vec::new();
        WebPEncoder::new(&mut output)
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();
        let mut img2 = vec![0; 256 * 256 * 4];
        decoder.read_image(&mut img2).unwrap();
        assert_eq!(img, img2);
    }

    #[test]
    fn write_webp_exif() {
        let mut img = vec![0; 256 * 256 * 3];
        rand::thread_rng().fill_bytes(&mut img);

        let mut exif = vec![0; 10];
        rand::thread_rng().fill_bytes(&mut exif);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_exif_metadata(exif.clone());
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgb8)
            .unwrap();

        let mut decoder = crate::WebPDecoder::new(std::io::Cursor::new(output)).unwrap();

        let mut img2 = vec![0; 256 * 256 * 3];
        decoder.read_image(&mut img2).unwrap();
        assert_eq!(img, img2);

        let exif2 = decoder.exif_metadata().unwrap();
        assert_eq!(Some(exif), exif2);
    }

    #[test]
    fn roundtrip_libwebp() {
        roundtrip_libwebp_params(EncoderParams::default());
        roundtrip_libwebp_params(EncoderParams {
            use_predictor_transform: false,
            ..Default::default()
        });
    }

    fn roundtrip_libwebp_params(params: EncoderParams) {
        println!("Testing {params:?}");

        let mut img = vec![0; 256 * 256 * 4];
        rand::thread_rng().fill_bytes(&mut img);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder
            .encode(&img[..256 * 256 * 3], 256, 256, crate::ColorType::Rgb8)
            .unwrap();
        let decoded = libwebp_oracle::decode_rgba(&output).unwrap().data;
        let rgb: Vec<u8> = decoded
            .chunks_exact(4)
            .flat_map(|px| &px[..3])
            .copied()
            .collect();
        assert_eq!(img[..256 * 256 * 3], *rgb);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = libwebp_oracle::decode_rgba(&output).unwrap().data;
        assert_eq!(img, decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder.set_icc_profile(vec![0; 10]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = libwebp_oracle::decode_rgba(&output).unwrap().data;
        assert_eq!(img, decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params.clone());
        encoder.set_exif_metadata(vec![0; 10]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = libwebp_oracle::decode_rgba(&output).unwrap().data;
        assert_eq!(img, decoded);

        let mut output = Vec::new();
        let mut encoder = WebPEncoder::new(&mut output);
        encoder.set_params(params);
        encoder.set_xmp_metadata(vec![0; 7]);
        encoder.set_icc_profile(vec![0; 8]);
        encoder.set_icc_profile(vec![0; 9]);
        encoder
            .encode(&img, 256, 256, crate::ColorType::Rgba8)
            .unwrap();
        let decoded = libwebp_oracle::decode_rgba(&output).unwrap().data;
        assert_eq!(img, decoded);
    }
}
