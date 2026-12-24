//! Writing WebP containers: the extended format's chunks and animation.
//! Ported from libwebp's `src/mux/`.
//!
//! [`Mux`] builds a file from an encoded image or a list of animation frames,
//! with optional metadata, and takes a file apart again. [`AnimEncoder`]
//! chooses what to encode for each picture of an animation and builds the
//! file from the results. [`api`] is what of this is public.

// `refine_rect` is used only by the tests.
#[allow(dead_code)]
mod anim;
mod edit;
// `MAX_LOOP_COUNT` is implied by the type of the loop count.
#[allow(dead_code)]
mod internal;
mod read;

#[cfg(test)]
mod anim_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use anim::AnimEncodeError;
#[cfg(any(test, fuzzing))]
pub(crate) use anim::{AnimEncoder, AnimEncoderOptions};
pub(crate) use edit::Mux;
pub(crate) use internal::{AnimParams, Blend, Dispose, Frame, MuxError};

pub mod api {
    //! WebP containers and animations.
    //!
    //! [`Mux`] builds a file from encoded images and metadata, and takes a
    //! file apart again. [`AnimEncoder`] encodes pictures into an animation,
    //! and chooses for each the smallest of several ways to store it.

    use std::fmt;

    use super::anim;
    pub use super::edit::Mux;
    pub use super::internal::{AnimParams, Blend, Dispose, Features, Frame, MuxError};
    use crate::enc::{self, Config, EncodeError, Picture};
    use crate::encoder::{ColorType, EncodingError, import};

    /// How an animation is encoded: libwebp's `WebPAnimEncoderOptions`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AnimEncoderOptions {
        /// Background colour and loop count. Default: white, forever.
        pub params: AnimParams,
        /// Try every way of storing each frame and keep the smallest. Slow,
        /// and makes the first frame the only key frame. Default: false.
        pub minimize_size: bool,
        /// The fewest frames from one key frame to the next. It is adjusted
        /// to lie below `kmax` and above half of it, and no more than 30
        /// below it.
        pub kmin: u32,
        /// The most frames from one key frame to the next. 0 makes the first
        /// frame the only key frame, and 1 makes every frame one. Playback
        /// can start or seek only at a key frame. Default: no limit.
        pub kmax: u32,
        /// Choose between lossy and lossless for each frame, whichever is
        /// smaller, instead of what its settings say. Default: false.
        pub allow_mixed: bool,
    }

    impl Default for AnimEncoderOptions {
        fn default() -> Self {
            let options = anim::AnimEncoderOptions::default();
            AnimEncoderOptions {
                params: options.params,
                minimize_size: options.minimize_size,
                kmin: options.kmin,
                kmax: options.kmax,
                allow_mixed: options.allow_mixed,
            }
        }
    }

    impl From<AnimEncoderOptions> for anim::AnimEncoderOptions {
        fn from(options: AnimEncoderOptions) -> Self {
            anim::AnimEncoderOptions {
                params: options.params,
                minimize_size: options.minimize_size,
                kmin: options.kmin,
                kmax: options.kmax,
                allow_mixed: options.allow_mixed,
            }
        }
    }

    /// Why an animation could not be encoded.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum AnimEncodeError {
        /// A picture could not be encoded.
        Encode(EncodingError),
        /// The container could not be written.
        Mux(MuxError),
        /// The canvas has a zero side, or an area of 2^32 pixels or more.
        BadCanvas,
        /// The pixels given are not as many as the canvas has.
        BadPicture,
        /// A timestamp is below the one before it, or 2^24 ms or more above
        /// it.
        BadTimestamp,
        /// No picture was added.
        NoFrames,
        /// The one frame of the animation could not be decoded again, to
        /// store it as a still image.
        Decode,
    }

    impl fmt::Display for AnimEncodeError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(match self {
                AnimEncodeError::Encode(error) => return error.fmt(f),
                AnimEncodeError::Mux(error) => return error.fmt(f),
                AnimEncodeError::BadCanvas => "the canvas is empty or too large",
                AnimEncodeError::BadPicture => "a picture is not the size of the canvas",
                AnimEncodeError::BadTimestamp => "a timestamp is out of order or too late",
                AnimEncodeError::NoFrames => "the animation has no pictures",
                AnimEncodeError::Decode => "the only frame could not be decoded again",
            })
        }
    }

    impl std::error::Error for AnimEncodeError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            match self {
                AnimEncodeError::Encode(error) => Some(error),
                AnimEncodeError::Mux(error) => Some(error),
                AnimEncodeError::BadCanvas
                | AnimEncodeError::BadPicture
                | AnimEncodeError::BadTimestamp
                | AnimEncodeError::NoFrames
                | AnimEncodeError::Decode => None,
            }
        }
    }

    impl From<EncodingError> for AnimEncodeError {
        fn from(error: EncodingError) -> Self {
            AnimEncodeError::Encode(error)
        }
    }

    impl From<MuxError> for AnimEncodeError {
        fn from(error: MuxError) -> Self {
            AnimEncodeError::Mux(error)
        }
    }

    impl From<anim::AnimEncodeError> for AnimEncodeError {
        fn from(error: anim::AnimEncodeError) -> Self {
            match error {
                anim::AnimEncodeError::Encode(error) => AnimEncodeError::Encode(error.into()),
                anim::AnimEncodeError::Mux(error) => AnimEncodeError::Mux(error),
                anim::AnimEncodeError::BadCanvas => AnimEncodeError::BadCanvas,
                anim::AnimEncodeError::BadPicture => AnimEncodeError::BadPicture,
                anim::AnimEncodeError::BadTimestamp => AnimEncodeError::BadTimestamp,
                anim::AnimEncodeError::NoFrames => AnimEncodeError::NoFrames,
                anim::AnimEncodeError::Decode => AnimEncodeError::Decode,
            }
        }
    }

    type StillEncoder = fn(&Config, &Picture) -> Result<Vec<u8>, EncodeError>;

    /// Encodes an animation from pictures the size of its canvas: libwebp's
    /// `WebPAnimEncoder`.
    ///
    /// ```
    /// use webp_turbo::mux::{AnimEncoder, AnimEncoderOptions};
    /// use webp_turbo::{ColorType, EncoderConfig};
    ///
    /// let config = EncoderConfig::default();
    /// let mut encoder = AnimEncoder::new(16, 16, AnimEncoderOptions::default())?;
    /// for (index, grey) in [0, 100, 200].into_iter().enumerate() {
    ///     let pixels = [grey; 16 * 16];
    ///     encoder.add(&pixels, ColorType::L8, index as u32 * 40, Some(&config))?;
    /// }
    /// encoder.end(120)?;
    /// let file = encoder.assemble()?;
    /// # assert!(file.starts_with(b"RIFF"));
    /// # Ok::<(), webp_turbo::mux::AnimEncodeError>(())
    /// ```
    pub struct AnimEncoder {
        encoder: anim::AnimEncoder<StillEncoder>,
        width: u32,
        height: u32,
    }

    impl fmt::Debug for AnimEncoder {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("AnimEncoder")
                .field("width", &self.width)
                .field("height", &self.height)
                .finish_non_exhaustive()
        }
    }

    impl AnimEncoder {
        /// Starts an animation on a canvas of this size.
        pub fn new(
            width: u32,
            height: u32,
            options: AnimEncoderOptions,
        ) -> Result<Self, AnimEncodeError> {
            let side = |side| usize::try_from(side).map_err(|_| AnimEncodeError::BadCanvas);
            let encoder = anim::AnimEncoder::new(
                side(width)?,
                side(height)?,
                options.into(),
                enc::encode as StillEncoder,
            )?;
            Ok(AnimEncoder {
                encoder,
                width,
                height,
            })
        }

        /// Adds a picture to be shown from `timestamp`, in milliseconds.
        /// `data` covers the whole canvas. Without a configuration the
        /// picture is encoded losslessly with default settings.
        ///
        /// A picture identical to the last one is shown for longer, and adds
        /// no frame.
        pub fn add(
            &mut self,
            data: &[u8],
            color: ColorType,
            timestamp: u32,
            config: Option<&Config>,
        ) -> Result<(), AnimEncodeError> {
            if let Some(config) = config {
                config.validate().map_err(EncodingError::from)?;
            }
            if color.data_len(self.width, self.height) != data.len() as u64 {
                return Err(AnimEncodeError::BadPicture);
            }
            let picture = import(data, self.width, self.height, color, true)?;
            Ok(self.encoder.add(&picture, timestamp, config)?)
        }

        /// Says when the last picture stops being shown. Without this it is
        /// shown for the average time of the others.
        pub fn end(&mut self, timestamp: u32) -> Result<(), AnimEncodeError> {
            Ok(self.encoder.end(timestamp)?)
        }

        /// Sets a metadata chunk, such as `ICCP`, `EXIF` or `XMP `, replacing
        /// the one it has.
        pub fn set_chunk(&mut self, fourcc: [u8; 4], data: Vec<u8>) -> Result<(), MuxError> {
            self.encoder.set_chunk(fourcc, data)
        }

        /// Reads a metadata chunk back.
        pub fn chunk(&self, fourcc: [u8; 4]) -> Result<&[u8], MuxError> {
            self.encoder.chunk(fourcc)
        }

        /// Removes a metadata chunk.
        pub fn delete_chunk(&mut self, fourcc: [u8; 4]) -> Result<(), MuxError> {
            self.encoder.delete_chunk(fourcc)
        }

        /// Writes the file. An animation that comes to one frame may be
        /// written as a still image.
        pub fn assemble(self) -> Result<Vec<u8>, AnimEncodeError> {
            Ok(self.encoder.assemble()?)
        }
    }

    #[cfg(test)]
    mod tests {
        use libwebp_oracle::mux::{self as oracle, AnimPicture};

        use super::*;
        use crate::enc::ConfigField;
        use crate::enc::test_util::to_libwebp;

        /// Bars that move with `step`, as RGBA.
        fn picture(step: u32) -> Vec<u8> {
            let pixels = (0..40).flat_map(|y| (0..48).map(move |x| (x, y)));
            pixels
                .flat_map(|(x, y)| {
                    let bar = (x + step * 6) / 10 % 2 == 0 && y > 8;
                    let grey = (x * 2 + y) as u8;
                    if bar {
                        [220, 40, 90, 255]
                    } else {
                        [grey, grey, 160, 255]
                    }
                })
                .collect()
        }

        #[test]
        fn a_public_animation_matches_libwebp() {
            let config = Config {
                quality: 60.0,
                ..Config::default()
            };
            let mut encoder = AnimEncoder::new(48, 40, AnimEncoderOptions::default()).unwrap();
            let mut argb = Vec::new();
            for step in 0..4 {
                let data = picture(step);
                encoder
                    .add(&data, ColorType::Rgba8, step * 50, Some(&config))
                    .unwrap();
                argb.push(
                    data.chunks_exact(4)
                        .map(|p| u32::from_be_bytes([p[3], p[0], p[1], p[2]]))
                        .collect::<Vec<_>>(),
                );
            }
            encoder.end(200).unwrap();
            encoder.set_chunk(*b"EXIF", b"meta".to_vec()).unwrap();
            assert_eq!(encoder.chunk(*b"EXIF"), Ok(&b"meta"[..]));
            let ours = encoder.assemble().unwrap();

            let frames: Vec<_> = argb
                .iter()
                .enumerate()
                .map(|(step, argb)| {
                    let config = Some(to_libwebp(&config));
                    (AnimPicture::Argb(argb), step as i32 * 50, config)
                })
                .collect();
            let chunks = [(*b"EXIF", &b"meta"[..])];
            let options = oracle::anim_options();
            let theirs = oracle::anim_encode(48, 40, &options, &frames, Some(200), &chunks);
            assert!(ours == theirs.unwrap());
        }

        #[test]
        fn bad_input_is_refused_by_type() {
            let options = AnimEncoderOptions::default();
            let error = AnimEncoder::new(0, 4, options).unwrap_err();
            assert!(matches!(error, AnimEncodeError::BadCanvas));

            let mut encoder = AnimEncoder::new(4, 4, options).unwrap();
            let error = encoder.add(&[0; 15], ColorType::L8, 0, None).unwrap_err();
            assert!(matches!(error, AnimEncodeError::BadPicture));
            let config = Config {
                method: 9,
                ..Config::default()
            };
            let error = encoder.add(&[0; 16], ColorType::L8, 0, Some(&config));
            assert!(matches!(
                error,
                Err(AnimEncodeError::Encode(EncodingError::InvalidConfig(error)))
                    if error.field() == ConfigField::Method
            ));

            let config = Config::default();
            encoder
                .add(&[0; 16], ColorType::L8, 100, Some(&config))
                .unwrap();
            let error = encoder.add(&[9; 16], ColorType::L8, 50, Some(&config));
            assert!(matches!(error, Err(AnimEncodeError::BadTimestamp)));

            let encoder = AnimEncoder::new(4, 4, options).unwrap();
            let error = encoder.assemble().unwrap_err();
            assert!(matches!(error, AnimEncodeError::NoFrames));
        }
    }
}
