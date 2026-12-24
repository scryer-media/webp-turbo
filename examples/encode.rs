//! Encodes RGBA pixels from standard input to a WebP file on standard output.
//!
//! `cargo run --release --example encode 640 480 75 < pixels.rgba > photo.webp`
//!
//! Without the quality, the file is lossless.

use std::error::Error;
use std::io::{self, Read, Write};

use webp_turbo::EncodeOptions;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (width, height, quality) = match &args[..] {
        [width, height] => (width, height, None),
        [width, height, quality] => (width, height, Some(quality)),
        _ => return Err("usage: encode WIDTH HEIGHT [QUALITY]".into()),
    };
    let options = match quality {
        Some(quality) => EncodeOptions::lossy(quality.parse()?),
        None => EncodeOptions::lossless(),
    };

    let mut pixels = Vec::new();
    io::stdin().lock().read_to_end(&mut pixels)?;

    let file = webp_turbo::encode_rgba8(&pixels, width.parse()?, height.parse()?, &options)?;
    io::stdout().lock().write_all(&file)?;
    Ok(())
}
