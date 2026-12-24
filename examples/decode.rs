//! Decodes a WebP file from standard input to a PAM image on standard output.
//!
//! `cargo run --release --example decode < photo.webp > photo.pam`

use std::error::Error;
use std::io::{self, Read, Write};

use webp_turbo::DecodeLimits;

fn main() -> Result<(), Box<dyn Error>> {
    let mut file = Vec::new();
    io::stdin().lock().read_to_end(&mut file)?;

    let image = webp_turbo::decode(&file, DecodeLimits::default())?;

    let mut out = io::stdout().lock();
    write!(
        out,
        "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
        image.width, image.height
    )?;
    out.write_all(&image.pixels)?;
    Ok(())
}
