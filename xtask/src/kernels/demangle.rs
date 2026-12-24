//! Paths out of Rust's symbols.
//!
//! Written from the grammar in RFC 2603. It reads the paths and types that the
//! names of functions have, and leaves out what tells apart things of the same
//! name: hashes of crates, lifetimes and the numbers of `impl` blocks.

/// The path a symbol stands for, or `None` if it is not a Rust symbol.
pub fn path(symbol: &str) -> Option<String> {
    let text = symbol.strip_prefix("_R")?;
    let mut reader = Reader {
        text: text.as_bytes(),
        at: 0,
        depth: 0,
    };
    reader.path()
}

struct Reader<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

impl Reader<'_> {
    fn next(&mut self) -> Option<u8> {
        let byte = *self.text.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    fn take(&mut self, byte: u8) -> bool {
        let found = self.text.get(self.at) == Some(&byte);
        self.at += usize::from(found);
        found
    }

    /// A number in base 62, which ends in an underscore.
    fn number(&mut self) -> Option<usize> {
        let mut value = 0usize;
        if self.take(b'_') {
            return Some(0);
        }
        loop {
            let digit = match self.next()? {
                b'_' => return value.checked_add(1),
                c @ b'0'..=b'9' => c - b'0',
                c @ b'a'..=b'z' => c - b'a' + 10,
                c @ b'A'..=b'Z' => c - b'A' + 36,
                _ => return None,
            };
            value = value.checked_mul(62)?.checked_add(usize::from(digit))?;
        }
    }

    fn disambiguator(&mut self) -> Option<usize> {
        if self.take(b's') {
            self.number()?.checked_add(1)
        } else {
            Some(0)
        }
    }

    /// A name, and which of several of that name it is.
    fn identifier(&mut self) -> Option<(String, usize)> {
        let which = self.disambiguator()?;
        self.take(b'u');
        let mut length = 0usize;
        while let Some(digit @ b'0'..=b'9') = self.text.get(self.at) {
            length = length
                .checked_mul(10)?
                .checked_add(usize::from(digit - b'0'))?;
            self.at += 1;
            if length == 0 {
                break;
            }
        }
        self.take(b'_');
        let name = self.text.get(self.at..self.at.checked_add(length)?)?;
        self.at += length;
        Some((String::from_utf8_lossy(name).into_owned(), which))
    }

    /// Reads something that was there before, at the place that comes next.
    fn back<T>(&mut self, read: fn(&mut Self) -> Option<T>) -> Option<T> {
        let place = self.number()?;
        self.depth += 1;
        if self.depth > 100 || place >= self.at {
            return None;
        }
        let after = std::mem::replace(&mut self.at, place);
        let value = read(self);
        self.at = after;
        self.depth -= 1;
        value
    }

    fn path(&mut self) -> Option<String> {
        Some(match self.next()? {
            b'C' => self.identifier()?.0,
            b'N' => {
                let space = self.next()?;
                let parent = self.path()?;
                let (name, which) = self.identifier()?;
                match space {
                    b'C' => format!("{parent}::{{closure#{which}}}"),
                    b'S' => format!("{parent}::{{shim:{name}#{which}}}"),
                    _ if name.is_empty() => parent,
                    _ => format!("{parent}::{name}"),
                }
            }
            b'M' => {
                self.disambiguator()?;
                self.path()?;
                format!("<{}>", self.kind()?)
            }
            b'X' => {
                self.disambiguator()?;
                self.path()?;
                format!("<{} as {}>", self.kind()?, self.path()?)
            }
            b'Y' => format!("<{} as {}>", self.kind()?, self.path()?),
            b'I' => {
                let path = self.path()?;
                format!("{path}::<{}>", self.list(Self::argument)?)
            }
            b'B' => self.back(Self::path)?,
            _ => return None,
        })
    }

    /// Things up to an `E`.
    fn list(&mut self, read: fn(&mut Self) -> Option<String>) -> Option<String> {
        let mut all = Vec::new();
        while !self.take(b'E') {
            all.push(read(self)?);
        }
        Some(all.join(", "))
    }

    fn argument(&mut self) -> Option<String> {
        if self.take(b'L') {
            self.number()?;
            Some("'_".into())
        } else if self.take(b'K') {
            self.constant()
        } else {
            self.kind()
        }
    }

    fn constant(&mut self) -> Option<String> {
        match self.next()? {
            b'B' => self.back(Self::constant),
            b'p' => Some("_".into()),
            // A number or `bool`, in hexadecimal.
            b'a'..=b'z' => {
                let sign = if self.take(b'n') { "-" } else { "" };
                let mut digits = String::new();
                loop {
                    match self.next()? {
                        b'_' => break,
                        digit => digits.push(char::from(digit)),
                    }
                }
                let value = u128::from_str_radix(&digits, 16).unwrap_or(0);
                Some(format!("{sign}{value}"))
            }
            _ => None,
        }
    }

    /// A type.
    fn kind(&mut self) -> Option<String> {
        let start = self.at;
        Some(match self.next()? {
            b'a' => "i8".into(),
            b'b' => "bool".into(),
            b'c' => "char".into(),
            b'd' => "f64".into(),
            b'e' => "str".into(),
            b'f' => "f32".into(),
            b'h' => "u8".into(),
            b'i' => "isize".into(),
            b'j' => "usize".into(),
            b'l' => "i32".into(),
            b'm' => "u32".into(),
            b'n' => "i128".into(),
            b'o' => "u128".into(),
            b'p' => "_".into(),
            b's' => "i16".into(),
            b't' => "u16".into(),
            b'u' => "()".into(),
            b'v' => "...".into(),
            b'x' => "i64".into(),
            b'y' => "u64".into(),
            b'z' => "!".into(),
            b'A' => format!("[{}; {}]", self.kind()?, self.constant()?),
            b'S' => format!("[{}]", self.kind()?),
            b'T' => format!("({})", self.list(Self::kind)?),
            reference @ (b'R' | b'Q') => {
                if self.take(b'L') {
                    self.number()?;
                }
                let mutable = if reference == b'Q' { "mut " } else { "" };
                format!("&{mutable}{}", self.kind()?)
            }
            b'P' => format!("*const {}", self.kind()?),
            b'O' => format!("*mut {}", self.kind()?),
            b'F' => self.function()?,
            b'D' => self.dynamic()?,
            b'B' => self.back(Self::kind)?,
            _ => {
                self.at = start;
                self.path()?
            }
        })
    }

    fn binder(&mut self) -> Option<()> {
        if self.take(b'G') {
            self.number()?;
        }
        Some(())
    }

    fn function(&mut self) -> Option<String> {
        self.binder()?;
        self.take(b'U');
        if self.take(b'K') && !self.take(b'C') {
            self.identifier()?;
        }
        let arguments = self.list(Self::kind)?;
        Some(format!("fn({arguments}) -> {}", self.kind()?))
    }

    fn dynamic(&mut self) -> Option<String> {
        self.binder()?;
        let bounds = self.list(|reader| {
            let path = reader.path()?;
            while reader.take(b'p') {
                reader.identifier()?;
                reader.argument()?;
            }
            Some(path)
        })?;
        if self.take(b'L') {
            self.number()?;
        }
        Some(format!("dyn {bounds}"))
    }
}
