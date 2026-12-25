//! Which vector instruction sets the running CPU has.
//!
//! Detected once. `WEBP_TURBO_CPU` caps the answer for testing: `portable`
//! turns every vector path off; `sse2`, `sse41`, `avx2` and `avx512` on x86,
//! `neon` and `dotprod` on AArch64, and `simd128` on WebAssembly, allow nothing
//! newer than the one named. A name from another architecture turns every vector
//! path off, and any other value caps nothing. It is read once, with the first
//! detection.
//!
//! WebAssembly has no way to ask what the engine can do: a module with an
//! instruction the engine lacks does not load. Its vector kernels are therefore in
//! the build or not, as `-C target-feature=+simd128` says, and are used whenever
//! they are there and the cap allows them.

use std::sync::OnceLock;

/// The instruction sets a kernel may use. A field is true only when the CPU
/// has the instructions and the cap allows them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CpuFeatures {
    /// x86 SSE2.
    pub(crate) sse2: bool,
    /// x86 SSE4.1. Implies `sse2`.
    pub(crate) sse41: bool,
    /// x86 POPCNT, which most processors with SSE4.1 have. Implies `sse41`.
    pub(crate) popcnt: bool,
    /// x86 AVX2 and POPCNT, which every processor with AVX2 has. Implies `popcnt`.
    pub(crate) avx2: bool,
    /// x86 AVX-512 with the F, BW, DQ and VL extensions, which is what a
    /// kernel working on bytes and words needs. Implies `avx2`.
    pub(crate) avx512: bool,
    /// AArch64 NEON.
    pub(crate) neon: bool,
    /// The AArch64 dot product extension. Implies `neon`.
    pub(crate) dotprod: bool,
    /// The 128-bit vectors of WebAssembly, if the crate is built for them.
    pub(crate) simd128: bool,
}

/// Whether the compiler has vector instructions for plain Rust. Where it does
/// not, a portable kernel that does the same for every pixel loses to one that
/// takes each pixel's shortest way.
pub(crate) const VECTORS: bool = cfg!(any(
    target_feature = "sse2",
    target_feature = "neon",
    target_feature = "simd128",
    target_feature = "altivec",
    target_feature = "vector",
    target_feature = "lsx",
    target_feature = "msa",
    target_feature = "v",
));

/// The newest instruction set `WEBP_TURBO_CPU` allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Cap {
    Portable,
    Sse2,
    Sse41,
    Avx2,
    Avx512,
    Neon,
    Dotprod,
    Simd128,
    Native,
}

impl Cap {
    fn parse(value: &str) -> Cap {
        match value {
            "portable" => Cap::Portable,
            "sse2" => Cap::Sse2,
            "sse41" => Cap::Sse41,
            "avx2" => Cap::Avx2,
            "avx512" => Cap::Avx512,
            "neon" => Cap::Neon,
            "dotprod" => Cap::Dotprod,
            "simd128" => Cap::Simd128,
            _ => Cap::Native,
        }
    }
}

impl CpuFeatures {
    /// What the CPU has, with no cap applied.
    fn detect() -> CpuFeatures {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let sse2 = std::arch::is_x86_feature_detected!("sse2");
            let sse41 = sse2 && std::arch::is_x86_feature_detected!("sse4.1");
            let popcnt = sse41 && std::arch::is_x86_feature_detected!("popcnt");
            let avx2 = popcnt && std::arch::is_x86_feature_detected!("avx2");
            let avx512 = avx2
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl");
            CpuFeatures {
                sse2,
                sse41,
                popcnt,
                avx2,
                avx512,
                ..CpuFeatures::default()
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let neon = std::arch::is_aarch64_feature_detected!("neon");
            CpuFeatures {
                neon,
                dotprod: neon && std::arch::is_aarch64_feature_detected!("dotprod"),
                ..CpuFeatures::default()
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            CpuFeatures {
                simd128: cfg!(target_feature = "simd128"),
                ..CpuFeatures::default()
            }
        }
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32"
        )))]
        {
            CpuFeatures::default()
        }
    }

    fn capped(self, cap: Cap) -> CpuFeatures {
        // Each architecture has its own ladder; `Native` tops them all.
        let within = |level: Cap, top: Cap| cap == Cap::Native || (level..=top).contains(&cap);
        let x86 = |level: Cap| within(level, Cap::Avx512);
        let arm = |level: Cap| within(level, Cap::Dotprod);
        CpuFeatures {
            sse2: self.sse2 && x86(Cap::Sse2),
            sse41: self.sse41 && x86(Cap::Sse41),
            popcnt: self.popcnt && x86(Cap::Sse41),
            avx2: self.avx2 && x86(Cap::Avx2),
            avx512: self.avx512 && x86(Cap::Avx512),
            neon: self.neon && arm(Cap::Neon),
            dotprod: self.dotprod && arm(Cap::Dotprod),
            simd128: self.simd128 && within(Cap::Simd128, Cap::Simd128),
        }
    }

    /// The newest of them, by the name that `WEBP_TURBO_CPU` has for it.
    fn level(self) -> &'static str {
        let names = [
            (self.avx512, "avx512"),
            (self.avx2, "avx2"),
            (self.sse41, "sse41"),
            (self.sse2, "sse2"),
            (self.dotprod, "dotprod"),
            (self.neon, "neon"),
            (self.simd128, "simd128"),
        ];
        let newest = names.iter().find(|(is_there, _)| *is_there);
        newest.map_or("portable", |&(_, name)| name)
    }
}

/// The newest vector instructions that this crate uses in this process, for a log
/// or a bug report: `avx512`, `avx2`, `sse41` or `sse2` on x86, `dotprod` or `neon`
/// on AArch64, `simd128` on WebAssembly, and `portable` for none.
///
/// It is for diagnosis only. Files and pixels are the same with each of them, and
/// a later version can have other names.
///
/// ```
/// println!("webp-turbo runs with {}", webp_turbo::cpu_level());
/// ```
#[must_use]
pub fn cpu_level() -> &'static str {
    features().level()
}

/// The instruction sets kernels may use in this process.
pub(crate) fn features() -> CpuFeatures {
    static FEATURES: OnceLock<CpuFeatures> = OnceLock::new();
    *FEATURES.get_or_init(|| {
        let cap = std::env::var("WEBP_TURBO_CPU").map_or(Cap::Native, |value| Cap::parse(&value));
        CpuFeatures::detect().capped(cap)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: CpuFeatures = CpuFeatures {
        sse2: true,
        sse41: true,
        popcnt: true,
        avx2: true,
        avx512: true,
        neon: true,
        dotprod: true,
        simd128: true,
    };

    #[test]
    fn a_cap_allows_nothing_newer_than_it_names() {
        assert_eq!(ALL.capped(Cap::Portable), CpuFeatures::default());
        assert_eq!(
            ALL.capped(Cap::Sse2),
            CpuFeatures {
                sse2: true,
                ..CpuFeatures::default()
            }
        );
        assert_eq!(
            ALL.capped(Cap::Sse41),
            CpuFeatures {
                sse2: true,
                sse41: true,
                popcnt: true,
                ..CpuFeatures::default()
            }
        );
        assert_eq!(
            ALL.capped(Cap::Avx2),
            CpuFeatures {
                avx512: false,
                neon: false,
                dotprod: false,
                simd128: false,
                ..ALL
            }
        );
        assert_eq!(
            ALL.capped(Cap::Neon),
            CpuFeatures {
                neon: true,
                ..CpuFeatures::default()
            }
        );
        assert_eq!(
            ALL.capped(Cap::Dotprod),
            CpuFeatures {
                neon: true,
                dotprod: true,
                ..CpuFeatures::default()
            }
        );
        assert_eq!(
            ALL.capped(Cap::Simd128),
            CpuFeatures {
                simd128: true,
                ..CpuFeatures::default()
            }
        );
        assert_eq!(ALL.capped(Cap::Native), ALL);
    }

    #[test]
    fn a_cap_enables_nothing_the_cpu_lacks() {
        let neon = CpuFeatures {
            neon: true,
            ..CpuFeatures::default()
        };
        assert_eq!(neon.capped(Cap::Dotprod), neon);
        let sse2 = CpuFeatures {
            sse2: true,
            ..CpuFeatures::default()
        };
        assert_eq!(sse2.capped(Cap::Avx512), sse2);
        assert_eq!(sse2.capped(Cap::Dotprod), CpuFeatures::default());
        assert_eq!(neon.capped(Cap::Avx512), CpuFeatures::default());
    }

    #[test]
    fn a_level_has_the_name_of_its_cap() {
        for name in [
            "portable", "sse2", "sse41", "avx2", "avx512", "neon", "dotprod", "simd128",
        ] {
            assert_eq!(ALL.capped(Cap::parse(name)).level(), name);
        }
    }

    #[test]
    fn an_unknown_cap_changes_nothing() {
        assert_eq!(Cap::parse("fastest"), Cap::Native);
        assert_eq!(Cap::parse("sse2"), Cap::Sse2);
        assert_eq!(Cap::parse("avx512"), Cap::Avx512);
        assert_eq!(Cap::parse("neon"), Cap::Neon);
        assert_eq!(Cap::parse("dotprod"), Cap::Dotprod);
        assert_eq!(Cap::parse("simd128"), Cap::Simd128);
    }
}
