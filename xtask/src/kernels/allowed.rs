/// A function of an older instruction set for what is left at the end of a row, or
/// for a first row.
const REST: &str = "the rest of a row, or a first row";
/// Work for which the older set is as good, once per picture, tile or row.
const ONCE: &str = "called once for many pixels, and not a loop over them";

/// What WebAssembly does with 64-bit integers.
const MOVES: &str = "WebAssembly moves rows of eight bytes as an `i64`";

#[rustfmt::skip]
const ALLOWED: &[Allowed] = &[
    allowed("anim::avx2::blend_row", "anim::sse2::KERNELS", REST),
    allowed("anim::avx2::rgb_to_rgba", "anim::portable::rgb_to_rgba", REST),
    allowed("anim::avx2::rgb_to_rgba", "anim::sse41::KERNELS", REST),
    allowed("anim::avx2::rgba_to_rgb", "anim::portable::rgba_to_rgb", REST),
    allowed("anim::avx2::rgba_to_rgb", "anim::sse41::KERNELS", REST),
    allowed("anim::sse41::rgb_to_rgba", "anim::portable::rgb_to_rgba", REST),
    allowed("anim::sse41::rgba_to_rgb", "anim::portable::rgba_to_rgb", REST),
    allowed("dec::yuv::sse41::sample_bgr", "dec::yuv::portable::sample_row", REST),
    allowed("dec::yuv::sse41::sample_rgb", "dec::yuv::portable::sample_row", REST),
    allowed("dec::yuv::sse41::upsample_bgr", "dec::yuv::sse2::convert_rest", REST),
    allowed("dec::yuv::sse41::upsample_rgb", "dec::yuv::sse2::convert_rest", REST),
    allowed("lossless::avx2::look_up_rgb", "lossless::sse41::look_up_rgb", REST),
    allowed("lossless::avx2::look_up_rgba", "lossless::sse41::look_up_rgba", REST),
    allowed("lossless::sse41::look_up_rgb", "lossless::portable::look_up_rgb", REST),
    allowed("lossless::avx2::look_up_rgb", "lossless::portable::look_up_rgb",
        "for more colours than table lookups are faster for"),
    allowed("lossless_enc::avx2::bundle_color_map_avx2",
        "lossless_enc::sse2::bundle_color_map_sse2", REST),
    allowed("lossless_enc::avx2::collect_color_blue_avx2",
        "lossless_enc::sse41::collect_color_blue_sse41", REST),
    allowed("lossless_enc::avx2::collect_color_red_avx2",
        "lossless_enc::sse41::collect_color_red_sse41", REST),
    allowed("lossless_enc::avx2::predictor_sub_avx2",
        "lossless_enc::sse2::predictor_sub_sse2", REST),
    allowed("lossless_enc::avx512::bundle_color_map_avx512",
        "lossless_enc::avx2::bundle_color_map_avx2", REST),
    allowed("picture::alpha::avx2::mult_argb_row", "picture::alpha::portable::mult_argb_row", REST),
    allowed("picture::filters::avx512::vertical_unfilter", "picture::filters::avx2::KERNELS", REST),
    allowed("picture::sharpyuv::avx2::filter_row_16", "picture::sharpyuv::portable::filter_row", REST),
    allowed("picture::sharpyuv::avx2::filter_row_16", "picture::sharpyuv::sse2::filter_row_16", REST),
    allowed("picture::sharpyuv::avx2::filter_row_32", "picture::sharpyuv::portable::filter_row", REST),
    allowed("picture::sharpyuv::avx2::filter_row_32", "picture::sharpyuv::sse2::filter_row_32", REST),
    allowed("picture::yuv::alpha_x86::accumulate_rgba_sse41",
        "picture::yuv::portable::accumulate_rgba", REST),
    allowed("picture::yuv::rows_avx512::convert_rows", "picture::yuv::rows_avx2::convert_rows", REST),
    allowed("picture::yuv::sse41::argb_to_uv", "picture::yuv::portable::argb_to_uv", REST),
    allowed("picture::yuv::sse41::rgba32_to_uv", "picture::yuv::portable::rgba32_to_uv", REST),

    allowed("enc::sse41::collect_histogram", "enc::sse2::histogram", ONCE),
    allowed("picture::sharpyuv::avx2::gray", "<[usize; 3]>::try_map", ONCE),
    allowed("picture::sharpyuv::avx2::subtract_gray", "<[usize; 3]>::try_map", ONCE),
    allowed("picture::yuv::alpha_x86::accumulate_rgba_sse41", "<[&[u8]; 2]>::map", ONCE),

    allowed("picture::yuv::alpha_x86::accumulate_rgba_sse41",
        "picture::yuv::alpha_x86::linear_sums",
        "SSE2 has all it uses, and it is 16 pixels of two rows a call"),
    allowed("dec::blocks::sse41::KERNELS::add_luma", "",
        "its set is that of the other kernels for macroblocks; SSE2 has all it uses"),
    allowed("dec::sse2::dc8uv_no_top_left", "", MOVES),
    allowed("dec::sse2::ve8uv", "", MOVES),
];
