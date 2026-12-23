//! Decoder kernels for lossy images: the inverse transforms, intra prediction,
//! the loop filters, chroma upsampling and YUV to RGB conversion. Ported from
//! libwebp's `src/dsp/dec*.c`, `upsampling*.c` and `yuv*.c`.
