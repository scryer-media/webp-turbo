//! Picture kernels shared by encoding and decoding: RGB to YUV conversion,
//! rescaling, alpha premultiplication and extraction, and the alpha plane's
//! prediction filters. Ported from libwebp's `src/dsp/yuv*.c` (the RGB to YUV
//! half), `rescaler*.c`, `alpha_processing*.c` and `filters*.c`.
