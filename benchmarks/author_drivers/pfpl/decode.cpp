// Binary-I/O adapter by trajectory-encoder-agent contributors (2026).
// Included author source retains its complete BSD-3-Clause notice unchanged.
#define main pfpl_original_decompressor_main
#include "source/src/f32_abs_decomp_cpu.cpp"
#undef main
extern "C" int pfpl_decode_once(const unsigned char* input, unsigned char* output) {
  int output_size = 0;
  h_decode(input, output, output_size);
  return output_size;
}
