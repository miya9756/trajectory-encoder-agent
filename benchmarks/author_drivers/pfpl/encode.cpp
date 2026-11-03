// Binary-I/O adapter by trajectory-encoder-agent contributors (2026).
// Included author source retains its complete BSD-3-Clause notice unchanged.
#define main pfpl_original_compressor_main
#include "source/src/f32_abs_comp_cpu.cpp"
#undef main
extern "C" int pfpl_encode_once(const unsigned char* input, int size, unsigned char* output, float tolerance) {
  int output_size = 0;
  h_encode(input, size, output, output_size, tolerance, std::numeric_limits<float>::infinity());
  return output_size;
}
