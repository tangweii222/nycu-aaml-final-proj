// Bit-exact tflite::GetReciprocal (gemmlowp one_over_one_plus_x_for_x_in_0_1)
// for x > 0, with an inline count-leading-zeros (libgcc's __clzsi2 reads a
// table, a D-cache miss after every NPU walk) and everything inlined.
// Verified on the host against tflite::GetReciprocal for every x in
// [1, 2^31 - 1] (x_integer_digits = 12).
#pragma once
#include <stdint.h>
namespace fast_recip {
inline int32_t Srdhm(int32_t a, int32_t b) {  // SaturatingRoundingDoublingHighMul
  if (a == b && a == INT32_MIN) return INT32_MAX;
  const int64_t ab = (int64_t)a * (int64_t)b;
  const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  return (int32_t)((ab + nudge) / (int64_t(1) << 31));
}
template <int K>
inline int32_t SatShl(int32_t v) {  // SaturatingRoundingMultiplyByPOT<K>, K > 0
  constexpr int32_t thr = (int32_t(1) << (31 - K)) - 1;
  if (v > thr) return INT32_MAX;
  if (v < -thr) return INT32_MIN;
  return (int32_t)((uint32_t)v << K);
}
inline int Clz32(uint32_t x) {  // x != 0
  int n = 0;
  if (!(x & 0xFFFF0000u)) { n += 16; x <<= 16; }
  if (!(x & 0xFF000000u)) { n += 8; x <<= 8; }
  if (!(x & 0xF0000000u)) { n += 4; x <<= 4; }
  if (!(x & 0xC0000000u)) { n += 2; x <<= 2; }
  if (!(x & 0x80000000u)) { n += 1; }
  return n;
}
inline int32_t GetReciprocal(int32_t x, int x_integer_digits, int* num_bits_over_unit) {
  const int h = Clz32((uint32_t)x);
  *num_bits_over_unit = x_integer_digits - h;
  const int32_t a = (int32_t)(((uint32_t)x << h) - (uint32_t(1) << 31));
  // RoundingHalfSum(a, F0::One() = INT32_MAX)
  const int64_t sum = (int64_t)a + (int64_t)INT32_MAX;
  const int32_t half = (int32_t)((sum + (sum >= 0 ? 1 : -1)) / 2);
  int32_t xr = 1515870810 + Srdhm(half, -1010580540);  // F2
  for (int i = 0; i < 3; ++i) {
    const int32_t hx = Srdhm(half, xr);
    const int32_t om = (int32_t(1) << 29) - hx;
    xr = xr + SatShl<2>(Srdhm(xr, om));
  }
  return SatShl<1>(xr);  // Rescale<0>(ExactMulByPot<-1>(x))
}
}  // namespace fast_recip
