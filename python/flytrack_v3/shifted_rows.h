#pragma once

// Optional CPU path for translated receptive fields. The two eyes of each
// source neuron are adjacent. Group destinations only when the ordered
// weights are bitwise equal and every source index shifts by the row offset.
// No padding, approximate comparisons, sorting or cross-row reductions.
#if !defined(FLYTRACK_CSR_FMA)
#error "shifted rows require the fused CSR accumulation mode"
#endif

#if defined(FLYTRACK_NEON)
typedef float32x4_t EyeVector;
#define EYE_ROWS 2
#define EYE_ZERO() vdupq_n_f32(0.0f)
#define EYE_ADD(acc, ptr, w) vfmaq_n_f32((acc), vld1q_f32(ptr), (w))
#define EYE_STORE(ptr, x) vst1q_f32((ptr), (x))
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
typedef __m256 EyeVector;
#define EYE_ROWS 4
#define EYE_ZERO() _mm256_setzero_ps()
#define EYE_ADD(acc, ptr, w) _mm256_fmadd_ps(_mm256_loadu_ps(ptr), _mm256_set1_ps(w), (acc))
#define EYE_STORE(ptr, x) _mm256_storeu_ps((ptr), (x))
#else
#error "shifted rows require ARM NEON with FMA or x86 AVX2 with FMA"
#endif

static inline int shifted(int first, int count, int shift, int next,
                          const uint16_t *index, const float *weight) {
    if (!count || memcmp(weight+first, weight+next, (size_t)count*sizeof(float)))
        return 0;
    unsigned bad = 0;
    for (int k=0; k<count; ++k)
        bad |= ((unsigned)index[first+k] + (unsigned)shift) ^ index[next+k];
    return bad == 0;
}

// This cache lives only for the current call. Even an in-place change to the
// input weights cannot leave a stale grouping for a subsequent inference.
static inline void find_spans(int rows, const int32_t *ptr, const uint16_t *index,
                              const float *weight, uint8_t *spans) {
    for (int row=0; row<rows; ) {
        int count = ptr[row+1]-ptr[row];
        int end = row + 2*EYE_ROWS;
        if (end > rows) end = rows;
        int next = row+1;
        while (next < end && ptr[next+1]-ptr[next] == count &&
               shifted(ptr[row], count, next-row, ptr[next], index, weight))
            ++next;
        int length = next-row;
        int span = length == 2*EYE_ROWS ? length : length >= EYE_ROWS ? EYE_ROWS : 1;
        spans[row] = (uint8_t)span;
        row += span;
    }
}

static inline void shifted_update(int row, int span, const int32_t *ptr,
        const uint16_t *index, const float *weight, const float *bias,
        const float *ratio, const float *drive, const uint8_t *valid,
        float *voltage, const float *in, float *out) {
    EyeVector a = EYE_ZERO(), b = EYE_ZERO();
    for (int i=ptr[row]; i<ptr[row+1]; ++i) {
        const float *v = in + 2u*index[i];
        a = EYE_ADD(a, v, weight[i]);
        if (span == 2*EYE_ROWS)
            b = EYE_ADD(b, v+2*EYE_ROWS, weight[i]);
    }
    float summed[4*EYE_ROWS];
    EYE_STORE(summed, a);
    if (span == 2*EYE_ROWS)
        EYE_STORE(summed+2*EYE_ROWS, b);
    for (int k=0; k<span; ++k) {
        for (unsigned ch=0; ch<2; ++ch) {
            size_t i = 2u*(row+k)+ch;
            float v = voltage[i];
            if (valid[ch]) {
                v = (bias[row+k] - v + summed[2*k+ch] + drive[i]) * ratio[row+k] + v;
                voltage[i] = v;
            }
            out[i] = v < 0 ? 0 : v;
        }
    }
}
