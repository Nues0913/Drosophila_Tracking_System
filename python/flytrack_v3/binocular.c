// CPU inference for a single agent. Compile with -ffp-contract=off.
// The caller validates dimensions, offsets and 16-bit indices once on packing.
// Each destination sums its inputs in the original CSR order, for both eyes.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "csr_product.h"

#if defined(__ARM_NEON) && (!defined(FLYTRACK_CSR_FMA) || defined(__ARM_FEATURE_FMA))
#include <arm_neon.h>
#define FLYTRACK_NEON
#endif

#ifdef FLYTRACK_SHIFT_ROWS
#include "shifted_rows.h"
#endif

void flytrack_binocular(int rows, int cycles, const int32_t *ptr,
        const uint16_t *index, const float *weight, const float *bias,
        const float *ratio, const float *drive, const uint8_t *valid,
        float *voltage, float *rates, float *scratch) {
    size_t size = 2u * (unsigned)rows;
#ifdef FLYTRACK_SHIFT_ROWS
    // A compact square matrix is bounded by the width of its column indices.
    uint8_t spans[UINT16_MAX + 1u];
    if (rows > 0 && (unsigned)rows <= sizeof(spans))
        find_spans(rows, ptr, index, weight, spans);
#endif
    for (size_t i = 0; i < size; ++i)
        rates[i] = voltage[i] < 0 ? 0 : voltage[i];
    for (int step = 0; step < cycles; ++step) {
        float *in = (step & 1) ? scratch : rates;
        float *out = (step & 1) ? rates : scratch;
        for (int row = 0; row < rows; ++row) {
#ifdef FLYTRACK_SHIFT_ROWS
            if ((unsigned)rows <= sizeof(spans) && spans[row] > 1) {
                int n = spans[row];
                if (n == EYE_ROWS)
                    shifted_update(row, EYE_ROWS, ptr, index, weight, bias,
                                   ratio, drive, valid, voltage, in, out);
                else
                    shifted_update(row, 2*EYE_ROWS, ptr, index, weight, bias,
                                   ratio, drive, valid, voltage, in, out);
                row += n - 1;
                continue;
            }
#endif
            size_t dest = 2u * (unsigned)row;
            int end = ptr[row + 1];
            float sum[2] = {0.0f, 0.0f};
#if defined(FLYTRACK_NEON)
            float32x2_t acc = vdup_n_f32(0.0f);
            for (int k = ptr[row]; k < end; ++k) {
#ifdef FLYTRACK_CSR_FMA
                acc = vfma_n_f32(acc, vld1_f32(in + 2u * index[k]), weight[k]);
#else
                acc = vadd_f32(acc, vmul_n_f32(vld1_f32(in + 2u * index[k]), weight[k]));
#endif
            }
            vst1_f32(sum, acc);
#else
            for (int k = ptr[row]; k < end; ++k) {
                sum[0] = flytrack_accumulate(sum[0], weight[k], in[2u * index[k]]);
                sum[1] = flytrack_accumulate(sum[1], weight[k], in[2u * index[k]+1]);
            }
#endif
            for (int c = 0; c < 2; ++c) {
                size_t i = dest + c;
                float v = voltage[i];
                if (valid[c]) {
                    v = (bias[row] - v + sum[c] + drive[i]) * ratio[row] + v;
                    voltage[i] = v;
                }
                out[i] = v < 0 ? 0 : v;
            }
        }
    }
    if (cycles & 1)
        memcpy(rates, scratch, size*sizeof(float));
}

void flytrack_compact(int rows, int width, const int32_t *ptr, const uint16_t *index,
                     const float *weights, const float *x, float *out) {
    for (int i = 0; i < rows; ++i) {
        float a = 0.0f, b = 0.0f;
        if (width == 2) {
            for (int k = ptr[i]; k < ptr[i+1]; ++k) {
                unsigned j = 2u * index[k];
                a = flytrack_accumulate(a, weights[k], x[j]);
                b = flytrack_accumulate(b, weights[k], x[j+1]);
            }
            out[2u*i] = a;
            out[2u*i+1] = b;
        } else {
            for (int k = ptr[i]; k < ptr[i+1]; ++k)
                a = flytrack_accumulate(a, weights[k], x[index[k]]);
            out[i] = a;
        }
    }
}
