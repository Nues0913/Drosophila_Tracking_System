// CPU inference for a single agent. Compile with -ffp-contract=off.
// The caller validates dimensions, offsets and 16-bit indices once on packing.
// Each destination sums its inputs in the original CSR order, for both eyes.
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

void flytrack_binocular(int rows, int cycles, const int32_t *ptr,
        const uint16_t *index, const float *weight, const float *bias,
        const float *ratio, const float *drive, const uint8_t *valid,
        float *voltage, float *rates, float *scratch) {
    size_t size = 2u * (unsigned)rows;
    for (size_t i = 0; i < size; ++i)
        rates[i] = voltage[i] < 0 ? 0 : voltage[i];
    for (int step = 0; step < cycles; ++step) {
        float *in = (step & 1) ? scratch : rates;
        float *out = (step & 1) ? rates : scratch;
        for (int row = 0; row < rows; ++row) {
            size_t dest = 2u * (unsigned)row;
            int end = ptr[row + 1];
            float sum[2] = {0.0f, 0.0f};
#if defined(__ARM_NEON)
            float32x2_t acc = vdup_n_f32(0.0f);
            for (int k = ptr[row]; k < end; ++k)
                acc = vadd_f32(acc, vmul_n_f32(vld1_f32(in + 2u * index[k]), weight[k]));
            vst1_f32(sum, acc);
#else
            for (int k = ptr[row]; k < end; ++k) {
                sum[0] += weight[k] * in[2u * index[k]];
                sum[1] += weight[k] * in[2u * index[k]+1];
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
                a += weights[k]*x[j];
                b += weights[k]*x[j+1];
            }
            out[2u*i] = a;
            out[2u*i+1] = b;
        } else {
            for (int k = ptr[i]; k < ptr[i+1]; ++k)
                a += weights[k]*x[index[k]];
            out[i] = a;
        }
    }
}
