// CPU inference only. One policy instance has one central and two visual columns.
// Build with -ffp-contract=off and select the target's accumulation in csr_product.h.
// The Python caller checks types, lengths and dense contiguity.
#include <stdint.h>
#include <stddef.h>
#include "csr_product.h"

int flytrack_narrow(int rows, int cols, int nnz, int width,
                    const int32_t *offset, const int32_t *col,
                    const float *values, const float *x, float *restrict out) {
    if (rows < 0 || cols < 0 || nnz < 0 || (width != 1 && width != 2) ||
        offset[0] || offset[rows] != nnz) return -1;
    int start = 0;
    for (int row = 0; row < rows; ++row) {
        int end = offset[row + 1];
        if (end < start || end > nnz) return -1;
        float a = 0.0f, b = 0.0f;
        if (width == 2) {
            for (int k = start; k < end; ++k) {
                if ((unsigned)col[k] >= (unsigned)cols) return -1;
                size_t j = 2u * (unsigned)col[k];
                a = flytrack_accumulate(a, values[k], x[j]);
                b = flytrack_accumulate(b, values[k], x[j + 1]);
            }
            out[2u * (unsigned)row] = a;
            out[2u * (unsigned)row + 1] = b;
        } else {
            for (int k = start; k < end; ++k) {
                if ((unsigned)col[k] >= (unsigned)cols) return -1;
                a = flytrack_accumulate(a, values[k], x[col[k]]);
            }
            out[row] = a;
        }
        start = end;
    }
    return 0;
}
