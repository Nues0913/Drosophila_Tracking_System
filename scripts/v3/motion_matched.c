/* Offline reproduction of the 16-edge Triton reduction, for CPU replay only.
 * acc[e % 16] is a float32 FMA chain. On the sm80 4 x 8 warp layout
 * the lane XOR steps are 2, 1, then 8, 4 across the four warps.
 * cc -std=c11 -O3 -ffp-contract=off -fPIC -shared motion_matched.c -lm -o matched.so
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { WIDTH = 128 };
int flytrack_motion_mm(int rows, int cols, int nnz, int width,
                       const int32_t *ptr, const int32_t *col, const float *val,
                       const float *restrict input, float *restrict output) {
    if (rows <= 0 || cols <= 0 || nnz < 0 || width <= 0 ||
        ptr[0] != 0 || ptr[rows] != nnz) return 1;
    float acc[16][WIDTH];
    for (int i = 0; i < rows; i++) {
        int first = ptr[i], end = ptr[i+1];
        if (end < first || end > nnz) return 2;
        for (int offset = 0; offset < width; offset += WIDTH) {
            int n = width - offset < WIDTH ? width - offset : WIDTH;
            memset(acc, 0, sizeof(acc));
            for (int j = first; j < end; j++) {
                if (col[j] < 0 || col[j] >= cols) return 3;
                float *u = acc[(j-first) % 16];
                const float *x = input + (int64_t)col[j] * width + offset;
                float weight = val[j];
                for (int k = 0; k < n; k++) u[k] = fmaf(weight, x[k], u[k]);
            }
            float *y = output + (int64_t)i * width + offset;
            for (int k = 0; k < n; k++) {
                float a = (acc[0][k]+acc[2][k]) + (acc[1][k]+acc[3][k]);
                float b = (acc[4][k]+acc[6][k]) + (acc[5][k]+acc[7][k]);
                float c = (acc[8][k]+acc[10][k]) + (acc[9][k]+acc[11][k]);
                float d = (acc[12][k]+acc[14][k]) + (acc[13][k]+acc[15][k]);
                y[k] = (a+c) + (b+d);
            }
        }
    }
    return 0;
}
