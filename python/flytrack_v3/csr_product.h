#pragma once

#include <math.h>

// Match the target CPU's sparse AXPY. Compile with -ffp-contract=off:
// the optional fusion applies to CSR accumulation only, never the voltage
// update. Select it only after comparing with that platform's torch.sparse.mm.
static inline float flytrack_accumulate(float sum, float value, float x) {
#ifdef FLYTRACK_CSR_FMA
    return fmaf(value, x, sum);
#else
    return sum + value * x;
#endif
}
