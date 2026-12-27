// MLX's kernel for one row (fp_qmv_fast in fp_quantized.h; MIT License, Copyright (c) 2023 Apple Inc., see the NOTICE), written out for several.
// N rows through one 8-bit matrix (E4M3 codes, none of them NaN; a power of two for every 32), each with the bits it has alone.
// x: bfloat [N, K]   w: uchar [OUT, K]   s: uchar [OUT, K / 32]   y: bfloat [N, OUT]
// For mx.fast.metal_kernel: the three functions are the header, the rest is the body; grid (32 * OUT, 1, 1), threadgroup (32, 1, 1).
inline float times(float a, float b) { return a * b; }      // a function of its own: see the traps
inline float fp8(uchar c) { return 256.0f * float(as_type<half>(ushort(((c & 127) << 7) | ((c & 128) << 8)))); }
inline float power_of_two(uchar e) { return as_type<float>(uint(e) << 23); }

    const uint o = threadgroup_position_in_grid.x;          // one SIMD group makes output o of all rows
    const uint lane = thread_index_in_simdgroup;
    float sums[N];
    for (uint n = 0; n < N; ++n) sums[n] = 0.0f;
    for (uint k = 8 * lane; k < K; k += 256) {              // as the one-row kernel: 8 inputs a lane of every 256
        float weight[8];                                    // read and unpacked once ...
        for (uint i = 0; i < 8; ++i) weight[i] = fp8(w[o * K + k + i]);
        const float scale = power_of_two(s[(o * K + k) / 32]);
        for (uint n = 0; n < N; ++n) {                      // ... then every row, in the one-row order
            float part = 0.0f;
            for (uint i = 0; i < 8; ++i) part += float(x[n * K + k + i]) * weight[i];
            sums[n] += times(scale, part);
        }
    }
    for (uint n = 0; n < N; ++n) {
        const float sum = simd_sum(sums[n]);
        if (lane == 0) y[n * OUT + o] = bfloat(sum);
    }
