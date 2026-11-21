// Qwen2.5-0.5B gate/up projection and SwiGLU for one or three FP16 input rows.
// The transpose formulation makes each lane own a gate/up accumulator pair.

constexpr int kHidden = 896;
constexpr int kIntermediate = 4864;
constexpr int kColumns = kHidden / 2;  // Two packed FP16 values per uint32.
#ifndef QWEN_MMA_CHAINS
#define QWEN_MMA_CHAINS 1
#endif

__device__ __forceinline__ float from_half(unsigned short value) {
    float output;
    asm("cvt.f32.f16 %0, %1;" : "=f"(output) : "h"(value));
    return output;
}

__device__ __forceinline__ unsigned short to_half(float value) {
    unsigned short output;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(output) : "f"(value));
    return output;
}

__device__ __forceinline__ unsigned short swiglu(float gate, float up) {
    const float g = from_half(to_half(gate));
#ifdef QWEN_PRECISE_SILU
    const float exponent = expf(-g);
#else
    const float exponent = __expf(-g);
#endif
    const float transferred = from_half(to_half(g / (1.0f + exponent)));
    return to_half(transferred * from_half(to_half(up)));
}

__device__ __forceinline__ void mma(float (&acc)[4], unsigned gate, unsigned up, unsigned x) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(gate), "r"(up), "r"(x));
}

template <int Rows, int Warps, int Splits, bool Packed, bool ProjectionOnly = false, int Chains = 1>
__device__ __forceinline__ void project(const unsigned *x, const unsigned *w, unsigned short *y) {
    // A = [eight gate neurons; eight matching up neurons], B = X.T.
    // The low accumulator pair belongs to A row r. The high pair belongs to r+8.
    constexpr int tiles_per_block = Warps / Splits;
    constexpr int k_iters = kHidden / 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int split = warp % Splits;
    const int neuron = (blockIdx.x * tiles_per_block + warp / Splits) * 8 + (lane >> 2);
    const int input_row = lane >> 2;
    const int pair = lane & 3;
    // In the packed layout, eight FP16 values per neuron stay together while
    // neighboring neurons share adjacent sectors for the same reduction step.
    constexpr int weight_stride = Packed ? 8 * kIntermediate : 4;
    const unsigned *gate = w + neuron * (Packed ? 4 : kColumns) + pair;
    const unsigned *up = gate + kIntermediate * (Packed ? 4 : kColumns);
    const unsigned *activation = x + (input_row < Rows ? input_row * kColumns : 0) + pair;
    float partial_acc[Chains][4] = {};
    constexpr int iters_per_split = k_iters / Splits;
    static_assert(iters_per_split % Chains == 0 && (Chains & (Chains - 1)) == 0);

    #pragma unroll 4
    for (int step = 0; step < iters_per_split / Chains; ++step) {
        // Interleave contiguous K tiles across independent register accumulators.
        #pragma unroll
        for (int chain = 0; chain < Chains; ++chain) {
            const int k = split * iters_per_split + step * Chains + chain;
            const unsigned a = input_row < Rows ? activation[k * 4] : 0;
            mma(partial_acc[chain], gate[k * weight_stride], up[k * weight_stride], a);
        }
    }
    #pragma unroll
    for (int stride = 1; stride < Chains; stride *= 2) {
        #pragma unroll
        for (int chain = 0; chain < Chains; chain += 2 * stride) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                partial_acc[chain][i] += partial_acc[chain + stride][i];
            }
        }
    }
    float (&acc)[4] = partial_acc[0];

    const int row0 = pair * 2;
    if constexpr (Splits > 1) {
        __shared__ float partial[Warps][32][4];
        if (row0 < Rows) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) partial[warp][lane][i] = acc[i];
        }
        __syncthreads();
        if (split != 0) return;
        if (row0 < Rows) {
            #pragma unroll
            for (int peer = 1; peer < Splits; ++peer) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] += partial[warp + peer][lane][i];
            }
        }
    }
    if constexpr (ProjectionOnly) {
        static_assert(Rows == 1);
        if (row0 == 0) {
            y[neuron] = to_half(acc[0]);
            y[kIntermediate + neuron] = to_half(acc[2]);
        }
        return;
    }
    if (row0 < Rows) y[row0 * kIntermediate + neuron] = swiglu(acc[0], acc[2]);
    if (row0 + 1 < Rows) y[(row0 + 1) * kIntermediate + neuron] = swiglu(acc[1], acc[3]);
}

#define DEFINE(rows, warps, splits, layout, packed)                               \
    extern "C" __global__ void swiglu_##rows##_##warps##_##splits##_##layout(        \
        const unsigned *x, const unsigned *w, unsigned short *y) {                 \
        constexpr int chains = rows == 1 && warps == 8 && splits == 1 && packed    \
                                   ? QWEN_MMA_CHAINS : 1;                         \
        project<rows, warps, splits, packed, false, chains>(x, w, y);              \
    }

#define ALL(rows, layout, packed)   \
    DEFINE(rows, 4, 1, layout, packed) \
    DEFINE(rows, 4, 2, layout, packed) \
    DEFINE(rows, 4, 4, layout, packed) \
    DEFINE(rows, 8, 1, layout, packed) \
    DEFINE(rows, 8, 2, layout, packed) \
    DEFINE(rows, 8, 4, layout, packed) \
    DEFINE(rows, 8, 8, layout, packed)

ALL(1, original, false)
ALL(3, original, false)
ALL(1, packed, true)
ALL(3, packed, true)

extern "C" __global__ void gate_up_1_8_1_packed(
    const unsigned *x, const unsigned *w, unsigned short *gate_up) {
    project<1, 8, 1, true, true, QWEN_MMA_CHAINS>(x, w, gate_up);
}

extern "C" __global__ void swiglu_epilogue_1(
    const unsigned short *gate_up, unsigned short *y) {
    const int neuron = blockIdx.x * blockDim.x + threadIdx.x;
    if (neuron < kIntermediate) {
        y[neuron] = swiglu(from_half(gate_up[neuron]), from_half(gate_up[kIntermediate + neuron]));
    }
}
