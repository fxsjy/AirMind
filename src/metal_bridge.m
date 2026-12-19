#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <AppKit/AppKit.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include "metal_bridge.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct MtlEnc {
    id<MTLCommandBuffer> cmd;
    id<MTLComputeCommandEncoder> enc;
};

struct MtlCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLLibrary> mpp_library;
    id<MTLBuffer> numeric;
    NSMutableArray<id<MTLCommandBuffer>> *weight_primes;
    struct MtlEnc reusable_enc;
    char dev_name[128];
};

// Standalone MSL 4.0 Apple MetalPerformancePrimitives (`mpp::tensor_ops::matmul2d`) GEMM library.
// Compiled ONLY on macOS 26+ while keeping all main kernels in MSL 3.1 (zero Decode/MoE regression!).
static const char *MPP_GEMM_MSL =
    "#include <metal_stdlib>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "using namespace mpp::tensor_ops;\n"
    "constant uint FC_TYPE0 [[function_constant(0)]];\n"
    "constant uint FC_TYPE1 [[function_constant(1)]];\n"
    "struct SgmGemmParams { uint cols; uint rows; uint row_bytes; uint M; uint extra0; uint extra1; };\n"
    "inline float mpp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }\n"
    "inline float mpp_silu(float x) { return x / (1.0f + exp(-x)); }\n"
    "template <typename CT>\n"
    "inline void apply_epilogue(thread CT &cT, device float *Y, device float *aux, constant SgmGemmParams &p, int m0, int n0) {\n"
    "    #pragma unroll\n"
    "    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n"
    "        if (cT.is_valid_element(i)) {\n"
    "            auto idx = cT.get_multidimensional_index(i);\n"
    "            uint gm_o = uint(m0) + uint(idx[1]);\n"
    "            uint gn_o = uint(n0) + uint(idx[0]);\n"
    "            if (gm_o < p.M && gn_o < p.rows) {\n"
    "                float val = cT[i];\n"
    "                if (FC_TYPE1 == 1) {\n"
    "                    device float *rm = Y + uint64_t(gm_o) * 4 * p.rows;\n"
    "                    device const float *im = aux + uint64_t(gm_o) * 4;\n"
    "                    for (uint s = 0; s < 4; ++s) rm[s * p.rows + gn_o] += (2.0f * mpp_sigmoid(im[s])) * val;\n"
    "                } else if (FC_TYPE1 == 2) {\n"
    "                    float scaled = val * (1.0f / float(p.extra1));\n"
    "                    if (gn_o < p.extra0) Y[uint64_t(gm_o) * p.extra0 + gn_o] = mpp_silu(scaled);\n"
    "                    else aux[uint64_t(gm_o) * p.extra1 + (gn_o - p.extra0)] = scaled;\n"
    "                } else if (FC_TYPE1 == 3) {\n"
    "                    uint64_t gidx = uint64_t(gm_o) * p.rows + gn_o;\n"
    "                    Y[gidx] = 0.25f * aux[gidx] * mpp_sigmoid(val);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void k_gemm_f16_sgm(\n"
    "    device const half *W_f16  [[buffer(0)]],\n"
    "    device const half *X_f16  [[buffer(1)]],\n"
    "    device float *Y           [[buffer(2)]],\n"
    "    device float *aux         [[buffer(3)]],\n"
    "    constant SgmGemmParams &p [[buffer(4)]],\n"
    "    uint2 tgid                [[threadgroup_position_in_grid]]\n"
    ") {\n"
    "    int m0 = int(tgid.x) * 64, n0 = int(tgid.y) * 64;\n"
    "    int M = int(p.M), N = int(p.rows), K = int(p.cols);\n"
    "    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half *>(X_f16), dextents<int32_t, 2>(K, M));\n"
    "    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half *>(W_f16), dextents<int32_t, 2>(K, N));\n"
    "    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<4>> op;\n"
    "    bool interior = (m0 + 64 <= M) && (n0 + 64 <= N);\n"
    "    if (FC_TYPE1 == 0) {\n"
    "        int out_stride = (p.extra1 != 0) ? int(p.extra1) : N;\n"
    "        auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(out_stride, M));\n"
    "        if (interior) {\n"
    "            auto sX = tX.slice<dynamic_extent, 64>(0, m0);\n"
    "            auto sW = tW.slice<dynamic_extent, 64>(0, n0);\n"
    "            auto sY = tY.slice<64, 64>(n0, m0);\n"
    "            op.run(sX, sW, sY);\n"
    "        } else {\n"
    "            auto sX = tX.slice(0, m0);\n"
    "            auto sW = tW.slice(0, n0);\n"
    "            auto sY = tY.slice(n0, m0);\n"
    "            op.run(sX, sW, sY);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (interior) {\n"
    "        auto sX = tX.slice<dynamic_extent, 64>(0, m0);\n"
    "        auto sW = tW.slice<dynamic_extent, 64>(0, n0);\n"
    "        auto cT = op.get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();\n"
    "        op.run(sX, sW, cT);\n"
    "        apply_epilogue(cT, Y, aux, p, m0, n0);\n"
    "    } else {\n"
    "        auto sX = tX.slice(0, m0);\n"
    "        auto sW = tW.slice(0, n0);\n"
    "        auto cT = op.get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();\n"
    "        op.run(sX, sW, cT);\n"
    "        apply_epilogue(cT, Y, aux, p, m0, n0);\n"
    "    }\n"
    "}\n";

static const char *MPP_HC_MSL =
    "// 256 low-rank channels plus four residual gates. A 32-column tile halves\n"
    "// X bandwidth vs 16-column tiles while keeping padding to 1/9 tiles.\n"
    "kernel void k_hc_down_mpp(\n"
    "    device half *weights [[buffer(0)]],\n"
    "    device half *xn      [[buffer(1)]],\n"
    "    device half *lo      [[buffer(2)]],\n"
    "    device float *inject [[buffer(3)]],\n"
    "    constant uint &M     [[buffer(4)]],\n"
    "    uint2 gid [[threadgroup_position_in_grid]]) {\n"
    "    int m = int(gid.x) * 64, n = int(gid.y) * 32;\n"
    "    using Matrix = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n"
    "    Matrix X(xn, dextents<int32_t, 2>(8192, int(M)));\n"
    "    Matrix W(weights, dextents<int32_t, 2>(8192, 260));\n"
    "    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<2>> op;\n"
    "    auto sx = X.slice(0, m);\n"
    "    auto sw = W.slice(0, n);\n"
    "    auto ct = op.get_destination_cooperative_tensor<decltype(sx), decltype(sw), float>();\n"
    "    op.run(sx, sw, ct);\n"
    "    #pragma unroll\n"
    "    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {\n"
    "        if (!ct.is_valid_element(i)) continue;\n"
    "        auto idx = ct.get_multidimensional_index(i);\n"
    "        uint row = m + idx[1], col = n + idx[0];\n"
    "        if (row >= M || col >= 260) continue;\n"
    "        float scaled = ct[i] * 0.25f;\n"
    "        if (col < 256) lo[row * 256 + col] = half(mpp_silu(scaled));\n"
    "        else inject[row * 4 + col - 256] = scaled;\n"
    "    }\n"
    "}\n"
    "// One 32x64 output tile, with the four HC streams reduced in register order.\n"
    "kernel void k_hc_up_sum4_mpp(\n"
    "    device half *weights        [[buffer(0)]],\n"
    "    device half *lo             [[buffer(1)]],\n"
    "    device float *cur           [[buffer(2)]],\n"
    "    device const float *scales  [[buffer(3)]],\n"
    "    device half *cur_half       [[buffer(4)]],\n"
    "    device const float *res     [[buffer(5)]],\n"
    "    device const float *norm    [[buffer(6)]],\n"
    "    constant uint &M            [[buffer(7)]],\n"
    "#ifdef AIRMIND_CHECK_NUMERICS\n"
    "    device atomic_uint *numeric [[buffer(30)]],\n"
    "#endif\n"
    "    uint2 gid [[threadgroup_position_in_grid]]) {\n"
    "    int m = int(gid.x) * 32, n = int(gid.y) * 64;\n"
    "    using Matrix = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n"
    "    Matrix X(lo, dextents<int32_t, 2>(256, int(M)));\n"
    "    Matrix W(weights, dextents<int32_t, 2>(256, 8192));\n"
    "    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
    "    matmul2d<desc, execution_simdgroups<2>> op;\n"
    "    auto sx = X.slice(0, m);\n"
    "    auto first = W.slice<dynamic_extent, 64>(0, n);\n"
    "    auto acc = op.get_destination_cooperative_tensor<decltype(sx), decltype(first), float>();\n"
    "    #pragma clang loop unroll(disable)\n"
    "    for (int s = 0; s < 4; ++s) {\n"
    "        auto sw = W.slice<dynamic_extent, 64>(0, n + s * 2048);\n"
    "        auto ct = op.get_destination_cooperative_tensor<decltype(sx), decltype(sw), float>();\n"
    "        op.run(sx, sw, ct);\n"
    "        #pragma unroll\n"
    "        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {\n"
    "            if (!ct.is_valid_element(i)) continue;\n"
    "            auto idx = ct.get_multidimensional_index(i);\n"
    "            uint row = m + idx[1], col = n + idx[0];\n"
    "            if (row >= M) continue;\n"
    "            uint channel = s * 2048 + col;\n"
    "            float x = res[row * 8192 + channel] * scales[row * 4 + s] * norm[channel];\n"
    "            float v = 0.25f * x * mpp_sigmoid(ct[i]);\n"
    "            {\n"
    "                // Match the FP32 rounding of the old intermediate buffer.\n"
    "                #pragma clang fp contract(off)\n"
    "                acc[i] = s == 0 ? v : acc[i] + v;\n"
    "            }\n"
    "            if (s == 3) {\n"
    "                uint dst = row * 2048 + col;\n"
    "                cur[dst] = acc[i];\n"
    "                cur_half[dst] = half(acc[i]);\n"
    "#ifdef AIRMIND_CHECK_NUMERICS\n"
    "                if (dst == 0) atomic_fetch_add_explicit(numeric + 2 * NUM_HC_PREFILL, 1u, memory_order_relaxed);\n"
    "                if ((as_type<ushort>(half(acc[i])) & 0x7c00u) == 0x7c00u)\n"
    "                    atomic_fetch_add_explicit(numeric + 2 * NUM_HC_PREFILL + 1, 1u, memory_order_relaxed);\n"
    "#endif\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

struct MtlBuf {
    id<MTLBuffer> buffer;
};

struct MtlPipe {
    id<MTLComputePipelineState> pso;
};

// Names double as shader preprocessor constants, keeping the GPU indices and
// stderr labels in sync. Each site records dispatches and non-finite events.
static const char *const numeric_sites[] = {
    "LOGITS", "LOGITS_BATCH", "GDN_GATE", "QSA_REDUCE",
    "HC_UP", "HC_PREFILL", "HC_UP_M4", "HC_DOWN_M4",
    "MOE_GATE", "MOE_DOWN", "MOE_PREFILL", "SHARED_EXPERT",
    "HC_COMBINE_M4", "Q8_RETRY_M4", "Q8_OUT_M4", "HC_COMBINE_M8",
    "Q8_RETRY_M8", "Q8_OUT_M8", "KQUANT_M4", "DRAFT_LOGITS",
    "DRAFT_FFN", "VIT_NORM", "VIT_GEMM", "VIT_GELU",
    "VIT_ATTN", "TARGET_Q8_RETRY_M4", "TARGET_Q8_OUT_M4",
    "TARGET_Q8_RETRY_M8", "TARGET_Q8_OUT_M8",
};
static const size_t site_count = sizeof(numeric_sites) / sizeof(numeric_sites[0]);

MtlCtx *mtl_init(const char *msl_source, size_t msl_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[metal] Failed to create default Metal device\n");
            return NULL;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "[metal] Failed to create command queue\n");
            return NULL;
        }

        NSString *src = [[NSString alloc] initWithBytes:msl_source
                                                 length:msl_len
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
            #pragma clang diagnostic pop
        }
        // Keep main `qwen4.metal` on MSL 3.1 (preserves optimal register allocation for M=1/M=4 Decode & MoE).
        opts.languageVersion = MTLLanguageVersion3_1;
        id<MTLBuffer> numeric = nil;
        const char *check = getenv("AIRMIND_CHECK_NUMERICS");
        if (check && strcmp(check, "1") == 0) {
            NSMutableDictionary *macros = [@{ @"AIRMIND_CHECK_NUMERICS": @1 } mutableCopy];
            for (size_t i = 0; i < site_count; ++i) {
                macros[[NSString stringWithFormat:@"NUM_%s", numeric_sites[i]]] = @(i);
            }
            opts.preprocessorMacros = macros;
            numeric = [dev newBufferWithLength:2 * site_count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (!numeric) return NULL;
            memset(numeric.contents, 0, numeric.length);
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] MSL compile error:\n%s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        // On macOS 26+, compile the MSL 4.0 Apple MPP kernels separately.
        id<MTLLibrary> mpp_lib = nil;
        if ([[NSProcessInfo processInfo] operatingSystemVersion].majorVersion >= 26) {
            MTLCompileOptions *mpp_opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                mpp_opts.mathMode = MTLMathModeFast;
            }
            mpp_opts.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
            NSError *mpp_err = nil;
            mpp_opts.preprocessorMacros = opts.preprocessorMacros;
            NSString *gemm = [NSString stringWithUTF8String:MPP_GEMM_MSL];
            NSString *full = [gemm stringByAppendingString:[NSString stringWithUTF8String:MPP_HC_MSL]];
            mpp_lib = [dev newLibraryWithSource:full options:mpp_opts error:&mpp_err];
            // A compiler without the fused kernel must not lose the original GEMM.
            if (!mpp_lib) mpp_lib = [dev newLibraryWithSource:gemm options:mpp_opts error:&mpp_err];
        }

        MtlCtx *ctx = (MtlCtx *)calloc(1, sizeof(MtlCtx));
        ctx->device = dev;
        ctx->queue = queue;
        ctx->library = lib;
        ctx->numeric = numeric;
        ctx->mpp_library = mpp_lib;
        const char *name = [[dev name] UTF8String];
        snprintf(ctx->dev_name, sizeof(ctx->dev_name), "%s", name ? name : "Apple GPU");
        return ctx;
    }
}

// The blits retain their Metal buffers, but the backing GGUF mappings belong
// to Zig. Drain the independent queues before inference or early teardown.
static void finish_weight_primes(MtlCtx *ctx) {
    for (id<MTLCommandBuffer> cmd in ctx->weight_primes) {
        [cmd waitUntilCompleted];
    }
    ctx->weight_primes = nil;
}

void mtl_deinit(MtlCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        finish_weight_primes(ctx);
        if (ctx->numeric) {
            // Drain any asynchronous submissions before reading shared counters.
            id<MTLCommandBuffer> fence = [ctx->queue commandBuffer];
            [fence commit];
            [fence waitUntilCompleted];
            const uint32_t *counts = ctx->numeric.contents;
            for (size_t i = 0; i < site_count; ++i) {
                if (counts[2 * i] || counts[2 * i + 1]) {
                    fprintf(stderr, "[airmind-numerics] %s dispatches=%u events=%u\n",
                            numeric_sites[i], counts[2 * i], counts[2 * i + 1]);
                }
            }
            ctx->numeric = nil;
        }
        ctx->mpp_library = nil;
        ctx->library = nil;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

const char *mtl_device_name(MtlCtx *ctx) {
    return ctx ? ctx->dev_name : "";
}

uint64_t mtl_max_buffer_length(MtlCtx *ctx) {
    return ctx ? (uint64_t)[ctx->device maxBufferLength] : 0;
}

uint64_t mtl_recommended_working_set(MtlCtx *ctx) {
    return ctx ? (uint64_t)[ctx->device recommendedMaxWorkingSetSize] : 0;
}

MtlBuf *mtl_buf_alloc_shared(MtlCtx *ctx, size_t len) {
    @autoreleasepool {
        size_t actual = len > 0 ? len : 16;
        id<MTLBuffer> b = [ctx->device newBufferWithLength:actual
                                                   options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] Failed to alloc shared buffer of %zu bytes\n", actual);
            return NULL;
        }
        MtlBuf *mb = (MtlBuf *)calloc(1, sizeof(MtlBuf));
        mb->buffer = b;
        return mb;
    }
}

MtlBuf *mtl_buf_alloc_private(MtlCtx *ctx, size_t len) {
    @autoreleasepool {
        size_t actual = len > 0 ? len : 16;
        id<MTLBuffer> b = [ctx->device newBufferWithLength:actual
                                                   options:MTLResourceStorageModePrivate];
        if (!b) {
            fprintf(stderr, "[metal] Failed to alloc private buffer of %zu bytes\n", actual);
            return NULL;
        }
        MtlBuf *mb = (MtlBuf *)calloc(1, sizeof(MtlBuf));
        mb->buffer = b;
        return mb;
    }
}

MtlBuf *mtl_buf_wrap_nocopy(MtlCtx *ctx, void *page_aligned_ptr, size_t page_aligned_len) {
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:page_aligned_ptr
                                                         length:page_aligned_len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) {
            fprintf(stderr, "[metal] Failed to wrap nocopy buffer (%p, %zu bytes)\n",
                    page_aligned_ptr, page_aligned_len);
            return NULL;
        }
        MtlBuf *mb = (MtlBuf *)calloc(1, sizeof(MtlBuf));
        mb->buffer = b;
        return mb;
    }
}

// A four-byte read triggers first-use residency for a no-copy region. Use
// independent queues so Metal can prepare regions concurrently with each
// other and with CPU pipeline setup. Only the first compute encoder waits.
void mtl_prime_weights(MtlCtx *ctx, MtlBuf *const *buffers, size_t count) {
    if (!count) return;
    @autoreleasepool {
        if (!ctx->weight_primes) ctx->weight_primes = [NSMutableArray arrayWithCapacity:count];
        if (!ctx->weight_primes) return;
        for (size_t i = 0; i < count; i++) {
            id<MTLCommandQueue> queue = [ctx->device newCommandQueue] ?: ctx->queue;
            id<MTLBuffer> scratch = [ctx->device newBufferWithLength:4 options:MTLResourceStorageModePrivate];
            if (!scratch) continue; // Optional: first compute will fault in this region.
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            if (!blit) continue;
            [blit copyFromBuffer:buffers[i]->buffer sourceOffset:0 toBuffer:scratch destinationOffset:0 size:4];
            [blit endEncoding];
            [ctx->weight_primes addObject:cmd];
            [cmd commit];
        }
    }
}

void *mtl_buf_contents(MtlBuf *buf) {
    return buf ? [buf->buffer contents] : NULL;
}

void mtl_buf_free(MtlBuf *buf) {
    if (!buf) return;
    @autoreleasepool {
        buf->buffer = nil;
        free(buf);
    }
}

MtlPipe *mtl_pipe_create(MtlCtx *ctx, const char *fn_name) {
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:fn_name];
        bool optional_hc = strcmp(fn_name, "k_hc_up_sum4_mpp") == 0 || strcmp(fn_name, "k_hc_down_mpp") == 0;
        id<MTLLibrary> lib = optional_hc ? ctx->mpp_library : ctx->library;
        id<MTLFunction> fn = [lib newFunctionWithName:ns];
        if (optional_hc && !fn) return NULL;
        if (!fn) {
            fprintf(stderr, "[metal] Kernel function not found: %s\n", fn_name);
            return NULL;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[metal] Pipeline error for %s: %s\n",
                    fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }
        MtlPipe *p = (MtlPipe *)calloc(1, sizeof(MtlPipe));
        p->pso = pso;
        return p;
    }
}

MtlPipe *mtl_pipe_create_spec(MtlCtx *ctx, const char *fn_name, uint32_t fc0, uint32_t fc1) {
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:fn_name];
        MTLFunctionConstantValues *vals = [[MTLFunctionConstantValues alloc] init];
        [vals setConstantValue:&fc0 type:MTLDataTypeUInt atIndex:0];
        [vals setConstantValue:&fc1 type:MTLDataTypeUInt atIndex:1];
        NSError *err = nil;
        id<MTLFunction> fn = nil;
        if (ctx->mpp_library && strcmp(fn_name, "k_gemm_f16_sgm") == 0) {
            fn = [ctx->mpp_library newFunctionWithName:ns constantValues:vals error:&err];
            if (!fn) err = nil;
        }
        if (!fn) {
            fn = [ctx->library newFunctionWithName:ns constantValues:vals error:&err];
        }
        if (!fn) {
            fprintf(stderr, "[metal] Specialized function error %s(%u,%u): %s\n",
                    fn_name, fc0, fc1, err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "[metal] Pipeline error for %s(%u,%u): %s\n",
                    fn_name, fc0, fc1, err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }
        MtlPipe *p = (MtlPipe *)calloc(1, sizeof(MtlPipe));
        p->pso = pso;
        return p;
    }
}

void mtl_pipe_free(MtlPipe *pipe) {
    if (!pipe) return;
    @autoreleasepool {
        pipe->pso = nil;
        free(pipe);
    }
}

MtlEnc *mtl_enc_begin(MtlCtx *ctx) {
    @autoreleasepool {
        if (ctx->weight_primes) finish_weight_primes(ctx);
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (ctx->numeric) [enc setBuffer:ctx->numeric offset:0 atIndex:30];
        ctx->reusable_enc.cmd = cmd;
        ctx->reusable_enc.enc = enc;
        return &ctx->reusable_enc;
    }
}

void mtl_enc_set_pipe(MtlEnc *enc, MtlPipe *pipe) {
    [enc->enc setComputePipelineState:pipe->pso];
}

void mtl_enc_set_buf(MtlEnc *enc, MtlBuf *buf, uint64_t offset, uint32_t index) {
    [enc->enc setBuffer:buf->buffer offset:(NSUInteger)offset atIndex:index];
}

void mtl_enc_set_bytes(MtlEnc *enc, const void *data, size_t len, uint32_t index) {
    [enc->enc setBytes:data length:len atIndex:index];
}

void mtl_enc_set_tg_mem(MtlEnc *enc, size_t len, uint32_t index) {
    [enc->enc setThreadgroupMemoryLength:len atIndex:index];
}

void mtl_enc_dispatch(
    MtlEnc *enc,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
) {
    MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
    MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    [enc->enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void mtl_enc_run(
    MtlEnc *enc,
    MtlPipe *pipe,
    MtlBuf *const *bufs,
    const uint64_t *offsets,
    uint32_t n_bufs,
    const void *params,
    size_t params_len,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
) {
    id<MTLComputeCommandEncoder> e = enc->enc;
    [e setComputePipelineState:pipe->pso];
    if (n_bufs > 0) {
        __unsafe_unretained id<MTLBuffer> mb[12];
        NSUInteger offs[12];
        for (uint32_t i = 0; i < n_bufs; ++i) {
            mb[i] = bufs[i]->buffer;
            offs[i] = (NSUInteger)offsets[i];
        }
        [e setBuffers:mb offsets:offs withRange:NSMakeRange(0, n_bufs)];
    }
    if (params && params_len > 0) {
        [e setBytes:params length:params_len atIndex:n_bufs];
    }
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
      threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mtl_enc_commit_async(MtlEnc *enc) {
    @autoreleasepool {
        [enc->enc endEncoding];
        [enc->cmd commit];
        enc->enc = nil;
        enc->cmd = nil;
    }
}

double mtl_enc_commit_and_wait(MtlEnc *enc) {
    @autoreleasepool {
        [enc->enc endEncoding];
        [enc->cmd commit];
        [enc->cmd waitUntilCompleted];
        if (enc->cmd.status == MTLCommandBufferStatusError) {
            static int err_logged = 0;
            if (err_logged < 3) {
                err_logged++;
                const char *msg = enc->cmd.error ? [[enc->cmd.error localizedDescription] UTF8String] : "unknown GPU error";
                fprintf(stderr, "[airmind-metal] GPU command buffer error: %s (if out of VRAM, pass --cache-mb <MiB>)\n", msg);
            }
        }
        double dt = 0.0;
        if (enc->cmd.GPUEndTime > enc->cmd.GPUStartTime) {
            dt = enc->cmd.GPUEndTime - enc->cmd.GPUStartTime;
        }
        enc->enc = nil;
        enc->cmd = nil;
        return dt;
    }
}

static uint8_t *render_cgimage_rgb(CGImageRef img, uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h) {
    if (!img) return NULL;
    size_t orig_w = CGImageGetWidth(img);
    size_t orig_h = CGImageGetHeight(img);
    if (orig_w == 0 || orig_h == 0) return NULL;

    double w = (double)orig_w;
    double h = (double)orig_h;
    if (align_px == 0) align_px = 32;
    if (max_pixels == 0) max_pixels = 768u * 768u;

    double area = w * h;
    if (area > (double)max_pixels) {
        double scale = sqrt((double)max_pixels / area);
        w *= scale;
        h *= scale;
    }
    uint32_t tw = (uint32_t)(round(w / (double)align_px) * (double)align_px);
    uint32_t th = (uint32_t)(round(h / (double)align_px) * (double)align_px);
    if (tw < align_px) tw = align_px;
    if (th < align_px) th = align_px;
    while ((uint64_t)tw * (uint64_t)th > (uint64_t)max_pixels && (tw > align_px || th > align_px)) {
        if (tw >= th && tw > align_px) tw -= align_px;
        else if (th > align_px) th -= align_px;
        else break;
    }

    size_t rgba_bytes = (size_t)tw * (size_t)th * 4;
    uint8_t *rgba = (uint8_t *)calloc(1, rgba_bytes);
    if (!rgba) return NULL;

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba, tw, th, 8, (size_t)tw * 4, cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(cs);
    if (!ctx) {
        free(rgba);
        return NULL;
    }

    // White background so transparent PNGs / screenshots render cleanly
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, tw, th));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, tw, th), img);
    CGContextRelease(ctx);

    size_t n_px = (size_t)tw * (size_t)th;
    uint8_t *rgb = (uint8_t *)malloc(n_px * 3);
    if (!rgb) {
        free(rgba);
        return NULL;
    }
    for (size_t i = 0; i < n_px; ++i) {
        rgb[i * 3 + 0] = rgba[i * 4 + 0];
        rgb[i * 3 + 1] = rgba[i * 4 + 1];
        rgb[i * 3 + 2] = rgba[i * 4 + 2];
    }
    free(rgba);
    if (out_w) *out_w = tw;
    if (out_h) *out_h = th;
    return rgb;
}

uint8_t *mtl_image_decode_bytes(const uint8_t *data, size_t len, uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h) {
    if (!data || len == 0) return NULL;
    @autoreleasepool {
        CFDataRef cfdata = CFDataCreate(kCFAllocatorDefault, data, (CFIndex)len);
        if (!cfdata) return NULL;
        CGImageSourceRef src = CGImageSourceCreateWithData(cfdata, NULL);
        CFRelease(cfdata);
        if (!src) return NULL;
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return NULL;
        uint8_t *rgb = render_cgimage_rgb(img, align_px, max_pixels, out_w, out_h);
        CGImageRelease(img);
        return rgb;
    }
}

uint8_t *mtl_image_decode_file(const char *path, uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h) {
    if (!path) return NULL;
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path];
        if (!nsPath) return NULL;
        NSData *data = [NSData dataWithContentsOfFile:nsPath];
        if (!data || data.length == 0) return NULL;
        return mtl_image_decode_bytes((const uint8_t *)data.bytes, (size_t)data.length, align_px, max_pixels, out_w, out_h);
    }
}

uint8_t *mtl_image_decode_clipboard(uint32_t align_px, uint32_t max_pixels, uint32_t *out_w, uint32_t *out_h) {
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        if (!pb) return NULL;

        // 1. Direct image data (macOS screenshots / Cmd+C copied image in PNG/TIFF/JPEG)
        NSArray<NSPasteboardType> *imgTypes = @[NSPasteboardTypePNG, NSPasteboardTypeTIFF];
        NSPasteboardType avail = [pb availableTypeFromArray:imgTypes];
        if (avail) {
            NSData *data = [pb dataForType:avail];
            if (data && data.length > 0) {
                uint8_t *rgb = mtl_image_decode_bytes((const uint8_t *)data.bytes, (size_t)data.length, align_px, max_pixels, out_w, out_h);
                if (rgb) return rgb;
            }
        }

        // 2. Fallback: NSImage object on pasteboard (handles WebP, HEIC, etc.)
        NSArray *objs = [pb readObjectsForClasses:@[[NSImage class]] options:nil];
        if (objs && objs.count > 0) {
            NSImage *nsImg = objs[0];
            CGImageRef cgImg = [nsImg CGImageForProposedRect:NULL context:nil hints:nil];
            if (cgImg) {
                return render_cgimage_rgb(cgImg, align_px, max_pixels, out_w, out_h);
            }
        }

        // 3. Fallback: Finder-copied file URL pointing to an image file
        NSArray *urls = [pb readObjectsForClasses:@[[NSURL class]] options:@{NSPasteboardURLReadingFileURLsOnlyKey: @YES}];
        if (urls && urls.count > 0) {
            NSURL *u = urls[0];
            if (u.isFileURL && u.path) {
                return mtl_image_decode_file([u.path UTF8String], align_px, max_pixels, out_w, out_h);
            }
        }
        return NULL;
    }
}

void mtl_image_free(uint8_t *rgb) {
    if (rgb) free(rgb);
}

int mtl_thermal_state(void) {
    @autoreleasepool {
        NSProcessInfoThermalState st = [[NSProcessInfo processInfo] thermalState];
        switch (st) {
            case NSProcessInfoThermalStateNominal:  return 0;
            case NSProcessInfoThermalStateFair:     return 1;
            case NSProcessInfoThermalStateSerious:  return 2;
            case NSProcessInfoThermalStateCritical: return 3;
            default:                                return 0;
        }
    }
}

int mtl_low_power_mode(void) {
    @autoreleasepool {
        if (@available(macOS 12.0, *)) {
            return [[NSProcessInfo processInfo] isLowPowerModeEnabled] ? 1 : 0;
        }
        return 0;
    }
}
