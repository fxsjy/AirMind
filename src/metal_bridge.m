#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"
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
    struct MtlEnc reusable_enc;
    char dev_name[128];
};

struct MtlBuf {
    id<MTLBuffer> buffer;
};

struct MtlPipe {
    id<MTLComputePipelineState> pso;
};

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
        opts.languageVersion = MTLLanguageVersion3_1;

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] MSL compile error:\n%s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        MtlCtx *ctx = (MtlCtx *)calloc(1, sizeof(MtlCtx));
        ctx->device = dev;
        ctx->queue = queue;
        ctx->library = lib;
        const char *name = [[dev name] UTF8String];
        snprintf(ctx->dev_name, sizeof(ctx->dev_name), "%s", name ? name : "Apple GPU");
        return ctx;
    }
}

void mtl_deinit(MtlCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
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
        id<MTLFunction> fn = [ctx->library newFunctionWithName:ns];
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
        id<MTLFunction> fn = [ctx->library newFunctionWithName:ns constantValues:vals error:&err];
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
        id<MTLCommandBuffer> cmd = [ctx->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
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
        double dt = 0.0;
        if (enc->cmd.GPUEndTime > enc->cmd.GPUStartTime) {
            dt = enc->cmd.GPUEndTime - enc->cmd.GPUStartTime;
        }
        enc->enc = nil;
        enc->cmd = nil;
        return dt;
    }
}
