/* cuda_qwen4_bwd_vq4.inc.cu — Qwen4 DQVL v4 (dim=4) routed MoE backward pass (must include after cuda_qwen4_vq4.inc.cu). */

static v41_scratch g_q4bv4_go, g_q4bv4_go16, g_q4bv4_ga, g_q4bv4_gx, g_q4bv4_gh16, g_q4bv4_gu16;

int ds4_gpu_qwen4_bwd_routed_moe_vq4_tensor(ds4_gpu_tensor *gx, ds4_gpu_tensor *gw, const ds4_gpu_tensor *gy,
                                            const ds4_gpu_tensor *x, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                            const void *model_map, uint64_t model_size, uint64_t blob_offset,
                                            uint64_t blob_bytes, uint32_t IN, uint32_t MID, uint32_t OUT,
                                            uint32_t n_total_expert, uint32_t K, float clamp,
                                            uint32_t layer, uint32_t n_tok) {
    if (!gx || !gw || !gy || !x || !sel || !rw || !g_cublas_ready || n_tok == 0 || IN != OUT) return 0;
    if (blob_offset > model_size || blob_bytes > model_size - blob_offset) return 0;
    const uint8_t *bh = (const uint8_t *)model_map + blob_offset;
    if (!ds4vq_blob_ok(bh, (size_t)blob_bytes) || ds4vq_blob_ver(bh) != 4u) return 0;
    const uint8_t *blob = (const uint8_t *)cuda_model_range_ptr(model_map, blob_offset, blob_bytes, "q4 bwd vq4 blob");
    if (!blob) return 0;

    cudaStream_t cs = g_cur_stream ? g_cur_stream : cudaStreamPerThread;
    const uint32_t npair = n_tok * K;
    int32_t *list_h = (int32_t *)malloc((size_t)npair * 4u), *inv_h = (int32_t *)malloc((size_t)npair * 4u);
    uint32_t *cnt_h = (uint32_t *)malloc((size_t)(n_total_expert + 1u) * 4u), *off_h = (uint32_t *)malloc((size_t)(n_total_expert + 1u) * 4u);
    uint32_t nv = 0;
    int ok = list_h && inv_h && cnt_h && off_h &&
             q4_vq4_sort_pairs((const int32_t *)sel->ptr, npair, n_total_expert, cs, list_h, inv_h, cnt_h, off_h, &nv) &&
             cudaMemsetAsync(gw->ptr, 0, (size_t)npair * 4u, cs) == cudaSuccess;
    if (!ok || nv == 0u) {
        free(list_h); free(inv_h); free(cnt_h); free(off_h);
        return ok;
    }

    int *bad = (int *)v41_grow(&g_q4vq4_bad, 4u, "q4 bv4 bad");
    int32_t *dpair = (int32_t *)v41_grow(&g_q4vq4_inv, (uint64_t)nv * 4u, "q4 bv4 pair");
    __nv_bfloat16 *dW1 = (__nv_bfloat16 *)v41_grow(&g_q4vq4_w1, (uint64_t)MID * IN * 2u, "q4 bv4 w1");
    __nv_bfloat16 *dW3 = (__nv_bfloat16 *)v41_grow(&g_q4vq4_w3, (uint64_t)MID * IN * 2u, "q4 bv4 w3");
    __nv_bfloat16 *dW2 = (__nv_bfloat16 *)v41_grow(&g_q4vq4_w2, (uint64_t)OUT * MID * 2u, "q4 bv4 w2");
    __nv_bfloat16 *dXa = (__nv_bfloat16 *)v41_grow(&g_q4vq4_x, (uint64_t)nv * IN * 2u, "q4 bv4 xa");
    float *dHg = (float *)v41_grow(&g_q4vq4_hg, (uint64_t)nv * MID * 4u, "q4 bv4 hg");
    float *dHu = (float *)v41_grow(&g_q4vq4_hu, (uint64_t)nv * MID * 4u, "q4 bv4 hu");
    __nv_bfloat16 *dAe = (__nv_bfloat16 *)v41_grow(&g_q4vq4_ae, (uint64_t)nv * MID * 2u, "q4 bv4 ae");
    float *dOa = (float *)v41_grow(&g_q4vq4_o, (uint64_t)nv * OUT * 4u, "q4 bv4 oa");
    float *dGo = (float *)v41_grow(&g_q4bv4_go, (uint64_t)nv * OUT * 4u, "q4 bv4 go");
    __nv_bfloat16 *dGo16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_go16, (uint64_t)nv * OUT * 2u, "q4 bv4 go16");
    float *dGa = (float *)v41_grow(&g_q4bv4_ga, (uint64_t)nv * MID * 4u, "q4 bv4 ga");
    __nv_bfloat16 *dGh16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_gh16, (uint64_t)nv * MID * 2u, "q4 bv4 gh16");
    __nv_bfloat16 *dGu16 = (__nv_bfloat16 *)v41_grow(&g_q4bv4_gu16, (uint64_t)nv * MID * 2u, "q4 bv4 gu16");
    float *dGx = (float *)v41_grow(&g_q4bv4_gx, (uint64_t)nv * IN * 4u, "q4 bv4 gx");

    ok = bad && dpair && dW1 && dW3 && dW2 && dXa && dHg && dHu && dAe && dOa && dGo && dGo16 && dGa && dGh16 && dGu16 && dGx &&
         cudaMemsetAsync(bad, 0, 4u, cs) == cudaSuccess &&
         cudaMemcpyAsync(dpair, list_h, (size_t)nv * 4u, cudaMemcpyHostToDevice, cs) == cudaSuccess;
    if (ok) {
        bwd_gather_bf16_kernel<<<nv, 256u, 0, cs>>>(dXa, (const float *)x->ptr, dpair, K, IN, NULL);
        bwd_gather_f32_kernel<<<nv, 256u, 0, cs>>>(dGo, (const float *)gy->ptr, dpair, K, OUT, (const float *)rw->ptr);
        const uint64_t nvo = (uint64_t)nv * OUT;
        q4_vq4_f32_to_bf16_kernel<<<(unsigned)((nvo + 255u) / 256u), 256u, 0, cs>>>(dGo16, dGo, nvo);
        ok = cuda_ok(cudaGetLastError(), "q4 bv4 gather");
    }

    (void)cublasSetStream(g_cublas, cs);
    const float *gr_all = (layer < 64u) ? g_v41_gr[layer] : NULL;
    const float one = 1.0f, zero = 0.0f;
    const uint32_t n13 = (MID * (IN >> 2) + 255u) / 256u, n2 = (OUT * (MID >> 2) + 255u) / 256u;
    for (uint32_t e = 0; e < n_total_expert && ok; e++) {
        const uint32_t c = cnt_h[e];
        if (!c) continue;
        const uint64_t o0 = off_h[e], nc_mid = (uint64_t)c * MID;
        q4_vq4_deq_bf16_kernel<<<n13, 256u, 0, cs>>>(dW1, blob, e, 0u, MID, IN, NULL, bad);
        q4_vq4_deq_bf16_kernel<<<n13, 256u, 0, cs>>>(dW3, blob, e, 1u, MID, IN, NULL, bad);
        q4_vq4_deq_bf16_kernel<<<n2, 256u, 0, cs>>>(dW2, blob, e, 2u, OUT, MID, gr_all ? gr_all + (size_t)e * OUT : NULL, bad);
        ok = cuda_ok(cudaGetLastError(), "q4 bv4 deq") &&
             cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)MID, (int)c, (int)IN, &one,
                                    dW1, CUDA_R_16BF, (int)IN, dXa + o0 * IN, CUDA_R_16BF, (int)IN, &zero,
                                    dHg + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 f w1") &&
             cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)MID, (int)c, (int)IN, &one,
                                    dW3, CUDA_R_16BF, (int)IN, dXa + o0 * IN, CUDA_R_16BF, (int)IN, &zero,
                                    dHu + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 f w3");
        if (ok) {
            q4_vq4_pf_swiglu_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dAe + o0 * MID, dHg + o0 * MID, dHu + o0 * MID, nc_mid);
            ok = cuda_ok(cudaGetLastError(), "q4 bv4 f swiglu") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)OUT, (int)c, (int)MID, &one,
                                        dW2, CUDA_R_16BF, (int)MID, dAe + o0 * MID, CUDA_R_16BF, (int)MID, &zero,
                                        dOa + o0 * OUT, CUDA_R_32F, (int)OUT, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 f w2") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)MID, (int)c, (int)OUT, &one,
                                        dW2, CUDA_R_16BF, (int)MID, dGo16 + o0 * OUT, CUDA_R_16BF, (int)OUT, &zero,
                                        dGa + o0 * MID, CUDA_R_32F, (int)MID, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 b w2");
        }
        if (ok) {
            bwd_swiglu_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dHg + o0 * MID, dHu + o0 * MID, dGa + o0 * MID, dHg + o0 * MID, dHu + o0 * MID, nc_mid, clamp);
            q4_vq4_f32_to_bf16_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dGh16 + o0 * MID, dHg + o0 * MID, nc_mid);
            q4_vq4_f32_to_bf16_kernel<<<(unsigned)((nc_mid + 255u) / 256u), 256u, 0, cs>>>(dGu16 + o0 * MID, dHu + o0 * MID, nc_mid);
            ok = cuda_ok(cudaGetLastError(), "q4 bv4 b swiglu") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)IN, (int)c, (int)MID, &one,
                                        dW1, CUDA_R_16BF, (int)IN, dGh16 + o0 * MID, CUDA_R_16BF, (int)MID, &zero,
                                        dGx + o0 * IN, CUDA_R_32F, (int)IN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 b w1") &&
                 cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, (int)IN, (int)c, (int)MID, &one,
                                        dW3, CUDA_R_16BF, (int)IN, dGu16 + o0 * MID, CUDA_R_16BF, (int)MID, &one,
                                        dGx + o0 * IN, CUDA_R_32F, (int)IN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "q4 bv4 b w3");
        }
    }
    if (ok) {
        bwd_rowdot_kernel<<<nv, 256u, 0, cs>>>((float *)gw->ptr, (const float *)gy->ptr, dOa, dpair, K, OUT);
        ok = cuda_ok(cudaGetLastError(), "q4 bv4 gw") &&
             bwd_scatter_dispatch((float *)gx->ptr, dGx, dpair, list_h, K, IN, n_tok, nv, layer, cs);
    }
    int bad_h = 0;
    if (ok) ok = cudaMemcpyAsync(&bad_h, bad, 4u, cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
                 cudaStreamSynchronize(cs) == cudaSuccess && bad_h == 0;
    free(list_h); free(inv_h); free(cnt_h); free(off_h);
    return ok;
}
