/* metal_qwen4_stub.m — Linker stubs on macOS for Qwen4 BF16 MoE & backward ops. */
#include "young_gpu_qwen4.h"
#include <stddef.h>

int ds4_gpu_qwen4_routed_moe_bf16_tensor(ds4_gpu_tensor *out, const void *model_map,
                                         uint64_t model_size, uint64_t g_off, uint64_t u_off,
                                         uint64_t d_off, const ds4_gpu_tensor *sel,
                                         const ds4_gpu_tensor *w, uint32_t n_expert,
                                         uint32_t k_used, uint32_t in_dim, uint32_t mid_dim,
                                         const ds4_gpu_tensor *x, uint32_t n_tok) {
    (void)out; (void)model_map; (void)model_size; (void)g_off; (void)u_off; (void)d_off;
    (void)sel; (void)w; (void)n_expert; (void)k_used; (void)in_dim; (void)mid_dim;
    (void)x; (void)n_tok;
    return 0;
}

int ds4_gpu_qwen4_bwd_group_rmsnorm_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *g_out,
                                           const ds4_gpu_tensor *x, const void *model_map,
                                           uint64_t model_size, uint64_t weight_offset,
                                           uint32_t n_groups, uint32_t group_dim,
                                           uint32_t n_tok, float eps, int accumulate) {
    (void)gx; (void)g_out; (void)x; (void)model_map; (void)model_size; (void)weight_offset;
    (void)n_groups; (void)group_dim; (void)n_tok; (void)eps; (void)accumulate;
    return 0;
}

int ds4_gpu_qwen4_bwd_hc_silu_div_tensor(ds4_gpu_tensor *g_mid, const ds4_gpu_tensor *mid_raw,
                                         uint64_t n, float div) {
    (void)g_mid; (void)mid_raw; (void)n; (void)div;
    return 0;
}

int ds4_gpu_qwen4_bwd_hc_mix_tensor(ds4_gpu_tensor *g_hn, ds4_gpu_tensor *g_up,
                                    const ds4_gpu_tensor *g_x, const ds4_gpu_tensor *hn,
                                    const ds4_gpu_tensor *up_logits, uint32_t n_hc,
                                    uint32_t embd, uint32_t n_tok) {
    (void)g_hn; (void)g_up; (void)g_x; (void)hn; (void)up_logits;
    (void)n_hc; (void)embd; (void)n_tok;
    return 0;
}

int ds4_gpu_qwen4_bwd_hc_inject_tensor(ds4_gpu_tensor *g_sub, ds4_gpu_tensor *g_inj_raw,
                                       const ds4_gpu_tensor *g_hc, const ds4_gpu_tensor *inj_raw,
                                       const ds4_gpu_tensor *sub, uint32_t n_hc,
                                       uint32_t embd, uint32_t n_tok) {
    (void)g_sub; (void)g_inj_raw; (void)g_hc; (void)inj_raw; (void)sub;
    (void)n_hc; (void)embd; (void)n_tok;
    return 0;
}

int ds4_gpu_qwen4_bwd_ple_gate_tensor(ds4_gpu_tensor *g_qn, const ds4_gpu_tensor *g_gv,
                                      const ds4_gpu_tensor *kn, const ds4_gpu_tensor *qn,
                                      const ds4_gpu_tensor *val, uint32_t n_hc,
                                      uint32_t embd, uint32_t n_tok) {
    (void)g_qn; (void)g_gv; (void)kn; (void)qn; (void)val;
    (void)n_hc; (void)embd; (void)n_tok;
    return 0;
}

int ds4_gpu_qwen4_bwd_ple_conv_add_tensor(ds4_gpu_tensor *g_gv, ds4_gpu_tensor *g_gvn,
                                          const ds4_gpu_tensor *g_hc, const ds4_gpu_tensor *gvn,
                                          const void *model_map, uint64_t model_size,
                                          uint64_t conv_w_off, uint32_t ch, uint32_t dilation,
                                          uint32_t kernel, uint32_t n_tok) {
    (void)g_gv; (void)g_gvn; (void)g_hc; (void)gvn; (void)model_map; (void)model_size;
    (void)conv_w_off; (void)ch; (void)dilation; (void)kernel; (void)n_tok;
    return 0;
}

int ds4_gpu_qwen4_bwd_gdn_conv_silu_tensor(ds4_gpu_tensor *g_in_qkv, const ds4_gpu_tensor *g_out,
                                           const ds4_gpu_tensor *in_qkv, const void *model_map,
                                           uint64_t model_size, uint64_t conv_w_off,
                                           uint32_t ch, uint32_t kernel, uint32_t n_tok) {
    (void)g_in_qkv; (void)g_out; (void)in_qkv; (void)model_map; (void)model_size;
    (void)conv_w_off; (void)ch; (void)kernel; (void)n_tok;
    return 0;
}

int ds4_gpu_qwen4_bwd_gdn_step_tensor(ds4_gpu_tensor *g_qkv_c, ds4_gpu_tensor *g_a,
                                      ds4_gpu_tensor *g_b, ds4_gpu_tensor *g_z,
                                      const ds4_gpu_tensor *g_out, const ds4_gpu_tensor *qkv_c,
                                      const ds4_gpu_tensor *a_raw, const ds4_gpu_tensor *b_raw,
                                      const ds4_gpu_tensor *z_gate, const void *model_map,
                                      uint64_t model_size, uint64_t a_off, uint64_t dt_off,
                                      uint64_t norm_off, uint32_t n_tok, float eps) {
    (void)g_qkv_c; (void)g_a; (void)g_b; (void)g_z; (void)g_out; (void)qkv_c;
    (void)a_raw; (void)b_raw; (void)z_gate; (void)model_map; (void)model_size;
    (void)a_off; (void)dt_off; (void)norm_off; (void)n_tok; (void)eps;
    return 0;
}

int ds4_gpu_qwen4_bwd_qsa_attn_tensor(ds4_gpu_tensor *g_q, ds4_gpu_tensor *g_gate,
                                      ds4_gpu_tensor *g_k, ds4_gpu_tensor *g_v,
                                      const ds4_gpu_tensor *g_out, const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
                                      const ds4_gpu_tensor *gate, const ds4_gpu_tensor *topk,
                                      uint32_t n_tok, uint32_t pos0, uint32_t n_head,
                                      uint32_t n_kv, uint32_t head_dim, uint32_t ratio,
                                      uint32_t ng_budget) {
    (void)g_q; (void)g_gate; (void)g_k; (void)g_v; (void)g_out; (void)q;
    (void)kc; (void)vc; (void)gate; (void)topk; (void)n_tok; (void)pos0;
    (void)n_head; (void)n_kv; (void)head_dim; (void)ratio; (void)ng_budget;
    return 0;
}

int ds4_gpu_qwen4_bwd_qkv_prep_tensor(ds4_gpu_tensor *g_qg_in, ds4_gpu_tensor *g_k_in,
                                      const ds4_gpu_tensor *g_q, const ds4_gpu_tensor *g_gate,
                                      const ds4_gpu_tensor *g_k, const ds4_gpu_tensor *qg_in,
                                      const ds4_gpu_tensor *k_in, const void *model_map,
                                      uint64_t model_size, uint64_t qn_off, uint64_t kn_off,
                                      uint32_t n_tok, uint32_t pos0, uint32_t n_head,
                                      uint32_t n_kv, uint32_t head_dim, uint32_t n_rot,
                                      float rope_theta, float eps) {
    (void)g_qg_in; (void)g_k_in; (void)g_q; (void)g_gate; (void)g_k; (void)qg_in;
    (void)k_in; (void)model_map; (void)model_size; (void)qn_off; (void)kn_off;
    (void)n_tok; (void)pos0; (void)n_head; (void)n_kv; (void)head_dim;
    (void)n_rot; (void)rope_theta; (void)eps;
    return 0;
}

int ds4_gpu_qwen4_bwd_router_tensor(ds4_gpu_tensor *g_logits, const ds4_gpu_tensor *g_rw,
                                    const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                    uint32_t n_tok, uint32_t n_expert, uint32_t k_used) {
    (void)g_logits; (void)g_rw; (void)sel; (void)rw; (void)n_tok; (void)n_expert; (void)k_used;
    return 0;
}

int ds4_gpu_qwen4_bwd_shexp_add_tensor(ds4_gpu_tensor *g_sh_o_raw, ds4_gpu_tensor *g_sh_s,
                                       const ds4_gpu_tensor *g_y, const ds4_gpu_tensor *sg,
                                       const ds4_gpu_tensor *sh_o_raw, uint32_t n_tok,
                                       uint32_t embd) {
    (void)g_sh_o_raw; (void)g_sh_s; (void)g_y; (void)sg; (void)sh_o_raw;
    (void)n_tok; (void)embd;
    return 0;
}

int ds4_gpu_qwen4_bwd_routed_moe_vq4_tensor(ds4_gpu_tensor *gx, ds4_gpu_tensor *gw,
                                            const ds4_gpu_tensor *gy, const ds4_gpu_tensor *x,
                                            const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                            const void *model_map, uint64_t model_size,
                                            uint64_t blob_offset, uint64_t blob_bytes,
                                            uint32_t IN, uint32_t MID, uint32_t OUT,
                                            uint32_t n_total_expert, uint32_t K, float clamp,
                                            uint32_t layer, uint32_t n_tok) {
    (void)gx; (void)gw; (void)gy; (void)x; (void)sel; (void)rw;
    (void)model_map; (void)model_size; (void)blob_offset; (void)blob_bytes;
    (void)IN; (void)MID; (void)OUT; (void)n_total_expert; (void)K; (void)clamp;
    (void)layer; (void)n_tok;
    return 0;
}

void ds4_gpu_qwen4_vq4_cache_bind(const ds4_q4_vq4_cache_slot *slot, int save_mode) { (void)slot; (void)save_mode; }
void ds4_gpu_qwen4_qsa_cache_bind(const ds4_q4_qsa_cache_slot *slot, int save_mode) { (void)slot; (void)save_mode; }
void ds4_gpu_qwen4_gdn_cache_bind(const ds4_q4_gdn_cache_slot *slot, int save_mode) { (void)slot; (void)save_mode; }
