/* ds4_gpu_qwen4.h — CUDA / Metal backend contract for Qwen4-35B-A3B primitives. */
#ifndef DS4_GPU_QWEN4_H
#define DS4_GPU_QWEN4_H

#include "young_gpu_core.h"

#ifdef __cplusplus
extern "C" {
#endif

int ds4_gpu_qwen4_embed_bf16_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens,
                                    const void *model_map, uint64_t model_size,
                                    uint64_t weight_offset, uint64_t n_vocab,
                                    uint32_t n_tok, uint64_t dim);

int ds4_gpu_qwen4_group_rmsnorm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                       const void *model_map, uint64_t model_size,
                                       uint64_t weight_offset, uint32_t n_groups,
                                       uint32_t group_dim, uint32_t n_tok, float eps, int round_bf16);

int ds4_gpu_qwen4_hc_silu_div_tensor(ds4_gpu_tensor *mid, uint64_t n, float div);

int ds4_gpu_qwen4_hc_mix_tensor(ds4_gpu_tensor *x_out, const ds4_gpu_tensor *hn,
                                const ds4_gpu_tensor *up_logits, uint32_t n_hc,
                                uint32_t embd, uint32_t n_tok);

int ds4_gpu_qwen4_hc_inject_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *inj_raw,
                                   const ds4_gpu_tensor *sub, uint32_t n_hc,
                                   uint32_t embd, uint32_t n_tok);

int ds4_gpu_qwen4_ple_gate_tensor(ds4_gpu_tensor *gv, const ds4_gpu_tensor *kn,
                                  const ds4_gpu_tensor *qn, const ds4_gpu_tensor *val,
                                  uint32_t n_hc, uint32_t embd, uint32_t n_tok);

int ds4_gpu_qwen4_ple_conv_add_tensor(ds4_gpu_tensor *hc, ds4_gpu_tensor *hist,
                                      const ds4_gpu_tensor *gvn, const ds4_gpu_tensor *gv,
                                      const void *model_map, uint64_t model_size,
                                      uint64_t conv_w_off, uint32_t ch, uint32_t dilation,
                                      uint32_t kernel, uint32_t n_tok);

int ds4_gpu_qwen4_gdn_conv_silu_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *hist,
                                       const ds4_gpu_tensor *in_qkv, const void *model_map,
                                       uint64_t model_size, uint64_t conv_w_off,
                                       uint32_t ch, uint32_t kernel, uint32_t n_tok);

int ds4_gpu_qwen4_gdn_step_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *S_state,
                                  const ds4_gpu_tensor *qkv_c, const ds4_gpu_tensor *a_raw,
                                  const ds4_gpu_tensor *b_raw, const ds4_gpu_tensor *z_gate,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t a_off, uint64_t dt_off, uint64_t norm_off,
                                  uint32_t n_tok, float eps);
int ds4_gpu_qwen4_gdn_step_verify_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *S_in,
                                          ds4_gpu_tensor *S_out, ds4_gpu_tensor *save_qkv,
                                          ds4_gpu_tensor *save_a, ds4_gpu_tensor *save_b,
                                          const ds4_gpu_tensor *qkv_c, const ds4_gpu_tensor *a_raw,
                                          const ds4_gpu_tensor *b_raw, const ds4_gpu_tensor *z_gate,
                                          const void *model_map, uint64_t model_size,
                                          uint64_t a_off, uint64_t dt_off, uint64_t norm_off,
                                          uint32_t n_tok, float eps);
int ds4_gpu_qwen4_gdn_replay_tensor(ds4_gpu_tensor *S_out, const ds4_gpu_tensor *S_in,
                                      const ds4_gpu_tensor *save_qkv, const ds4_gpu_tensor *save_a,
                                      const ds4_gpu_tensor *save_b, const void *model_map,
                                      uint64_t model_size, uint64_t a_off, uint64_t dt_off,
                                      uint32_t accept, float eps);

typedef struct {
    const ds4_gpu_tensor *pos_dev; /* [len * 3] int32 (T,H,W) per prompt KV pos; NULL when text-only */
    uint32_t len;                  /* prompt length np covered by pos_dev; 0 when inactive */
    int32_t  delta;                /* signed offset for kv_pos >= len: rpos = (int32_t)kv_pos + delta */
} ds4_q4_mrope;

int ds4_gpu_qwen4_qkv_prep_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *g,
                                  ds4_gpu_tensor *kc, ds4_gpu_tensor *vc,
                                  const ds4_gpu_tensor *qg_in, const ds4_gpu_tensor *k_in,
                                  const ds4_gpu_tensor *v_in, const void *model_map,
                                  uint64_t model_size, uint64_t qn_off, uint64_t kn_off,
                                  uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                  uint32_t n_head, uint32_t n_kv, uint32_t head_dim, uint32_t n_rot,
                                  float rope_theta, float eps, const ds4_q4_mrope *mrope);

int ds4_gpu_qwen4_indexer_prep_tensor(ds4_gpu_tensor *iq, ds4_gpu_tensor *ikc,
                                      ds4_gpu_tensor *ik_rem, const ds4_gpu_tensor *iq_in,
                                      const ds4_gpu_tensor *ik_in, const void *model_map,
                                      uint64_t model_size, uint64_t iqn_off, uint64_t ikn_off,
                                      uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                      uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                      uint32_t n_rot, float rope_theta, float eps,
                                      const ds4_q4_mrope *mrope);

int ds4_gpu_qwen4_qsa_attn_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *scores,
                                  ds4_gpu_tensor *topk, const ds4_gpu_tensor *q,
                                  const ds4_gpu_tensor *iq, const ds4_gpu_tensor *kc,
                                  const ds4_gpu_tensor *vc, const ds4_gpu_tensor *ikc,
                                  const ds4_gpu_tensor *gate, uint32_t n_tok, uint32_t pos0,
                                  const ds4_gpu_tensor *pos_dev, uint32_t pos_cap,
                                  uint32_t n_head, uint32_t n_kv, uint32_t head_dim,
                                  uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                  uint32_t ng_budget);

int ds4_gpu_qwen4_set_rb_override(uint32_t layer, const float *host_delta, uint32_t n_expert);

int ds4_gpu_qwen4_router_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights,
                                const ds4_gpu_tensor *logits, uint32_t layer,
                                uint32_t n_tok, uint32_t n_expert, uint32_t k_used);

int ds4_gpu_qwen4_routed_moe_bf16_tensor(ds4_gpu_tensor *out, const void *model_map,
                                         uint64_t model_size, uint64_t g_off, uint64_t u_off,
                                         uint64_t d_off, const ds4_gpu_tensor *sel,
                                         const ds4_gpu_tensor *w, uint32_t n_expert,
                                         uint32_t k_used, uint32_t in_dim, uint32_t mid_dim,
                                         const ds4_gpu_tensor *x, uint32_t n_tok);

int ds4_gpu_qwen4_shexp_add_tensor(ds4_gpu_tensor *moe_out, const ds4_gpu_tensor *sg,
                                   ds4_gpu_tensor *sh_o, uint32_t n_tok, uint32_t embd);

int ds4_gpu_qwen4_qsa_attn_fixed_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *topk,
                                        const ds4_gpu_tensor *q, const ds4_gpu_tensor *kc,
                                        const ds4_gpu_tensor *vc, const ds4_gpu_tensor *gate,
                                        uint32_t n_tok, uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                        uint32_t pos_cap, uint32_t n_head, uint32_t n_kv,
                                        uint32_t head_dim, uint32_t ratio, uint32_t ng_budget);
int ds4_gpu_qwen4_graph_scratch_prepare(uint32_t max_pos);

int ds4_gpu_qwen4_hc_down_inj_tensor(ds4_gpu_tensor *hc_mid, ds4_gpu_tensor *hc_inj,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t wdown_off, uint64_t winj_off,
                                     const ds4_gpu_tensor *hn, uint32_t in_dim,
                                     uint32_t lowrank, uint32_t n_hc, uint32_t n_tok);
int ds4_gpu_qwen4_hc_up_mix_tensor(ds4_gpu_tensor *x_out, const void *model_map, uint64_t model_size,
                                   uint64_t wup_off, const ds4_gpu_tensor *hc_mid,
                                   const ds4_gpu_tensor *hn, uint32_t embd, uint32_t n_tok);
int ds4_gpu_qwen4_gdn_ab_bf16_tensor(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t wa_off, uint64_t wb_off,
                                     const ds4_gpu_tensor *x, uint32_t in_dim,
                                     uint32_t out_a_dim, uint32_t out_b_dim, uint32_t n_tok);
int ds4_gpu_qwen4_q4k_shexp_gu_swiglu_tensor(ds4_gpu_tensor *sh_h, const void *model_map, uint64_t model_size,
                                             uint64_t wg_off, uint64_t wu_off,
                                             const ds4_gpu_tensor *x, uint32_t in_dim, uint32_t sff, uint32_t n_tok);
int ds4_gpu_qwen4_shexp_gate_add_bf16_tensor(ds4_gpu_tensor *moe_out, ds4_gpu_tensor *sh_o,
                                             const void *model_map, uint64_t model_size,
                                             uint64_t wgate_off, const ds4_gpu_tensor *x, uint32_t embd, uint32_t n_tok);
int ds4_gpu_qwen4_matmul_bf16_round_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                           uint64_t w_off, uint64_t in_dim, uint64_t out_dim,
                                           const ds4_gpu_tensor *x, uint32_t n_tok);
int ds4_gpu_qwen4_mtp_fuse_add_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *fe,
                                      uint32_t n_tok, uint32_t n_hc, uint32_t embd);
int ds4_gpu_qwen4_conv_save_tensor(ds4_gpu_tensor *save, const ds4_gpu_tensor *hist,
                                   const ds4_gpu_tensor *src, uint32_t hlen,
                                   uint32_t ch, uint32_t n_tok, int round_src);
int ds4_gpu_qwen4_conv_restore_tensor(ds4_gpu_tensor *hist, const ds4_gpu_tensor *save,
                                      uint32_t hlen, uint32_t ch, uint32_t accept);
int ds4_gpu_qwen4_indexer_prep_verify_tensor(ds4_gpu_tensor *iq, ds4_gpu_tensor *ikc,
                                             ds4_gpu_tensor *ik_rem, ds4_gpu_tensor *ik_rem_save,
                                             const ds4_gpu_tensor *iq_in, const ds4_gpu_tensor *ik_in,
                                             const void *model_map, uint64_t model_size,
                                             uint64_t iqn_off, uint64_t ikn_off, uint32_t n_tok,
                                             uint32_t pos0, const ds4_gpu_tensor *pos_dev,
                                             uint32_t idx_heads, uint32_t idx_dim, uint32_t ratio,
                                             uint32_t n_rot, float rope_theta, float eps,
                                             const ds4_q4_mrope *mrope);
int ds4_gpu_qwen4_layer_norm_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                                        const ds4_gpu_tensor *w, const ds4_gpu_tensor *b,
                                        uint32_t dim, uint32_t n_tok, float eps);
int ds4_gpu_qwen4_gelu_tanh_tensor(ds4_gpu_tensor *x, uint64_t n);
int ds4_gpu_qwen4_vis_pos_embed_add_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *pos_tbl,
                                           uint32_t n_h, uint32_t n_w, uint32_t dim,
                                           uint32_t base_grid, uint32_t merge);
int ds4_gpu_qwen4_vis_rope_tensor(ds4_gpu_tensor *qkv, uint32_t n_tok, uint32_t n_w,
                                  uint32_t n_head, uint32_t head_dim, uint32_t merge,
                                  float theta);
int ds4_gpu_qwen4_idx_rem_restore_tensor(ds4_gpu_tensor *ik_rem, const ds4_gpu_tensor *ik_rem_save,
                                         uint32_t pos0, uint32_t accept, uint32_t ratio, uint32_t idx_dim);
int ds4_gpu_qwen4_argmax_prob_tensor(ds4_gpu_tensor *out_am, const ds4_gpu_tensor *logits,
                                     uint32_t row, uint32_t n_vocab);

/* Backward pass primitives for Qwen4-35B-A3B. */
int ds4_gpu_qwen4_bwd_group_rmsnorm_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *g_out,
                                           const ds4_gpu_tensor *x, const void *model_map,
                                           uint64_t model_size, uint64_t weight_offset,
                                           uint32_t n_groups, uint32_t group_dim,
                                           uint32_t n_tok, float eps, int accumulate);

int ds4_gpu_qwen4_bwd_hc_silu_div_tensor(ds4_gpu_tensor *g_mid, const ds4_gpu_tensor *mid_raw,
                                         uint64_t n, float div);

int ds4_gpu_qwen4_bwd_hc_mix_tensor(ds4_gpu_tensor *g_hn, ds4_gpu_tensor *g_up,
                                    const ds4_gpu_tensor *g_x, const ds4_gpu_tensor *hn,
                                    const ds4_gpu_tensor *up_logits, uint32_t n_hc,
                                    uint32_t embd, uint32_t n_tok);

int ds4_gpu_qwen4_bwd_hc_inject_tensor(ds4_gpu_tensor *g_sub, ds4_gpu_tensor *g_inj_raw,
                                       const ds4_gpu_tensor *g_hc, const ds4_gpu_tensor *inj_raw,
                                       const ds4_gpu_tensor *sub, uint32_t n_hc,
                                       uint32_t embd, uint32_t n_tok);

int ds4_gpu_qwen4_bwd_ple_gate_tensor(ds4_gpu_tensor *g_qn, const ds4_gpu_tensor *g_gv,
                                      const ds4_gpu_tensor *kn, const ds4_gpu_tensor *qn,
                                      const ds4_gpu_tensor *val, uint32_t n_hc,
                                      uint32_t embd, uint32_t n_tok);

int ds4_gpu_qwen4_bwd_ple_conv_add_tensor(ds4_gpu_tensor *g_gv, ds4_gpu_tensor *g_gvn,
                                          const ds4_gpu_tensor *g_hc, const ds4_gpu_tensor *gvn,
                                          const void *model_map, uint64_t model_size,
                                          uint64_t conv_w_off, uint32_t ch, uint32_t dilation,
                                          uint32_t kernel, uint32_t n_tok);

int ds4_gpu_qwen4_bwd_gdn_conv_silu_tensor(ds4_gpu_tensor *g_in_qkv, const ds4_gpu_tensor *g_out,
                                           const ds4_gpu_tensor *in_qkv, const void *model_map,
                                           uint64_t model_size, uint64_t conv_w_off,
                                           uint32_t ch, uint32_t kernel, uint32_t n_tok);

int ds4_gpu_qwen4_bwd_gdn_step_tensor(ds4_gpu_tensor *g_qkv_c, ds4_gpu_tensor *g_a,
                                      ds4_gpu_tensor *g_b, ds4_gpu_tensor *g_z,
                                      const ds4_gpu_tensor *g_out, const ds4_gpu_tensor *qkv_c,
                                      const ds4_gpu_tensor *a_raw, const ds4_gpu_tensor *b_raw,
                                      const ds4_gpu_tensor *z_gate, const void *model_map,
                                      uint64_t model_size, uint64_t a_off, uint64_t dt_off,
                                      uint64_t norm_off, uint32_t n_tok, float eps);

int ds4_gpu_qwen4_bwd_qsa_attn_tensor(ds4_gpu_tensor *g_q, ds4_gpu_tensor *g_gate,
                                      ds4_gpu_tensor *g_k, ds4_gpu_tensor *g_v,
                                      const ds4_gpu_tensor *g_out, const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
                                      const ds4_gpu_tensor *gate, const ds4_gpu_tensor *topk,
                                      uint32_t n_tok, uint32_t pos0, uint32_t n_head,
                                      uint32_t n_kv, uint32_t head_dim, uint32_t ratio,
                                      uint32_t ng_budget);

int ds4_gpu_qwen4_bwd_qkv_prep_tensor(ds4_gpu_tensor *g_qg_in, ds4_gpu_tensor *g_k_in,
                                      const ds4_gpu_tensor *g_q, const ds4_gpu_tensor *g_gate,
                                      const ds4_gpu_tensor *g_k, const ds4_gpu_tensor *qg_in,
                                      const ds4_gpu_tensor *k_in, const void *model_map,
                                      uint64_t model_size, uint64_t qn_off, uint64_t kn_off,
                                      uint32_t n_tok, uint32_t pos0, uint32_t n_head,
                                      uint32_t n_kv, uint32_t head_dim, uint32_t n_rot,
                                      float rope_theta, float eps);

int ds4_gpu_qwen4_router_fixed_tensor(ds4_gpu_tensor *weights, const ds4_gpu_tensor *sel,
                                      const ds4_gpu_tensor *logits, uint32_t n_tok,
                                      uint32_t n_expert, uint32_t k_used);

int ds4_gpu_qwen4_bwd_router_tensor(ds4_gpu_tensor *g_logits, const ds4_gpu_tensor *g_rw,
                                    const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                    uint32_t n_tok, uint32_t n_expert, uint32_t k_used);

int ds4_gpu_qwen4_bwd_shexp_add_tensor(ds4_gpu_tensor *g_sh_o_raw, ds4_gpu_tensor *g_sh_s,
                                       const ds4_gpu_tensor *g_y, const ds4_gpu_tensor *sg,
                                       const ds4_gpu_tensor *sh_o_raw, uint32_t n_tok,
                                       uint32_t embd);

int ds4_gpu_qwen4_routed_moe_vq4_tensor(ds4_gpu_tensor *out, const void *model_map,
                                        uint64_t model_size, uint64_t blob_offset,
                                        uint64_t blob_bytes, uint32_t IN, uint32_t MID,
                                        uint32_t OUT, const ds4_gpu_tensor *sel,
                                        const ds4_gpu_tensor *w, uint32_t n_expert,
                                        uint32_t k_used, const ds4_gpu_tensor *x,
                                        uint32_t layer, uint32_t n_tok);

int ds4_gpu_qwen4_bwd_routed_moe_vq4_tensor(ds4_gpu_tensor *gx, ds4_gpu_tensor *gw,
                                            const ds4_gpu_tensor *gy, const ds4_gpu_tensor *x,
                                            const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                            const void *model_map, uint64_t model_size,
                                            uint64_t blob_offset, uint64_t blob_bytes,
                                            uint32_t IN, uint32_t MID, uint32_t OUT,
                                            uint32_t n_total_expert, uint32_t K, float clamp,
                                            uint32_t layer, uint32_t n_tok);

typedef struct {
    ds4_gpu_tensor *hg16;   /* [npair, MID] bf16 */
    ds4_gpu_tensor *hu16;   /* [npair, MID] bf16 */
    ds4_gpu_tensor *oa16;   /* [npair, OUT] bf16 */
    ds4_gpu_tensor *list;   /* [npair] i32 */
    ds4_gpu_tensor *inv;    /* [npair] i32 */
    ds4_gpu_tensor *items;  /* [max_items] 12B */
    ds4_gpu_tensor *nv;     /* [2] u32: {nv, n_items} */
    uint32_t valid_tok;
} ds4_q4_vq4_cache_slot;

typedef struct {
    ds4_gpu_tensor *lse;    /* [n_tok, n_head] f32 */
    ds4_gpu_tensor *ad16;   /* [n_tok, n_head * hd] bf16 */
} ds4_q4_qsa_cache_slot;

typedef struct {
    ds4_gpu_tensor *ckpt;   /* [nc, 32, 16384] f32 */
    ds4_gpu_tensor *q;      /* [32, n_tok, 128] f32 */
    ds4_gpu_tensor *kdec;   /* [32, n_tok, 128] f32 */
    ds4_gpu_tensor *w;      /* [32, n_tok, 128] f32 */
    ds4_gpu_tensor *u;      /* [32, n_tok, 128] f32 */
    ds4_gpu_tensor *vnew;   /* [32, n_tok, 128] f32 */
    ds4_gpu_tensor *oi;     /* [32, n_tok, 128] f32 */
    ds4_gpu_tensor *g;      /* [32, nc, 32] f32 */
} ds4_q4_gdn_cache_slot;

void ds4_gpu_qwen4_vq4_cache_bind(const ds4_q4_vq4_cache_slot *slot, int save_mode);
void ds4_gpu_qwen4_qsa_cache_bind(const ds4_q4_qsa_cache_slot *slot, int save_mode);
void ds4_gpu_qwen4_gdn_cache_bind(const ds4_q4_gdn_cache_slot *slot, int save_mode);

/* Q4RS v1 single-file sidecar ops: per-expert bias b[e], Attn/GDN output LoRA, 40-layer Router-KL. */
int ds4_gpu_qwen4_set_be_override(uint32_t layer, const float *host_be, uint32_t n_expert, uint32_t embd);
int ds4_gpu_qwen4_update_be_tensor(uint32_t layer, const ds4_gpu_tensor *be, uint32_t n_expert, uint32_t embd);
int ds4_gpu_qwen4_be_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                  uint32_t layer, uint32_t n_tok, uint32_t n_expert,
                                  uint32_t k_used, uint32_t embd);
int ds4_gpu_qwen4_bwd_be_bind(uint32_t layer, ds4_gpu_tensor *g_be);
int ds4_gpu_qwen4_bwd_be_tensor(ds4_gpu_tensor *g_rw, const ds4_gpu_tensor *g_y,
                                const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                uint32_t layer, uint32_t n_tok, uint32_t n_expert,
                                uint32_t k_used, uint32_t embd);

int ds4_gpu_qwen4_set_attn_amp(uint32_t layer, const float *host_A, const float *host_B,
                               uint32_t in_dim, uint32_t out_dim, uint32_t K);
int ds4_gpu_qwen4_update_attn_amp_tensors(uint32_t layer, const ds4_gpu_tensor *A, const ds4_gpu_tensor *B,
                                          uint32_t in_dim, uint32_t out_dim, uint32_t K);
int ds4_gpu_qwen4_attn_amp_apply_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x, uint32_t layer,
                                        uint32_t n_tok, uint32_t in_dim, uint32_t out_dim, int use_f32);
int ds4_gpu_qwen4_bwd_attn_amp_bind(uint32_t layer, ds4_gpu_tensor *gA, ds4_gpu_tensor *gB);
int ds4_gpu_qwen4_bwd_attn_amp_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *gy, const ds4_gpu_tensor *x,
                                      uint32_t layer, uint32_t n_tok, uint32_t in_dim, uint32_t out_dim);

int ds4_gpu_qwen4_router_kl_tensor(ds4_gpu_tensor *g_glog, const ds4_gpu_tensor *glog,
                                   const ds4_gpu_tensor *rt_ids, const ds4_gpu_tensor *rt_p16,
                                   uint32_t row0, uint32_t m, uint32_t n_expert, uint32_t rk,
                                   float scale, double *loss_out);
int ds4_gpu_qwen4_router_topk_u8f16_tensor(ds4_gpu_tensor *out_rows, const ds4_gpu_tensor *glog,
                                           uint32_t n_tok, uint32_t n_expert, uint32_t rk);

/* Q4RS v2/v3 ops: fast BF16 routed MoE amp S[NE][K], 40L explicit router LoRA+bias, exit LoRA+diag. */
int ds4_gpu_qwen4_amp_route_apply_bf16_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *x,
                                              const ds4_gpu_tensor *A16, const ds4_gpu_tensor *B16,
                                              const ds4_gpu_tensor *S, const ds4_gpu_tensor *sel,
                                              const ds4_gpu_tensor *rw, ds4_gpu_tensor *T,
                                              uint32_t n_tok, uint32_t D, uint32_t K,
                                              uint32_t NU, uint32_t NE);
int ds4_gpu_qwen4_bwd_amp_s_bind(uint32_t layer, ds4_gpu_tensor *gS);
int ds4_gpu_qwen4_bwd_amp_route_tensor(ds4_gpu_tensor *gA, ds4_gpu_tensor *gB, ds4_gpu_tensor *gx,
                                       ds4_gpu_tensor *g_rw, const ds4_gpu_tensor *gy,
                                       const ds4_gpu_tensor *x, const ds4_gpu_tensor *A,
                                       const ds4_gpu_tensor *B, const ds4_gpu_tensor *S,
                                       const ds4_gpu_tensor *sel, const ds4_gpu_tensor *rw,
                                       ds4_gpu_tensor *T, ds4_gpu_tensor *gT, uint32_t layer,
                                       uint32_t n_tok, uint32_t D, uint32_t K,
                                       uint32_t NU, uint32_t NE);

int ds4_gpu_qwen4_set_rt_amp(uint32_t layer, const float *host_A, const float *host_B,
                             const float *host_b, uint32_t in_dim, uint32_t out_dim, uint32_t K);
int ds4_gpu_qwen4_update_rt_amp_tensors(uint32_t layer, const ds4_gpu_tensor *A,
                                        const ds4_gpu_tensor *B, const ds4_gpu_tensor *b,
                                        uint32_t in_dim, uint32_t out_dim, uint32_t K);
int ds4_gpu_qwen4_rt_amp_apply_tensor(ds4_gpu_tensor *glog, const ds4_gpu_tensor *xn, uint32_t layer,
                                      uint32_t n_tok, uint32_t in_dim, uint32_t out_dim, int use_f32);
int ds4_gpu_qwen4_bwd_rt_amp_bind(uint32_t layer, ds4_gpu_tensor *gA, ds4_gpu_tensor *gB, ds4_gpu_tensor *gb);
int ds4_gpu_qwen4_bwd_rt_amp_tensor(ds4_gpu_tensor *gx, const ds4_gpu_tensor *g_glog,
                                    const ds4_gpu_tensor *xn, uint32_t layer,
                                    uint32_t n_tok, uint32_t in_dim, uint32_t out_dim);

int ds4_gpu_qwen4_set_exit_amp(const float *host_dg, const float *host_A, const float *host_B,
                               uint32_t embd, uint32_t K);
int ds4_gpu_qwen4_update_exit_amp_tensors(const ds4_gpu_tensor *dg, const ds4_gpu_tensor *A,
                                          const ds4_gpu_tensor *B, uint32_t embd, uint32_t K);
int ds4_gpu_qwen4_exit_amp_apply_tensor(ds4_gpu_tensor *xn, uint32_t n_tok, uint32_t embd, int use_f32);
int ds4_gpu_qwen4_bwd_exit_amp_bind(ds4_gpu_tensor *g_dg, ds4_gpu_tensor *gA, ds4_gpu_tensor *gB);
int ds4_gpu_qwen4_bwd_exit_amp_tensor(ds4_gpu_tensor *g_xn, const ds4_gpu_tensor *xn_raw,
                                      uint32_t n_tok, uint32_t embd);

#ifdef __cplusplus
}
#endif
#endif
