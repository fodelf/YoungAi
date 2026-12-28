/* core_qwen4.h — Qwen4-35B-A3B engine state, PLE table context, and forward entrypoints. */
#ifndef DS4_CORE_QWEN4_H
#define DS4_CORE_QWEN4_H

#include "core_v41.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds4_qwen4_ple_hf ds4_qwen4_ple_hf;

typedef struct {
    ds4_tensor *hc_attn_norm, *hc_attn_w_down, *hc_attn_w_up, *hc_attn_inj;
    ds4_tensor *hc_ffn_norm, *hc_ffn_w_down, *hc_ffn_w_up, *hc_ffn_inj;
    ds4_tensor *ssm_in, *ssm_gate, *ssm_alpha, *ssm_beta, *ssm_conv1d, *ssm_a, *ssm_dt_bias, *ssm_norm, *ssm_out;
    ds4_tensor *q, *k, *v, *q_norm, *k_norm, *o;
    ds4_tensor *idx_q, *idx_k, *idx_q_norm, *idx_k_norm;
    ds4_tensor *ffn_gate_shexp_gate, *exps_vq;
    ds4_tensor *ple_k, *ple_v, *ple_k_norm, *ple_q_norm, *ple_conv, *ple_conv_norm;
} ds4_qwen4_layer_weights;

typedef struct {
    int ready;
    ds4_tensor *pre_fc_norm_embd, *pre_fc_norm_hidden;
    ds4_tensor *fc_embd, *fc_hidden;
    ds4_tensor *out_hc_norm, *out_hc_w_down, *out_hc_w_up;
    ds4_qwen4_layer_weights ql;
    ds4_layer_weights l;
} ds4_qwen4_mtp_weights;

typedef struct {
    ds4_tensor *out_hc_norm, *out_hc_w_down, *out_hc_w_up;
    ds4_qwen4_layer_weights layer[DS4_MAX_LAYER];
    ds4_qwen4_mtp_weights mtp;
} ds4_qwen4_weights;

extern ds4_qwen4_weights g_ds4_q4_weights;

#ifndef DS4_NO_GPU
typedef struct ds4_qwen4_state {
    uint32_t cap_tok, ctx, kv_cap;
    /* Shared dense buffers inside ds4_v41_state are aliased here for convenience; owned buffers: */
    ds4_gpu_tensor *hn;        /* [cap, hc * E] f32 */
    ds4_gpu_tensor *hc_mid;    /* [cap, hc_lowrank] f32 */
    ds4_gpu_tensor *hc_mix;    /* [cap, hc * E] f32 */
    ds4_gpu_tensor *hc_inj;    /* [cap, hc] f32 */
    ds4_gpu_tensor *sub;       /* [cap, E] f32 (attn / mlp sublayer output) */
    ds4_gpu_tensor *moe_lo;    /* [cap, NE] f32 */
    ds4_gpu_tensor *sh_g;      /* [cap, moe_ff] f32 */
    ds4_gpu_tensor *sh_u;      /* [cap, moe_ff] f32 */
    ds4_gpu_tensor *sh_h;      /* [cap, moe_ff] f32 */
    ds4_gpu_tensor *sh_s;      /* [cap, 1] f32 */
    ds4_gpu_tensor *sh_o;      /* [cap, E] f32 */
    /* GDN scratch ([cap, ...]) */
    ds4_gpu_tensor *gdn_qkv;   /* [cap, 8192] f32 */
    ds4_gpu_tensor *gdn_qkv_c; /* [cap, 8192] f32 */
    ds4_gpu_tensor *gdn_z;     /* [cap, 4096] f32 */
    ds4_gpu_tensor *gdn_a;     /* [cap, 32] f32 */
    ds4_gpu_tensor *gdn_b;     /* [cap, 32] f32 */
    ds4_gpu_tensor *gdn_o;     /* [cap, 4096] f32 */
    /* QSA scratch */
    ds4_gpu_tensor *qsa_qg;    /* [cap, 8192] f32 */
    ds4_gpu_tensor *qsa_k;     /* [cap, 512] f32 */
    ds4_gpu_tensor *qsa_v;     /* [cap, 512] f32 */
    ds4_gpu_tensor *qsa_q;     /* [cap, 4096] f32 */
    ds4_gpu_tensor *qsa_g;     /* [cap, 4096] f32 */
    ds4_gpu_tensor *qsa_iq;    /* [cap, 512] f32 */
    ds4_gpu_tensor *qsa_ik;    /* [cap, 128] f32 */
    ds4_gpu_tensor *qsa_ik_g;  /* [cap / 4 + 2, 128] bf16 (group compressed keys) */
    ds4_gpu_tensor *qsa_iscr;  /* [cap, max_groups] f32 */
    ds4_gpu_tensor *qsa_topk;  /* [cap, idx_budget / idx_compress_ratio] i32 */
    ds4_gpu_tensor *qsa_o;     /* [cap, 4096] f32 */
    /* PLE scratch + state (single layer g_ds4_qwen4.ple_layer) */
    ds4_gpu_tensor *ple_emb;   /* [cap, ple_dim] f32 */
    ds4_gpu_tensor *ple_k;     /* [cap, hc * E] f32 */
    ds4_gpu_tensor *ple_kn;    /* [cap, hc * E] f32 */
    ds4_gpu_tensor *ple_v;     /* [cap, ple_dim] f32 */
    ds4_gpu_tensor *ple_qn;    /* [cap, hc * E] f32 */
    ds4_gpu_tensor *ple_gv;    /* [cap, hc * E] f32 */
    ds4_gpu_tensor *ple_gvn;   /* [cap, hc * E] f32 */
    ds4_gpu_tensor *ple_conv;  /* [cap, hc * E] f32 */
    ds4_gpu_tensor *ple_hist;  /* [(conv_kernel - 1) * conv_dilation, hc * E] f32 (9 rows) */
    ds4_gpu_tensor *ple_raw;   /* [cap * 16 * 72] u8 host/dev transfer for IQ4_NL */
    float          *ple_host_pin;/* pinned host [cap, ple_dim] f32 assembled PLE row */
    int64_t        *ple_rows;  /* host [cap * 16] i64 hashed row ids */
    uint8_t        *ple_bounce;/* host bounce buffer [cap * 16 * 72] u8 */
    const uint8_t  *ple_map;   /* process-cached mmap base of .engram4 */
    size_t          ple_map_bytes;
    int             ple_mode;  /* 0=off, 1=dse4v2/v3(.engram4), 2=hf_bf16 */
    int             ple_fd;    /* .engram4 fd */
    uint32_t        ple_ver;   /* .engram4 format version (2 or 3) */
    uint64_t        ple_off;   /* .engram4 data start (32) */
    ds4_qwen4_ple_hf *ple_hf;  /* HF safetensors PLE reader (when --engram-dir has *.safetensors) */
    /* Persistent per-layer states */
    ds4_gpu_tensor *gdn_conv[DS4_MAX_LAYER]; /* [(lin_conv-1), 8192] f32 per linear layer */
    ds4_gpu_tensor *gdn_S[DS4_MAX_LAYER];    /* [32, 128, 128] f32 per linear layer */
    ds4_gpu_tensor *qsa_kc[DS4_MAX_LAYER];   /* [ctx, 2, 256] u16 (bf16) per full layer */
    ds4_gpu_tensor *qsa_vc[DS4_MAX_LAYER];   /* [ctx, 2, 256] u16 (bf16) per full layer */
    ds4_gpu_tensor *qsa_ikc[DS4_MAX_LAYER];  /* [ctx/4 + 2, 128] u16 (bf16) per full layer */
    ds4_gpu_tensor *qsa_ikrem[DS4_MAX_LAYER];/* [idx_compress_ratio, 128] f32 rolling remainder */
    uint32_t        qsa_ng_max;              /* ctx / idx_compress_ratio + 2 */
    /* Contiguous GDN recurrent state pool & spec-rollback ping-pong + snapshots */
    ds4_gpu_tensor *gdn_S_pool;
    ds4_gpu_tensor *gdn_S_alt_pool;
    ds4_gpu_tensor *gdn_S_alt[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdn_conv_save[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdn_save_qkv[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdn_save_a[DS4_MAX_LAYER];
    ds4_gpu_tensor *gdn_save_b[DS4_MAX_LAYER];
    ds4_gpu_tensor *qsa_ikrem_save[DS4_MAX_LAYER];
    ds4_gpu_tensor *ple_hist_save;
    int             spec_verify;
    int             gdn_bank;
    /* Native Qwen4 MTP runtime state & CUDA Graph cache */
    int             mtp_active, mtp_dev_sample, mtp_graph_off, mtp_has_prev;
    uint32_t        mtp_n_past;
    ds4_gpu_tensor *mtp_qsa_kc, *mtp_qsa_vc, *mtp_qsa_ikc, *mtp_qsa_ikrem, *mtp_ikrem_snap;
    ds4_gpu_tensor *mtp_hc_main;             /* [10, HCE] f32 */
    ds4_gpu_tensor *mtp_prev_hc;             /* [1, HCE] f32 carry across prefill chunks */
    ds4_gpu_tensor *mtp_hc_chain;            /* [1, HCE] f32 chained draft carry */
    ds4_gpu_tensor *mtp_hc_work;             /* [10, HCE] f32 MTP working hc buffer */
    ds4_gpu_tensor *mtp_hn_e, *mtp_fe;       /* [cap, E] f32 */
    ds4_gpu_tensor *mtp_logits;              /* [10, V] f32 (allocated only when dev_sample) */
    ds4_gpu_tensor *mtp_tok, *mtp_pos, *mtp_am;
    int32_t        *mtp_p_tok, *mtp_p_pos, *mtp_p_am;
    void           *mtp_g_step0[10];
    uint32_t        mtp_g0_lo[10], mtp_g0_cap[10], mtp_g0_warm[10];
    uint64_t        mtp_g0_gen[10];
    void           *mtp_g_chain;
    uint32_t        mtp_gc_lo, mtp_gc_cap, mtp_gc_warm;
    uint64_t        mtp_gc_gen;
    uint32_t        mtp_gcaps, mtp_gsteps;
    ds4_gpu_tensor *mrope_pos_dev;           /* [mrope_cap * 3] i32 (T,H,W) for multimodal prefill */
    uint32_t        mrope_cap, mrope_len;
    int32_t         rope_delta;
    struct ds4_q4_lora_bank *lora;           /* multi-target QSA/GDN/Shared-MLP LoRA bank (NULL = off) */
    ds4_gpu_tensor *lora_T;                  /* [cap, max_rank] f32 scratch for LoRA apply */
    uint8_t         lora_shared;             /* 1 = process cache owned; 0 = training/state owned */
} ds4_qwen4_state;
#endif

void qwen4_select_shape(const ds4_qwen4_cfg *c, uint32_t n_layer, uint32_t n_embd,
                        uint32_t n_vocab, uint32_t n_head, uint32_t n_head_kv,
                        uint32_t n_head_dim, uint32_t n_rot, uint32_t n_expert,
                        uint32_t n_expert_used, uint32_t n_ff_exp, uint32_t n_hc,
                        float rms_eps, float rope_theta);
void qwen4_validate_and_load(const ds4_model *m);
void weights_bind_qwen4(ds4_weights *w, const ds4_model *m);
bool qwen4_ple_resolve_path(char *out, size_t cap);
void qwen4_auto_sidecars(const char *model_path, bool has_explicit_zchain);
uint32_t qwen4_effective_ctx_for_mem(uint32_t ctx, uint32_t np, int n_predict);
uint32_t qwen4_clamp_ctx_for_mem(uint32_t ctx, uint32_t np, int n_predict);
uint32_t qwen4_clamp_chunk_for_mem(const ds4_model *m, uint32_t ck, uint32_t ctx);
void qwen4_maybe_release_prefill_scratch(void);

#ifndef DS4_NO_GPU
bool qwen4_state_alloc_kv(ds4_v41_state *st, uint32_t cap, uint32_t ctx, uint32_t kv_cap, uint32_t logits_rows);
bool qwen4_state_alloc(ds4_v41_state *st, uint32_t cap, uint32_t ctx, uint32_t logits_rows);
bool qwen4_state_shrink_for_decode(ds4_v41_state *st, uint32_t new_cap);
bool qwen4_kv_ensure(ds4_v41_state *st, uint32_t need_pos);
void qwen4_state_free(ds4_v41_state *st);
void qwen4_state_reset(ds4_v41_state *st);
bool qwen4_forward_body(ds4_engine *e, ds4_v41_state *st);
bool qwen4_prepare_mrope(ds4_v41_state *st);
bool qwen4_forward(ds4_engine *e, ds4_v41_state *st, const int32_t *ids, uint32_t n);
bool qwen4_ple_open(ds4_engine *e, ds4_v41_state *st);
void qwen4_ple_close(ds4_qwen4_state *q);
bool qwen4_ple_prepare_host(ds4_engine *e, ds4_v41_state *st);
bool qwen4_ple_apply(ds4_engine *e, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql);
bool qwen4_ple_proj_and_gate(ds4_engine *e, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql);
bool qwen4_ple_apply_emb(ds4_engine *e, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql);
bool qwen4_proj(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16);
bool qwen4_proj_lora(ds4_gpu_tensor *out, const ds4_model *m, const ds4_tensor *w,
                     const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16,
                     const ds4_v41_state *st, uint32_t il, int slot);
bool qwen4_hc_pre_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_tensor *wnorm,
                      const ds4_tensor *wdown, const ds4_tensor *wup, const ds4_tensor *winj,
                      ds4_gpu_tensor *mid_raw_save);
bool qwen4_gdn_layer_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql, uint32_t il);
bool qwen4_attn_layer_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_qwen4_layer_weights *ql,
                          uint32_t il, const ds4_gpu_tensor *frozen_topk);
bool qwen4_moe_layer_fwd(const ds4_model *m, ds4_v41_state *st, const ds4_layer_weights *l,
                         const ds4_qwen4_layer_weights *ql, uint32_t il,
                         const ds4_gpu_tensor *frozen_sel, ds4_gpu_tensor *sh_o_save);
typedef struct ds4_qwen4_act_cache {
    uint32_t layer_lo, layer_hi, valid_n;
    int vq_on, qsa_on, gdn_on;
    ds4_gpu_tensor *sub[DS4_MAX_LAYER];      /* [cap, E] bf16 */
    ds4_gpu_tensor *y[DS4_MAX_LAYER];        /* [cap, E] f32 */
    ds4_gpu_tensor *rw[DS4_MAX_LAYER];       /* [cap, K] f32 */
    ds4_gpu_tensor *sh_g[DS4_MAX_LAYER];     /* [cap, SFF] bf16 */
    ds4_gpu_tensor *sh_u[DS4_MAX_LAYER];     /* [cap, SFF] bf16 */
    ds4_gpu_tensor *sh_s[DS4_MAX_LAYER];     /* [cap, 1] bf16 */
    ds4_gpu_tensor *sh_o[DS4_MAX_LAYER];     /* [cap, E] bf16 */
    ds4_gpu_tensor *gdn_qkv[DS4_MAX_LAYER];  /* [cap, 8192] bf16 */
    ds4_gpu_tensor *gdn_z[DS4_MAX_LAYER];    /* [cap, 4096] bf16 */
    ds4_gpu_tensor *gdn_a[DS4_MAX_LAYER];    /* [cap, 32] bf16 */
    ds4_gpu_tensor *gdn_b[DS4_MAX_LAYER];    /* [cap, 32] bf16 */
    ds4_gpu_tensor *qsa_qg[DS4_MAX_LAYER];   /* [cap, 8192] bf16 */
    ds4_gpu_tensor *qsa_k[DS4_MAX_LAYER];    /* [cap, 512] bf16 */
    ds4_gpu_tensor *qsa_v[DS4_MAX_LAYER];    /* [cap, 512] bf16 */
    ds4_gpu_tensor *gdn_o[DS4_MAX_LAYER];    /* [cap, 4096] bf16 (only when lora_rank > 0) */
    ds4_gpu_tensor *qsa_o[DS4_MAX_LAYER];    /* [cap, 4096] bf16 (only when lora_rank > 0) */
    ds4_q4_vq4_cache_slot vq[DS4_MAX_LAYER];
    ds4_gpu_tensor *qsa_lse[DS4_MAX_LAYER];  /* [cap, 16] f32 */
    ds4_gpu_tensor *qsa_ad[DS4_MAX_LAYER];   /* [cap, 4096] bf16 */
    ds4_q4_gdn_cache_slot gdn[DS4_MAX_LAYER];
} ds4_qwen4_act_cache;

bool qwen4_act_cache_save_attn(const ds4_v41_state *st, uint32_t il, int is_full);
bool qwen4_act_cache_save_moe(const ds4_v41_state *st, uint32_t il);
bool qwen4_gdn_cache_slice(ds4_q4_gdn_cache_slot *out, const ds4_q4_gdn_cache_slot *base,
                           uint32_t r0, uint32_t n_seg, uint32_t c0, uint32_t nc_seg);
void qwen4_gdn_cache_slice_free(ds4_q4_gdn_cache_slot *s);
bool qwen4_qsa_cache_slice(ds4_q4_qsa_cache_slot *out, const ds4_qwen4_act_cache *ac,
                           uint32_t il, uint32_t r0, uint32_t n_seg);
void qwen4_qsa_cache_slice_free(ds4_q4_qsa_cache_slot *s);
bool qwen4_mtp_alloc(ds4_v41_state *st, int dev_sample);
void qwen4_mtp_free(ds4_v41_state *st);
bool qwen4_mtp_prefill_chunk(ds4_engine *e, ds4_v41_state *st, const int32_t *ids, uint32_t n);
bool qwen4_spec_rollback(ds4_engine *e, ds4_v41_state *st, uint32_t pos0, uint32_t keep, uint32_t n_verify);
int  qwen4_mtp_decode_loop(ds4_engine *e, ds4_v41_state *st, ds4_gpu_tensor *am, int tok,
                           int n_predict, int eos, ds4_v41_emit_fn emit, void *ud,
                           int *produced_io, bool *hit_eos_out, bool *ok_out,
                           uint32_t *spec_rounds_out, uint32_t *spec_off_out,
                           uint32_t *spec_acc_out,
                           int32_t *fed_out, uint32_t *nf_io, uint32_t *last_row_out);
#endif

#ifdef __cplusplus
}
#endif
#endif
