/* core_q4rs.h — Qwen4 Q4RS v1 single-file sidecar (non-uniform MoE amp + per-expert b[e] +
 * contextual Attn/GDN output LoRA) + 40-layer RTK1 Router-KL joint end-to-end trainer. */
#ifndef DS4_CORE_Q4RS_H
#define DS4_CORE_Q4RS_H

#include "core_internal.h"
#include "core_qwen4.h"

#ifndef DS4_NO_GPU

#define Q4RS_MAGIC 0x53523451u /* 'Q4RS' */
#define Q4RS_VER   1u
#define Q4RS_VER2  2u
#define Q4RS_ATTN_IN 4096u

#define Q4RS_FLAG_MOE_AMP   1u
#define Q4RS_FLAG_BE        2u
#define Q4RS_FLAG_ATTN_AMP  4u
#define Q4RS_FLAG_FP4X32    8u
#define Q4RS_FLAG_GR       16u
#define Q4RS_FLAG_ROUTE_S  32u
#define Q4RS_FLAG_RT_AMP   64u
#define Q4RS_FLAG_EXIT_AMP 128u

#define Q4RS_RTK_MAGIC 0x314B5452u /* 'RTK1' */

typedef struct {
    uint32_t magic;
    uint32_t ver;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_expert;
    uint32_t attn_in;
    uint32_t flags;
    uint32_t exit_K;       /* ver >= 2: exit LoRA rank (0 if diag-only or off) */
    uint32_t reserved[8];
} q4rs_hdr;

typedef struct {
    uint32_t n_be, n_aa, aa_kmin, aa_kmax;
    uint32_t n_gr, n_s, n_rt, rt_kmin, rt_kmax, has_exit, exit_K;
    double mb;
    const char *tyname;
} q4rs_load_info;

/* Inference single-file detection and loading (called from core_v41_amp.c). */
bool q4rs_is_file(const char *path);
bool q4rs_load_file(const char *path, float scale,
                    float *As[DS4_MAX_LAYER], float *Bs[DS4_MAX_LAYER],
                    float *Ss[DS4_MAX_LAYER], int ks[DS4_MAX_LAYER],
                    q4rs_load_info *info);

/* Forward & backward Router-KL layer hooks (called from core_qwen4_forward.c / core_qwen4_bwd.c). */
typedef bool (*q4rs_glog_hook_fn)(void *ud, uint32_t il, const ds4_gpu_tensor *glog, uint32_t n_tok);
void q4rs_set_glog_hook(q4rs_glog_hook_fn fn, void *ud);
bool q4rs_glog_fwd_hook(ds4_v41_state *st, uint32_t il, uint32_t n_tok);
bool q4rs_rtkl_fwd_layer(ds4_v41_state *st, uint32_t il);
bool q4rs_rtkl_bwd_layer(const ds4_model *m, ds4_v41_state *st, const ds4_layer_weights *l,
                         ds4_gpu_tensor *g_glog, uint32_t il, uint32_t n);

#endif /* !DS4_NO_GPU */
#endif
