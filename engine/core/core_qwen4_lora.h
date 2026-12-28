/* core_qwen4_lora.h — Qwen4-35B-A3B multi-target LoRA (GDN, QSA, Shared-MLP) sidecar & training hooks. */
#ifndef DS4_CORE_QWEN4_LORA_H
#define DS4_CORE_QWEN4_LORA_H

#include "core_qwen4.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4L_MAGIC    0x4C345134u /* '4Q4L' */
#define Q4L_VER      1u
#define Q4L_MAX_RANK 256u

typedef enum {
    Q4L_ATTN_IN0 = 0, /* GDN: ssm_in (E->8192)   | QSA: q (E->8192) */
    Q4L_ATTN_IN1 = 1, /* GDN: ssm_gate (E->4096) | QSA: k (E->512)  */
    Q4L_ATTN_IN2 = 2, /* GDN: unused             | QSA: v (E->512)  */
    Q4L_ATTN_OUT = 3, /* GDN: ssm_out (4096->E)  | QSA: o (4096->E) */
    Q4L_SH_GATE  = 4, /* Shared-MLP gate (E->SFF) */
    Q4L_SH_UP    = 5, /* Shared-MLP up   (E->SFF) */
    Q4L_SH_DOWN  = 6, /* Shared-MLP down (SFF->E) */
    Q4L_NSLOTS   = 7
} q4_lora_slot;

#ifndef DS4_NO_GPU
typedef struct ds4_q4_lora_bank {
    uint32_t max_rank, n_active;
    uint32_t rank[DS4_MAX_LAYER][Q4L_NSLOTS];
    uint32_t din[DS4_MAX_LAYER][Q4L_NSLOTS];
    uint32_t dout[DS4_MAX_LAYER][Q4L_NSLOTS];
    ds4_gpu_tensor *A[DS4_MAX_LAYER][Q4L_NSLOTS]; /* [rank, dout] f32 */
    ds4_gpu_tensor *B[DS4_MAX_LAYER][Q4L_NSLOTS]; /* [rank, din]  f32 */
} ds4_q4_lora_bank;

typedef struct ds4_q4_lora_train {
    ds4_q4_lora_bank bank;
    ds4_gpu_tensor *gA[DS4_MAX_LAYER][Q4L_NSLOTS], *gB[DS4_MAX_LAYER][Q4L_NSLOTS];
    ds4_gpu_tensor *mA[DS4_MAX_LAYER][Q4L_NSLOTS], *vA[DS4_MAX_LAYER][Q4L_NSLOTS];
    ds4_gpu_tensor *mB[DS4_MAX_LAYER][Q4L_NSLOTS], *vB[DS4_MAX_LAYER][Q4L_NSLOTS];
    ds4_gpu_tensor *T, *gT;
} ds4_q4_lora_train;

/* Inference plugin cache lifecycle (called from core_v41_amp.c / core_qwen4_state.c). */
int  q4_lora_cache_load(const char *pt_dir, double *mb_io);
bool q4_lora_cache_attach(ds4_v41_state *st);
void q4_lora_state_detach(ds4_v41_state *st);
void q4_lora_cache_drop(void);

/* Forward helpers (called from core_qwen4_forward.c / core_qwen4_pack.c / core_qwen4_bwd.c). */
bool q4_lora_has_slot(const ds4_v41_state *st, uint32_t il, int slot);
bool q4_lora_apply(const ds4_v41_state *st, uint32_t il, int slot,
                   ds4_gpu_tensor *y, const ds4_gpu_tensor *x, uint32_t n_tok, int round_bf16);

/* Training hooks (declared via forward structs to keep core_ptrain.h decoupled). */
struct pt_cfg_s;
struct pt_run_s;
struct pt_sample_s;
#endif

#ifdef __cplusplus
}
#endif
#endif
