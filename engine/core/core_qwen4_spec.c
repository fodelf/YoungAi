/* core_qwen4_spec.c — Native Qwen4 MTP allocation, cleanup, and GPU state rollback. */
#include "core_internal.h"
#include "core_qwen4.h"

#ifndef DS4_NO_GPU
bool qwen4_mtp_alloc(ds4_v41_state *st, int dev_sample) {
    if (!st || !st->q4 || !g_ds4_q4_weights.mtp.ready) return false;
    ds4_qwen4_state *q = st->q4;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint64_t E = DS4_N_EMBD, V = DS4_N_VOCAB;
    const uint64_t HC = (uint64_t)c->n_hc, HCE = HC * E;
    const uint64_t ratio = (uint64_t)c->idx_compress_ratio;
    const uint64_t lin_h = (uint64_t)(c->lin_conv - 1);
    const uint64_t phlen = (uint64_t)(c->ple_conv_kernel - 1) * (uint64_t)c->ple_conv_dilation;
    const uint64_t s_one_elems = 32ull * 128u * 128u, s_one_bytes = s_one_elems * 4u;

    uint32_t n_lin = 0u;
    for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
        if (((int)il + 1) % c->full_interval != 0) n_lin++;
    }
    bool ok = true;
    if (n_lin > 0u) {
        q->gdn_S_alt_pool = v41_alloc((uint64_t)n_lin * s_one_bytes, &ok);
        if (ok && !ds4_gpu_tensor_fill_f32(q->gdn_S_alt_pool, 0.0f, (uint64_t)n_lin * s_one_elems)) ok = false;
    }
    uint32_t li = 0u;
    for (uint32_t il = 0u; il < DS4_N_LAYER && ok; il++) {
        if (((int)il + 1) % c->full_interval != 0) {
            q->gdn_S_alt[il] = ds4_gpu_tensor_view(q->gdn_S_alt_pool, (uint64_t)li * s_one_bytes, s_one_bytes);
            if (!q->gdn_S_alt[il]) ok = false;
            li++;
            q->gdn_conv_save[il] = v41_alloc((lin_h + 10ull) * 8192u * 4u, &ok);
            q->gdn_save_qkv[il]  = v41_alloc(10ull * 8192u * 4u, &ok);
            q->gdn_save_a[il]    = v41_alloc(10ull * 32u * 4u, &ok);
            q->gdn_save_b[il]    = v41_alloc(10ull * 32u * 4u, &ok);
        } else {
            q->qsa_ikrem_save[il] = v41_alloc((ratio + 10ull) * 128u * 4u, &ok);
        }
    }
    q->ple_hist_save = v41_alloc((phlen + 10ull) * HCE * 4u, &ok);

    q->mtp_qsa_kc     = v41_alloc((uint64_t)q->kv_cap * 512u * 2u, &ok);
    q->mtp_qsa_vc     = v41_alloc((uint64_t)q->kv_cap * 512u * 2u, &ok);
    q->mtp_qsa_ikc    = v41_alloc((uint64_t)q->qsa_ng_max * 128u * 2u, &ok);
    q->mtp_qsa_ikrem  = v41_alloc(ratio * 128u * 4u, &ok);
    q->mtp_ikrem_snap = v41_alloc(ratio * 128u * 4u, &ok);
    if (ok && (!ds4_gpu_tensor_fill_f32(q->mtp_qsa_ikrem, 0.0f, ratio * 128u) ||
               !ds4_gpu_tensor_fill_f32(q->mtp_ikrem_snap, 0.0f, ratio * 128u)))
        ok = false;

    q->mtp_hc_main  = v41_alloc(10ull * HCE * 4u, &ok);
    q->mtp_prev_hc  = v41_alloc(HCE * 4u, &ok);
    q->mtp_hc_chain = v41_alloc(HCE * 4u, &ok);
    q->mtp_hc_work  = v41_alloc(10ull * HCE * 4u, &ok);
    q->mtp_hn_e     = v41_alloc((uint64_t)q->cap_tok * E * 4u, &ok);
    q->mtp_fe       = v41_alloc((uint64_t)q->cap_tok * E * 4u, &ok);
    q->mtp_logits   = v41_alloc((dev_sample ? 10ull : 1ull) * V * 4u, &ok);
    q->mtp_tok      = v41_alloc(10ull * 4u, &ok);
    q->mtp_pos      = v41_alloc(10ull * 4u, &ok);
    q->mtp_am       = v41_alloc(16u, &ok);
    q->mtp_p_tok    = ds4_gpu_host_alloc(10ull * sizeof(int32_t));
    q->mtp_p_pos    = ds4_gpu_host_alloc(10ull * sizeof(int32_t));
    q->mtp_p_am     = ds4_gpu_host_alloc(4ull * sizeof(int32_t));
    if (!q->mtp_p_tok || !q->mtp_p_pos || !q->mtp_p_am) ok = false;

    if (!ok) {
        fprintf(stderr, "ds4: Qwen4 MTP alloc failed\n");
        ds4_v41_set_error("Qwen4 MTP alloc failed");
        qwen4_mtp_free(st);
        return false;
    }
    q->mtp_active = 1;
    q->mtp_dev_sample = dev_sample ? 1 : 0;
#ifdef __APPLE__
    q->mtp_graph_off = 1;
#endif
    q->mtp_n_past = 0;
    q->mtp_has_prev = 0;
    if (q->mtp_dev_sample) st->spec_q = q->mtp_logits;
    return true;
}

void qwen4_mtp_free(ds4_v41_state *st) {
    if (!st || !st->q4) return;
    ds4_qwen4_state *q = st->q4;
    if (q->gdn_bank) {
        for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
            ds4_gpu_tensor *tmp = q->gdn_S[il];
            q->gdn_S[il] = q->gdn_S_alt[il];
            q->gdn_S_alt[il] = tmp;
        }
        q->gdn_bank = 0;
    }
    for (uint32_t i = 0u; i < 10u; i++) {
        if (q->mtp_g_step0[i]) {
            ds4_gpu_decode_graph_free(q->mtp_g_step0[i]);
            q->mtp_g_step0[i] = NULL;
        }
    }
    for (uint32_t i = 0u; i < 10u; i++) {
        if (q->mtp_g_chain[i]) {
            ds4_gpu_decode_graph_free(q->mtp_g_chain[i]);
            q->mtp_g_chain[i] = NULL;
        }
    }
    for (uint32_t il = 0u; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor_free(q->gdn_S_alt[il]);   q->gdn_S_alt[il] = NULL;
        ds4_gpu_tensor_free(q->gdn_conv_save[il]); q->gdn_conv_save[il] = NULL;
        ds4_gpu_tensor_free(q->gdn_save_qkv[il]);  q->gdn_save_qkv[il] = NULL;
        ds4_gpu_tensor_free(q->gdn_save_a[il]);    q->gdn_save_a[il] = NULL;
        ds4_gpu_tensor_free(q->gdn_save_b[il]);    q->gdn_save_b[il] = NULL;
        ds4_gpu_tensor_free(q->qsa_ikrem_save[il]);q->qsa_ikrem_save[il] = NULL;
    }
    ds4_gpu_tensor_free(q->gdn_S_alt_pool); q->gdn_S_alt_pool = NULL;
    ds4_gpu_tensor_free(q->ple_hist_save);  q->ple_hist_save = NULL;
    ds4_gpu_tensor_free(q->mtp_qsa_kc);     q->mtp_qsa_kc = NULL;
    ds4_gpu_tensor_free(q->mtp_qsa_vc);     q->mtp_qsa_vc = NULL;
    ds4_gpu_tensor_free(q->mtp_qsa_ikc);    q->mtp_qsa_ikc = NULL;
    ds4_gpu_tensor_free(q->mtp_qsa_ikrem);  q->mtp_qsa_ikrem = NULL;
    ds4_gpu_tensor_free(q->mtp_ikrem_snap); q->mtp_ikrem_snap = NULL;
    ds4_gpu_tensor_free(q->mtp_hc_main);    q->mtp_hc_main = NULL;
    ds4_gpu_tensor_free(q->mtp_prev_hc);    q->mtp_prev_hc = NULL;
    ds4_gpu_tensor_free(q->mtp_hc_chain);   q->mtp_hc_chain = NULL;
    ds4_gpu_tensor_free(q->mtp_hc_work);    q->mtp_hc_work = NULL;
    ds4_gpu_tensor_free(q->mtp_hn_e);       q->mtp_hn_e = NULL;
    ds4_gpu_tensor_free(q->mtp_fe);         q->mtp_fe = NULL;
    if (st->spec_q == q->mtp_logits) st->spec_q = NULL;
    ds4_gpu_tensor_free(q->mtp_logits);     q->mtp_logits = NULL;
    ds4_gpu_tensor_free(q->mtp_tok);        q->mtp_tok = NULL;
    ds4_gpu_tensor_free(q->mtp_pos);        q->mtp_pos = NULL;
    ds4_gpu_tensor_free(q->mtp_am);         q->mtp_am = NULL;
    ds4_gpu_host_free(q->mtp_p_tok);        q->mtp_p_tok = NULL;
    ds4_gpu_host_free(q->mtp_p_pos);        q->mtp_p_pos = NULL;
    ds4_gpu_host_free(q->mtp_p_am);         q->mtp_p_am = NULL;
    q->mtp_active = 0;
}

bool qwen4_spec_rollback(ds4_engine *e, ds4_v41_state *st, uint32_t pos0, uint32_t keep, uint32_t n_verify) {
    ds4_qwen4_state *q = st->q4;
    const ds4_model *m = &e->model;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const ds4_qwen4_weights *qw = &g_ds4_q4_weights;
    st->n_past = pos0 + keep;
    if (keep == n_verify) {
        for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
            if (((int)il + 1) % c->full_interval == 0) continue;
            ds4_gpu_tensor *tmp = q->gdn_S[il];
            q->gdn_S[il] = q->gdn_S_alt[il];
            q->gdn_S_alt[il] = tmp;
        }
        q->gdn_bank ^= 1;
        return true;
    }
    const uint32_t lin_h = (uint32_t)(c->lin_conv - 1);
    const uint32_t ratio = (uint32_t)c->idx_compress_ratio, idx_dim = (uint32_t)c->idx_dim;
#ifdef __APPLE__
    if (ds4_gpu_begin_commands() == 0) return false;
    bool rb_ok = true;
    for (uint32_t il = 0u; il < DS4_N_LAYER && rb_ok; il++) {
        const ds4_qwen4_layer_weights *ql = &qw->layer[il];
        if (((int)il + 1) % c->full_interval != 0) {
            if (!ds4_gpu_qwen4_conv_restore_tensor(q->gdn_conv[il], q->gdn_conv_save[il], lin_h, 8192u, keep) ||
                !ds4_gpu_qwen4_gdn_replay_tensor(q->gdn_S_alt[il], q->gdn_S[il],
                                                 q->gdn_save_qkv[il], q->gdn_save_a[il], q->gdn_save_b[il],
                                                 m->map, m->size, ql->ssm_a->abs_offset,
                                                 ql->ssm_dt_bias->abs_offset, keep, DS4_RMS_EPS)) {
                rb_ok = false; break;
            }
            ds4_gpu_tensor *tmp = q->gdn_S[il];
            q->gdn_S[il] = q->gdn_S_alt[il];
            q->gdn_S_alt[il] = tmp;
        } else {
            if (!ds4_gpu_qwen4_idx_rem_restore_tensor(q->qsa_ikrem[il], q->qsa_ikrem_save[il],
                                                      pos0, keep, ratio, idx_dim)) {
                rb_ok = false; break;
            }
        }
    }
    q->gdn_bank ^= 1;
    if (rb_ok && !st->no_engram && q->ple_hist_save) {
        const uint32_t phlen = (uint32_t)((c->ple_conv_kernel - 1) * c->ple_conv_dilation);
        const uint32_t HCE = (uint32_t)c->n_hc * DS4_N_EMBD;
        if (!ds4_gpu_qwen4_conv_restore_tensor(q->ple_hist, q->ple_hist_save, phlen, HCE, keep))
            rb_ok = false;
    }
    const int end_ok = ds4_gpu_end_commands();
    return rb_ok && end_ok != 0;
#else
    for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
        const ds4_qwen4_layer_weights *ql = &qw->layer[il];
        if (((int)il + 1) % c->full_interval != 0) {
            if (!ds4_gpu_qwen4_conv_restore_tensor(q->gdn_conv[il], q->gdn_conv_save[il], lin_h, 8192u, keep))
                return false;
            if (!ds4_gpu_qwen4_gdn_replay_tensor(q->gdn_S_alt[il], q->gdn_S[il],
                                                 q->gdn_save_qkv[il], q->gdn_save_a[il], q->gdn_save_b[il],
                                                 m->map, m->size, ql->ssm_a->abs_offset,
                                                 ql->ssm_dt_bias->abs_offset, keep, DS4_RMS_EPS))
                return false;
            ds4_gpu_tensor *tmp = q->gdn_S[il];
            q->gdn_S[il] = q->gdn_S_alt[il];
            q->gdn_S_alt[il] = tmp;
        } else {
            if (!ds4_gpu_qwen4_idx_rem_restore_tensor(q->qsa_ikrem[il], q->qsa_ikrem_save[il],
                                                      pos0, keep, ratio, idx_dim))
                return false;
        }
    }
    q->gdn_bank ^= 1;
    if (!st->no_engram && q->ple_hist_save) {
        const uint32_t phlen = (uint32_t)((c->ple_conv_kernel - 1) * c->ple_conv_dilation);
        const uint32_t HCE = (uint32_t)c->n_hc * DS4_N_EMBD;
        if (!ds4_gpu_qwen4_conv_restore_tensor(q->ple_hist, q->ple_hist_save, phlen, HCE, keep))
            return false;
    }
    return true;
#endif
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_qwen4_spec_nonempty_tu;
