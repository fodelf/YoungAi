/* core_bind_qwen4.c — Qwen4-35B-A3B GGUF tensor binding and shape checks. */
#include "core_internal.h"
#include "core_qwen4.h"

static ds4_tensor *q4_req(const ds4_model *m, const char *name) {
    ds4_tensor *t = model_find_tensor(m, name);
    if (!t) {
        fprintf(stderr, "ds4: missing required Qwen4 tensor: %s\n", name);
        exit(1);
    }
    return t;
}

static ds4_tensor *q4_reqnm(const ds4_model *m, const char *pre, const char *suf) {
    char nm[160];
    snprintf(nm, sizeof nm, "%s.%s", pre, suf);
    return q4_req(m, nm);
}

static ds4_tensor *q4_optnm(const ds4_model *m, const char *pre, const char *suf) {
    char nm[160];
    snprintf(nm, sizeof nm, "%s.%s", pre, suf);
    return model_find_tensor(m, nm);
}

static void q4_check_proj(const ds4_tensor *t, uint64_t in_dim, uint64_t out_dim) {
    if (t->ndim != 2 || t->dim[0] != in_dim || t->dim[1] != out_dim) {
        fprintf(stderr, "ds4: Qwen4 projection %.*s shape mismatch (%llu,%llu) != (%llu,%llu)\n",
                (int)t->name.len, t->name.ptr,
                (unsigned long long)t->dim[0], (unsigned long long)t->dim[1],
                (unsigned long long)in_dim, (unsigned long long)out_dim);
        exit(1);
    }
    if (t->type != DS4_TENSOR_Q4_K && t->type != DS4_TENSOR_BF16 && t->type != DS4_TENSOR_F32) {
        fprintf(stderr, "ds4: Qwen4 projection %.*s bad dtype %u\n",
                (int)t->name.len, t->name.ptr, t->type);
        exit(1);
    }
}

static void q4_check_f32_1d(const ds4_tensor *t, uint64_t len) {
    if (t->type != DS4_TENSOR_F32 || t->ndim != 1 || t->dim[0] != len) {
        fprintf(stderr, "ds4: Qwen4 F32 tensor %.*s shape mismatch (got nd=%u ne0=%llu, want %llu)\n",
                (int)t->name.len, t->name.ptr, t->ndim,
                (unsigned long long)t->dim[0], (unsigned long long)len);
        exit(1);
    }
}

static void q4_check_f32_2d(const ds4_tensor *t, uint64_t n0, uint64_t n1) {
    if (t->type != DS4_TENSOR_F32 || t->ndim != 2 || t->dim[0] != n0 || t->dim[1] != n1) {
        fprintf(stderr, "ds4: Qwen4 F32 2D tensor %.*s mismatch (%llu,%llu) != (%llu,%llu)\n",
                (int)t->name.len, t->name.ptr,
                (unsigned long long)t->dim[0], (unsigned long long)t->dim[1],
                (unsigned long long)n0, (unsigned long long)n1);
        exit(1);
    }
}

static void q4_bind_layer_block(const ds4_model *m, ds4_layer_weights *l,
                                ds4_qwen4_layer_weights *ql, const char *pre, int is_full) {
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint64_t E = DS4_N_EMBD, HCE = (uint64_t)c->n_hc * E, HCR = (uint64_t)c->hc_lowrank;
    const uint64_t HC = (uint64_t)c->n_hc, NE = DS4_N_EXPERT, MFF = DS4_N_FF_EXP;
    const uint64_t SFF = (uint64_t)c->n_shared_ff;

    ql->hc_attn_norm   = q4_reqnm(m, pre, "hc_attn_norm.weight");
    ql->hc_attn_w_down = q4_reqnm(m, pre, "hc_attn_down.weight");
    ql->hc_attn_w_up   = q4_reqnm(m, pre, "hc_attn_up.weight");
    ql->hc_attn_inj    = q4_reqnm(m, pre, "hc_attn_inject.weight");
    q4_check_f32_1d(ql->hc_attn_norm, HCE);
    q4_check_proj(ql->hc_attn_w_down, HCE, HCR);
    q4_check_proj(ql->hc_attn_w_up, HCR, HCE);
    q4_check_f32_2d(ql->hc_attn_inj, HCE, HC);

    if (!is_full) {
        ql->ssm_in      = q4_reqnm(m, pre, "attn_qkv.weight");
        ql->ssm_gate    = q4_reqnm(m, pre, "attn_gate.weight");
        ql->ssm_alpha   = q4_reqnm(m, pre, "ssm_alpha.weight");
        ql->ssm_beta    = q4_reqnm(m, pre, "ssm_beta.weight");
        ql->ssm_out     = q4_reqnm(m, pre, "ssm_out.weight");
        ql->ssm_conv1d  = q4_reqnm(m, pre, "ssm_conv1d.weight");
        ql->ssm_a       = q4_reqnm(m, pre, "ssm_a");
        ql->ssm_dt_bias = q4_reqnm(m, pre, "ssm_dt.bias");
        ql->ssm_norm    = q4_reqnm(m, pre, "ssm_norm.weight");
        q4_check_proj(ql->ssm_in, E, 8192);
        q4_check_proj(ql->ssm_gate, E, 4096);
        q4_check_proj(ql->ssm_alpha, E, 32);
        q4_check_proj(ql->ssm_beta, E, 32);
        q4_check_proj(ql->ssm_out, 4096, E);
        q4_check_f32_2d(ql->ssm_conv1d, (uint64_t)c->lin_conv, 8192);
        q4_check_f32_1d(ql->ssm_a, 32);
        q4_check_f32_1d(ql->ssm_dt_bias, 32);
        q4_check_f32_1d(ql->ssm_norm, 128);
    } else {
        ql->q          = q4_reqnm(m, pre, "attn_q.weight");
        ql->k          = q4_reqnm(m, pre, "attn_k.weight");
        ql->v          = q4_reqnm(m, pre, "attn_v.weight");
        ql->o          = q4_reqnm(m, pre, "attn_output.weight");
        ql->q_norm     = q4_reqnm(m, pre, "attn_q_norm.weight");
        ql->k_norm     = q4_reqnm(m, pre, "attn_k_norm.weight");
        ql->idx_q      = q4_reqnm(m, pre, "indexer.q_proj.weight");
        ql->idx_k      = q4_reqnm(m, pre, "indexer.k_proj.weight");
        ql->idx_q_norm = q4_reqnm(m, pre, "indexer.q_norm.weight");
        ql->idx_k_norm = q4_reqnm(m, pre, "indexer.k_norm.weight");
        q4_check_proj(ql->q, E, 8192);
        q4_check_proj(ql->k, E, 512);
        q4_check_proj(ql->v, E, 512);
        q4_check_proj(ql->o, 4096, E);
        q4_check_f32_1d(ql->q_norm, 256);
        q4_check_f32_1d(ql->k_norm, 256);
        q4_check_proj(ql->idx_q, E, 512);
        q4_check_proj(ql->idx_k, E, 128);
        q4_check_f32_1d(ql->idx_q_norm, 128);
        q4_check_f32_1d(ql->idx_k_norm, 128);
    }

    ql->hc_ffn_norm   = q4_reqnm(m, pre, "hc_ffn_norm.weight");
    ql->hc_ffn_w_down = q4_reqnm(m, pre, "hc_ffn_down.weight");
    ql->hc_ffn_w_up   = q4_reqnm(m, pre, "hc_ffn_up.weight");
    ql->hc_ffn_inj    = q4_reqnm(m, pre, "hc_ffn_inject.weight");
    q4_check_f32_1d(ql->hc_ffn_norm, HCE);
    q4_check_proj(ql->hc_ffn_w_down, HCE, HCR);
    q4_check_proj(ql->hc_ffn_w_up, HCR, HCE);
    q4_check_f32_2d(ql->hc_ffn_inj, HCE, HC);

    l->ffn_gate_inp          = q4_reqnm(m, pre, "ffn_gate_inp.weight");
    ql->ffn_gate_shexp_gate  = q4_reqnm(m, pre, "ffn_gate_inp_shexp.weight");
    l->ffn_gate_shexp        = q4_reqnm(m, pre, "ffn_gate_shexp.weight");
    l->ffn_up_shexp          = q4_reqnm(m, pre, "ffn_up_shexp.weight");
    l->ffn_down_shexp        = q4_reqnm(m, pre, "ffn_down_shexp.weight");
    q4_check_proj(l->ffn_gate_inp, E, NE);
    q4_check_proj(ql->ffn_gate_shexp_gate, E, 1);
    q4_check_proj(l->ffn_gate_shexp, E, SFF);
    q4_check_proj(l->ffn_up_shexp, E, SFF);
    q4_check_proj(l->ffn_down_shexp, SFF, E);

    ql->exps_vq = q4_optnm(m, pre, "ffn_exps_vq.blob");
    if (!ql->exps_vq) {
        l->ffn_gate_exps = q4_reqnm(m, pre, "ffn_gate_exps.weight");
        l->ffn_up_exps   = q4_reqnm(m, pre, "ffn_up_exps.weight");
        l->ffn_down_exps = q4_reqnm(m, pre, "ffn_down_exps.weight");
        if (l->ffn_gate_exps->type != DS4_TENSOR_BF16 || l->ffn_gate_exps->dim[0] != E ||
            l->ffn_gate_exps->dim[1] != MFF || l->ffn_gate_exps->dim[2] != NE ||
            l->ffn_up_exps->type != DS4_TENSOR_BF16 || l->ffn_up_exps->dim[0] != E ||
            l->ffn_up_exps->dim[1] != MFF || l->ffn_up_exps->dim[2] != NE ||
            l->ffn_down_exps->type != DS4_TENSOR_BF16 || l->ffn_down_exps->dim[0] != MFF ||
            l->ffn_down_exps->dim[1] != E || l->ffn_down_exps->dim[2] != NE) {
            ds4_die("Qwen4 BF16 3D routed expert tensor mismatch");
        }
    }
}

ds4_qwen4_weights g_ds4_q4_weights;

void weights_bind_qwen4(ds4_weights *w, const ds4_model *m) {
    memset(&g_ds4_q4_weights, 0, sizeof g_ds4_q4_weights);
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const uint64_t E = DS4_N_EMBD, V = DS4_N_VOCAB, HC = (uint64_t)c->n_hc;
    const uint64_t HCE = HC * E, HCR = (uint64_t)c->hc_lowrank;

    w->token_embd                = q4_req(m, "token_embd.weight");
    g_ds4_q4_weights.out_hc_norm = q4_req(m, "output_hc_norm.weight");
    g_ds4_q4_weights.out_hc_w_down = q4_req(m, "output_hc_down.weight");
    g_ds4_q4_weights.out_hc_w_up = q4_req(m, "output_hc_up.weight");
    w->output                    = q4_req(m, "output.weight");
    q4_check_proj(w->token_embd, E, V);
    q4_check_f32_1d(g_ds4_q4_weights.out_hc_norm, HCE);
    q4_check_proj(g_ds4_q4_weights.out_hc_w_down, HCE, HCR);
    q4_check_proj(g_ds4_q4_weights.out_hc_w_up, HCR, HCE);
    q4_check_proj(w->output, E, V);

    const ds4_tensor *tm = q4_req(m, "ple.layer_multipliers");
    const ds4_tensor *to = q4_req(m, "ple.ngram_heads_offsets");
    const ds4_tensor *tv = q4_req(m, "ple.ngram_heads_vocab_sizes");
    const int n_ple_h = 2 * c->ple_heads_per_ngram;
    if (tm->type != DS4_TENSOR_I64 || tm->dim[0] > 8 ||
        to->type != DS4_TENSOR_I64 || (int)to->dim[0] != n_ple_h ||
        tv->type != DS4_TENSOR_I64 || (int)tv->dim[0] != n_ple_h) {
        ds4_die("Qwen4 PLE metadata tensor shape/type mismatch");
    }
    g_ds4_qwen4.n_ple_mult = (int)tm->dim[0];
    memcpy(g_ds4_qwen4.ple_mult, m->map + tm->abs_offset, (size_t)tm->dim[0] * sizeof(int64_t));
    g_ds4_qwen4.n_ple_vocab = n_ple_h;
    const int64_t *offs = (const int64_t *)(m->map + to->abs_offset);
    const int64_t *vsz  = (const int64_t *)(m->map + tv->abs_offset);
    for (int i = 0; i < n_ple_h; i++) {
        g_ds4_qwen4.ple_offsets[i] = offs[i];
        g_ds4_qwen4.ple_vocab_sizes[i] = vsz[i];
        if (offs[i] + vsz[i] > g_ds4_qwen4.ple_vocab_total) {
            fprintf(stderr, "ds4: Qwen4 PLE head %d exceeds table rows\n", i);
            exit(1);
        }
    }

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        char pre[32];
        snprintf(pre, sizeof pre, "blk.%u", il);
        ds4_qwen4_layer_weights *ql = &g_ds4_q4_weights.layer[il];
        q4_bind_layer_block(m, &w->layer[il], ql, pre, ((int)il + 1) % c->full_interval == 0);
        if ((int)il == c->ple_layer) {
            ql->ple_k         = q4_reqnm(m, pre, "ple.key_proj.weight");
            ql->ple_v         = q4_reqnm(m, pre, "ple.value_proj.weight");
            ql->ple_k_norm    = q4_reqnm(m, pre, "ple.norm_key.weight");
            ql->ple_q_norm    = q4_reqnm(m, pre, "ple.norm_query.weight");
            ql->ple_conv_norm = q4_reqnm(m, pre, "ple.norm_conv.weight");
            ql->ple_conv      = q4_reqnm(m, pre, "ple.conv1d.weight");
            q4_check_proj(ql->ple_k, E, HCE);
            q4_check_proj(ql->ple_v, E, E);
            q4_check_f32_1d(ql->ple_k_norm, HCE);
            q4_check_f32_1d(ql->ple_q_norm, HCE);
            q4_check_f32_1d(ql->ple_conv_norm, HCE);
            q4_check_f32_2d(ql->ple_conv, (uint64_t)c->ple_conv_kernel, HCE);
        }
    }

    if (model_find_tensor(m, "mtp.pre_fc_norm_embd.weight")) {
        ds4_qwen4_mtp_weights *mt = &g_ds4_q4_weights.mtp;
        mt->pre_fc_norm_embd   = q4_req(m, "mtp.pre_fc_norm_embd.weight");
        mt->pre_fc_norm_hidden = q4_req(m, "mtp.pre_fc_norm_hidden.weight");
        mt->fc_embd            = q4_req(m, "mtp.fc_embd.weight");
        mt->fc_hidden          = q4_req(m, "mtp.fc_hidden.weight");
        mt->out_hc_norm        = q4_req(m, "mtp.out_hc_norm.weight");
        mt->out_hc_w_down      = q4_req(m, "mtp.out_hc_down.weight");
        mt->out_hc_w_up        = q4_req(m, "mtp.out_hc_up.weight");
        q4_check_f32_1d(mt->pre_fc_norm_embd, E);
        q4_check_f32_1d(mt->pre_fc_norm_hidden, HCE);
        q4_check_proj(mt->fc_embd, E, E);
        q4_check_proj(mt->fc_hidden, E, E);
        q4_check_f32_1d(mt->out_hc_norm, HCE);
        q4_check_proj(mt->out_hc_w_down, HCE, HCR);
        q4_check_proj(mt->out_hc_w_up, HCR, HCE);
        q4_bind_layer_block(m, &mt->l, &mt->ql, "mtp.0", 1);
        mt->ready = 1;
    }
    weights_bind_vision(w, m);
}

static void q4_span_one(ds4_model_map_span_vec *v, const ds4_tensor *t) {
    if (!v || !t || !t->bytes) return;
    if (v->len == v->cap) {
        const uint32_t ncap = v->cap ? v->cap * 2u : 64u;
        v->v = xrealloc(v->v, (size_t)ncap * sizeof(v->v[0]));
        v->cap = ncap;
    }
    v->v[v->len++] = (ds4_model_map_span){ t->abs_offset, t->abs_offset + t->bytes };
    if (t->bytes > v->max_tensor_bytes) v->max_tensor_bytes = t->bytes;
}

static void q4_span_layer(ds4_model_map_span_vec *v, const ds4_qwen4_layer_weights *ql, const ds4_layer_weights *l) {
    q4_span_one(v, ql->hc_attn_norm); q4_span_one(v, ql->hc_attn_w_down);
    q4_span_one(v, ql->hc_attn_w_up); q4_span_one(v, ql->hc_attn_inj);
    q4_span_one(v, ql->ssm_in); q4_span_one(v, ql->ssm_gate);
    q4_span_one(v, ql->ssm_alpha); q4_span_one(v, ql->ssm_beta);
    q4_span_one(v, ql->ssm_conv1d); q4_span_one(v, ql->ssm_a);
    q4_span_one(v, ql->ssm_dt_bias); q4_span_one(v, ql->ssm_norm); q4_span_one(v, ql->ssm_out);
    q4_span_one(v, ql->q); q4_span_one(v, ql->k); q4_span_one(v, ql->v); q4_span_one(v, ql->o);
    q4_span_one(v, ql->q_norm); q4_span_one(v, ql->k_norm);
    q4_span_one(v, ql->idx_q); q4_span_one(v, ql->idx_k);
    q4_span_one(v, ql->idx_q_norm); q4_span_one(v, ql->idx_k_norm);
    q4_span_one(v, ql->ple_k); q4_span_one(v, ql->ple_k_norm); q4_span_one(v, ql->ple_v);
    q4_span_one(v, ql->ple_q_norm); q4_span_one(v, ql->ple_conv_norm); q4_span_one(v, ql->ple_conv);
    q4_span_one(v, ql->hc_ffn_norm); q4_span_one(v, ql->hc_ffn_w_down);
    q4_span_one(v, ql->hc_ffn_w_up); q4_span_one(v, ql->hc_ffn_inj);
    q4_span_one(v, ql->ffn_gate_shexp_gate);
    if (l) {
        q4_span_one(v, l->ffn_gate_inp); q4_span_one(v, l->ffn_gate_shexp);
        q4_span_one(v, l->ffn_up_shexp); q4_span_one(v, l->ffn_down_shexp);
    }
}

void qwen4_model_map_include_backbone(ds4_model_map_span_vec *backbone) {
    if (!backbone) return;
    const ds4_qwen4_weights *qw = &g_ds4_q4_weights;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) q4_span_layer(backbone, &qw->layer[il], NULL);
    q4_span_one(backbone, qw->out_hc_norm);
    q4_span_one(backbone, qw->out_hc_w_down);
    q4_span_one(backbone, qw->out_hc_w_up);
    if (qw->mtp.ready) {
        q4_span_one(backbone, qw->mtp.pre_fc_norm_embd);
        q4_span_one(backbone, qw->mtp.pre_fc_norm_hidden);
        q4_span_one(backbone, qw->mtp.fc_embd);
        q4_span_one(backbone, qw->mtp.fc_hidden);
        q4_span_one(backbone, qw->mtp.out_hc_norm);
        q4_span_one(backbone, qw->mtp.out_hc_w_down);
        q4_span_one(backbone, qw->mtp.out_hc_w_up);
        q4_span_layer(backbone, &qw->mtp.ql, &qw->mtp.l);
    }
}
