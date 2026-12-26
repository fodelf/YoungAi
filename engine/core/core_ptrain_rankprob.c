/* 排序项在训练/方向检查期间开启，统一评估入口关闭，评分仍是原纯 KL。 */
#include "core_ptrain.h"
#include "young_gpu_rankprob.h"
#include "young_gpu_keepmargin.h"
#include "core_ptrain_split.h"
#include "core_restoreb.h"
#ifndef PT_TAIL_ALLKEEP
#define PT_TAIL_ALLKEEP 0
#endif
#ifndef DS4_NO_GPU
static float pt_rankprob_lambda;
static bool pt_keep_training;
static int32_t pt_hids[128];
static uint32_t pt_hn;
static float pt_hlam;

bool pt_loss_config(const pt_cfg *c) {
    if (!isfinite(c->rankprob) || c->rankprob < 0.f || (c->rankprob > 0.f && (c->margin > 0.f || c->vq_nl || c->sample_n))) {
        fprintf(stderr, "ds4: rankprob要有限非负，不能与margin、V步或在线采样同时开\n"); return false;
    }
    if (!isfinite(c->dec_boost) || c->dec_boost < 0.f || c->dec_boost > 64.f) {
        fprintf(stderr, "ds4: dec_boost要在 [0, 64] 有限范围内\n"); return false;
    }
    if (!isfinite(c->hesit_kl) || c->hesit_kl < 0.f || c->hesit_kl > 64.f) {
        fprintf(stderr, "ds4: hesit_kl要在 [0, 64] 有限范围内\n"); return false;
    }
    return true;
}

bool pt_loss_is_training(void) { return pt_keep_training; }

void pt_loss_hesit_init(ds4_engine *e, const pt_cfg *c) {
    pt_hn = 0u;
    pt_hlam = 0.f;
#ifndef __APPLE__
    if (e && c && c->hesit_kl > 0.f && !c->diag && !c->gradcheck && !c->vq_nl) {
        pt_hn = rb_collect_hesit_ids(e, pt_hids, 128u);
        if (pt_hn > 0u) {
            pt_hlam = c->hesit_kl;
            fprintf(stderr, "ds4: [ptrain] 犹豫词防回弹开: hesit_kl=%.2f(%u ids, 仅训练期生效, 评估维持纯 KL)\n",
                    (double)pt_hlam, pt_hn);
        }
    }
#else
    (void)e; (void)c;
#endif
}

void pt_loss_hesit_clear(void) {
    if (pt_hlam > 0.f) (void)ds4_gpu_bwd_kl_hesit(NULL, 0u, 0.f);
    pt_hn = 0u;
    pt_hlam = 0.f;
}

bool pt_loss_mode(const pt_cfg *c, bool training) {
#ifdef __APPLE__
    if (c->rankprob > 0.f) { fprintf(stderr, "ds4: 概率排序暂只支持 CUDA 后端\n"); return false; }
#endif
    pt_rankprob_lambda = training ? c->rankprob : 0.f;
    pt_keep_training = training;
    if (pt_hlam > 0.f && pt_hn > 0u &&
        !ds4_gpu_bwd_kl_hesit(training ? pt_hids : NULL, training ? pt_hn : 0u, training ? pt_hlam : 0.f)) return false;
    return ds4_gpu_bwd_kl_margin(training ? c->margin : 0.f, c->margin_p1, c->margin_gap);
}

bool pt_loss_kl(const pt_cfg *c, pt_run *r, ds4_gpu_tensor *g, ds4_gpu_tensor *logits,
                 uint32_t row, uint32_t m, float scale) {
    const ds4_gpu_tensor *w = (pt_keep_training && c->dec_boost > 1.f) ? r->wrow : NULL;
#ifndef __APPLE__
    if((c->diag==16 || c->diag==18) && pt_keep_training && pt_protect_mask())
        return ds4_gpu_bwd_kl_keepmargin_tensor(g,r->loss,logits,row,m,DS4_N_VOCAB,r->tid,r->tp,r->trest,
            c->topk,scale,pt_protect_mask(),c->margin,
            c->diag==18 && PT_TAIL_ALLKEEP?1.01f:c->margin_p1,c->margin_gap);
    return ds4_gpu_bwd_kl_rankprob_tensor(g, r->loss, logits, row, m, DS4_N_VOCAB,
        r->tid, r->tp, r->trest, w, c->topk, scale, pt_rankprob_lambda);
#else
    return ds4_gpu_bwd_kl_topk_tensor(g, r->loss, logits, row, m, DS4_N_VOCAB,
        r->tid, r->tp, r->trest, w, c->topk, scale);
#endif
}
#endif
typedef int ds4_core_ptrain_rankprob_nonempty_tu;
