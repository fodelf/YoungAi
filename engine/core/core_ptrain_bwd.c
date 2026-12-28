/* core_ptrain_bwd.c — 后训练 ③ 第八版: 一个样本的前向 + 余量桶 KL + 反传(2026-10-01)。总述见 core_ptrain.h。
 *
 * 第一阶段只训末层(L39)的放大器, 因为末层到出口这一段的反传是闭式的(不穿注意力):
 *   logits = W_head · rms(x_exit),  x_exit = Σ_c pre_f[c]·hc_out[c],  hc_out[c] = post_f[c]·y + Σ_j comb_f[j][c]·hc_mid[j],
 *   y = MoE(xn) + xn·B·A
 * ⇒ g_xn_exit = g_logits·W_head → RMSNorm 反向 → hc_pre 反向 → hc_post 反向得 g_y → 放大器两件的梯度。
 * 只有答案位(教师给了分布的那 m 行)有梯度: 末层之后没有注意力, 别的行对答案位没有影响。
 * 多层模式逐层重算并穿过注意力/MoE, 在 core_ptrain_layer.c, 本文件的出口段不变。 */
#include "core_ptrain.h"
#include "core_ptrain_split.h"
#include "core_v41_exit.h"
#include "young_gr_fnv.h"
#include <sys/stat.h>
#ifndef DS4_NO_GPU

static uint64_t pt_rng_state;
static double pt_randn(void) {   /* Box-Muller, xorshift64*: 只用于放大器 B 的初值, 种子固定可复现 */
    double u[2];
    for (int i = 0; i < 2; i++) {
        pt_rng_state ^= pt_rng_state >> 12; pt_rng_state ^= pt_rng_state << 25; pt_rng_state ^= pt_rng_state >> 27;
        u[i] = ((double)((pt_rng_state * 2685821657736338717ull) >> 11) + 0.5) / 9007199254740992.0;
    }
    return sqrt(-2.0 * log(u[0])) * cos(6.283185307179586 * u[1]);
}

bool pt_run_alloc(ds4_engine *e, const pt_cfg *c, pt_run *r) {
    (void)e;
    memset(r, 0, sizeof *r);
    const uint32_t cap = c->maxlen, E = DS4_N_EMBD, HC = DS4_N_HC;
    uint32_t K = c->rank;   /* 可训的秩; ② 带低秩件时下面加上 ② 的 k2(前 k2 行冻结) */
    const bool multi = c->layer_lo < DS4_N_LAYER - 1u || DS4_MODEL_VARIANT == DS4_VARIANT_QWEN4;   /* 末层以外也训 ⇒ 逐层反传(core_ptrain_layer.c) */
    /* 行缓冲(x/hc/logits/窗口块区)按 cap = maxlen; 组级缓存(comp_kv/index_k)按 ctx = max(ctxlen, maxlen)+8 —— 前缀形态整条样本的压缩行都要留着, 便宜 */
    const uint32_t ctx_total = c->ctxlen > cap ? c->ctxlen : cap;
    if (!v41_state_alloc(&r->st, cap, ctx_total + 8u, 0)) return false;   /* logits 每个位置都要(答案位那几行算 KL) */
    /* 训练态的 A/B 下面自己开, 不占插件缓存的引用: 占着, 轮末探针挂 (②, ckpt_eNN) 时缓存换不了组, 探针批态装不上插件 → 停车(10-22 实撞) */
    /* ② 带低秩件(10-25 起段 B 的产物都是)时: ② 的 A/B 拷成自己的占前 k2 行、冻结, ③ 占后 rank 行(11-01); 以前这里直接拒 */
    const int k2i = v41_amp_adopt(&r->st, c->layer_lo, c->layer_hi);
    if (k2i < 0) { v41_state_free(&r->st); return false; }
    r->k2 = (uint32_t)k2i; K += r->k2; r->K = K;
    if (r->k2) fprintf(stderr, "ds4: [ptrain] 冻结基底低秩 %u 行(%s), ③ 秩 %u 叠在后面训(落盘只写 ③)\n",
                       r->k2, g_ds4_v41_cal_dir ? "②+④" : "②", c->rank);
    bool ok = true;
    const uint64_t nel = (uint64_t)K * E, o2 = (uint64_t)r->k2 * E;   /* o2 = ② 那段的元素数 */
    float *buf = xmalloc((size_t)nel * 4);
    pt_rng_state = 0x9E3779B97F4A7C15ull ^ ((uint64_t)c->seed * 0xBF58476D1CE4E5B9ull);
    const float std = c->init_std > 0.f ? c->init_std : (float)(1.0 / sqrt((double)E));
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        ds4_gpu_tensor *A2 = r->st.ampA[il], *B2 = r->st.ampB[il];   /* v41_amp_adopt 拷出来的 ② 本层低秩件(秩 k2), 没有 = 本层 ② 无低秩件(前 k2 行补零)*/
        /* A = 0(初态 ③ 恒等, 起点就是部署态), B ~ N(0, std²): 与 LoRA 一样一边置零一边随机, 否则两边梯度都是 0 */
        r->st.ampA[il] = v41_alloc(nel * 4, &ok); r->st.ampB[il] = v41_alloc(nel * 4, &ok);
        r->gA[il] = v41_alloc(nel * 4, &ok); r->gB[il] = v41_alloc(nel * 4, &ok);
        r->mA[il] = v41_alloc(nel * 4, &ok); r->vA[il] = v41_alloc(nel * 4, &ok);
        r->mB[il] = v41_alloc(nel * 4, &ok); r->vB[il] = v41_alloc(nel * 4, &ok);
        if (!ok) break;
        for (uint64_t t = 0; t < o2; t++) buf[t] = 0.f;
        for (uint64_t t = o2; t < nel; t++) buf[t] = (float)(pt_randn() * std);
        ok = ds4_gpu_tensor_fill_f32(r->st.ampA[il], 0.f, nel) && ds4_gpu_tensor_write(r->st.ampB[il], 0, buf, nel * 4) &&
             ds4_gpu_tensor_fill_f32(r->gA[il], 0.f, nel) && ds4_gpu_tensor_fill_f32(r->gB[il], 0.f, nel) &&
             ds4_gpu_tensor_fill_f32(r->mA[il], 0.f, nel) && ds4_gpu_tensor_fill_f32(r->vA[il], 0.f, nel) &&
             ds4_gpu_tensor_fill_f32(r->mB[il], 0.f, nel) && ds4_gpu_tensor_fill_f32(r->vB[il], 0.f, nel);
        if (ok && A2) ok = ds4_gpu_tensor_read(A2, 0, buf, o2 * 4) && ds4_gpu_tensor_write(r->st.ampA[il], 0, buf, o2 * 4) &&
                          ds4_gpu_tensor_read(B2, 0, buf, o2 * 4) && ds4_gpu_tensor_write(r->st.ampB[il], 0, buf, o2 * 4);
        if (A2) ds4_gpu_tensor_free(A2);
        if (B2) ds4_gpu_tensor_free(B2);
        if (!ok) break;
        r->st.ampK[il] = K;
        if (!multi) r->save.moe_in[il] = v41_alloc((uint64_t)cap * E * 4, &ok);
        if (ok && c->init[0]) {   /* 从已有 ③ 读起: 头 {E, rank, 1=f32} + A[rank][E] + B[rank][E](pt_save_amp 的格式), 落在 ③ 那段(② 之后); 形状不对就停车, 不静默用随机初值 */
            char p[1200]; snprintf(p, sizeof p, "%s/amp_L%02u.bin", c->init, il);
            FILE *f = fopen(p, "rb");
            int32_t hd[3] = { 0, 0, 0 };
            const uint64_t n3 = nel - o2;
            const bool got = f && fread(hd, 4, 3, f) == 3 && hd[0] == (int32_t)E && hd[1] == (int32_t)c->rank && hd[2] == 1 &&
                             fread(buf, 4, n3, f) == n3 && ds4_gpu_tensor_write(r->st.ampA[il], o2 * 4, buf, n3 * 4) &&
                             fread(buf, 4, n3, f) == n3 && ds4_gpu_tensor_write(r->st.ampB[il], o2 * 4, buf, n3 * 4);
            if (f) fclose(f);
            if (!got) { fprintf(stderr, "ds4: [ptrain] init: %s 读不了或形状不对(要 E %u K %u f32)\n", p, E, c->rank); ok = false; break; }
        }
    }
    if (ok && c->init[0]) {   /* 叠加训练只许叠在同一份 ② 上: init 的 ③ 带 base.fnv(pt_save_amp 写的 ② 指纹), 与现挂的 ② 对不上就停车 */
        char p[1200]; snprintf(p, sizeof p, "%s/base.fnv", c->init);
        FILE *f = fopen(p, "r");
        unsigned long long want = 0; unsigned wn = 0, hn = 0;
        if (f && fscanf(f, "%llx %u", &want, &wn) == 2) {
            const uint64_t have = (g_ds4_v41_amp_dir && g_ds4_v41_amp_dir[0]) ? ds4_gr_dir_fnv(g_ds4_v41_amp_dir, DS4_N_LAYER, &hn) : DS4_GR_FNV_SEED;
            if (have != (uint64_t)want || hn != wn) {
                fprintf(stderr, "ds4: ★[ptrain] init 的 ③ %s 解在另一份 ② 上(指纹 %016llx/%u, 现挂 %016llx/%u): 换了底座不许叠加, 要从零重蒸馏★\n",
                        c->init, want, wn, (unsigned long long)have, hn);
                ok = false;
            }
        } else fprintf(stderr, "ds4: [ptrain] init 的 ③ %s 没有 base.fnv, 核对不了底座(放行)\n", c->init);
        if (f) fclose(f);
        if (ok) fprintf(stderr, "ds4: [ptrain] 放大器 A/B 从 %s 读起(L%u..L%u), Adam 动量从零起\n", c->init, c->layer_lo, c->layer_hi);
    }
    if (ok) ok = q4_lora_train_alloc(e, c, r);
    if (ok && multi) ok = pt_layer_alloc(c, r);
    if (ok && multi && !c->nopack) ok = pt_pack_alloc(c, r);   /* 合批只接多层模式(只训末层的那条出口反传是按单题写的) */
    free(buf);
    if (ok) {   /* T = x·B 按总秩 K 开; 状态从缓存拿来的 ampT 是按 ② 的秩开的, 叠 ③ 后不够, 重开 */
        if (r->st.ampT) { ds4_gpu_tensor_free(r->st.ampT); r->st.ampT = NULL; }
        r->st.ampT = v41_alloc((uint64_t)cap * K * 4, &ok);
    }
    r->st.tsave = &r->save;
    const uint32_t TK = c->topk;
    r->tid = v41_alloc((uint64_t)cap * TK * 4, &ok); r->tp = v41_alloc((uint64_t)cap * TK * 4, &ok);
    r->trest = v41_alloc((uint64_t)cap * 4, &ok); r->loss = v41_alloc((uint64_t)cap * 4, &ok); r->wrow = v41_alloc((uint64_t)cap * 4, &ok);
    r->gxn = v41_alloc((uint64_t)cap * E * 4, &ok); r->gx = v41_alloc((uint64_t)cap * E * 4, &ok);
    r->ghc = v41_alloc((uint64_t)cap * HC * E * 4, &ok); r->gpre = v41_alloc((uint64_t)cap * HC * 4, &ok);
    r->gy = v41_alloc((uint64_t)cap * E * 4, &ok);
    r->T = v41_alloc((uint64_t)cap * K * 4, &ok); r->gT = v41_alloc((uint64_t)cap * K * 4, &ok);
    r->loss_h = xmalloc((size_t)cap * 4); r->wrow_h = xmalloc((size_t)cap * 4);
    r->dec_ids[0] = r->dec_ids[1] = -1;
    if (!ok) { fprintf(stderr, "ds4: [ptrain] 训练缓冲分配失败(maxlen %u)\n", cap); pt_run_free(r); }
    return ok;
}

void pt_run_free(pt_run *r) {
    pt_pack_free(r);   /* 槽的视图指着批态的缓冲: 先摘槽再放批态 */
    pt_layer_free(r);
    q4_lora_train_free(r);
    ds4_gpu_tensor **all[] = { &r->tid, &r->tp, &r->trest, &r->loss, &r->wrow, &r->gxn, &r->gx, &r->ghc, &r->gpre, &r->gy, &r->T, &r->gT };
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) if (*all[i]) { ds4_gpu_tensor_free(*all[i]); *all[i] = NULL; }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor **pl[] = { &r->gA[il], &r->gB[il], &r->mA[il], &r->vA[il], &r->mB[il], &r->vB[il], &r->save.moe_in[il], &r->save.hc_in[il], &r->save.pm_in[il] };
        for (size_t i = 0; i < sizeof pl / sizeof pl[0]; i++) if (*pl[i]) { ds4_gpu_tensor_free(*pl[i]); *pl[i] = NULL; }
    }
    r->st.tsave = NULL;
    v41_state_free(&r->st);   /* 放大器 A/B 与 ampT 在状态里, 由 v41_amp_free 一起放 */
    free(r->loss_h); r->loss_h = NULL; free(r->wrow_h); r->wrow_h = NULL;
}

/* 损失仍返回未归一的 KL 和；梯度按 loss_norm 选各段等权或本批各 token 等权(core_ptrain_norm.c)。
 * KL 核就地写梯度(读完 logits 就盖掉), 读回损失 = 同步, 之后才能覆盖教师表。 */
bool pt_loss_rows(const pt_cfg *c, pt_run *r, ds4_gpu_tensor *logits, uint32_t row, const pt_sample *s, uint32_t off, double *loss, uint32_t *ntok, ds4_gpu_tensor **glog) {
    const uint32_t m = s->m - off, V = DS4_N_VOCAB, TK = c->topk;   /* off = 落在前缀里的答案位(没有 logits 行), 表从第 off 位起 */
    const float scale = pt_loss_scale(c, r, m);
    const bool dec_w = c->dec_boost > 1.f && pt_loss_is_training();
    if (dec_w) {
        for (uint32_t k = 0; k < m; k++) {
            const size_t kk = (size_t)off + k;
            const int32_t y = s->sids[s->sa0 + kk];
            float w = 1.f;
            if ((r->dec_ids[0] >= 0 && y == r->dec_ids[0]) || (r->dec_ids[1] >= 0 && y == r->dec_ids[1])) {
                float py = 0.f, pmax = 0.f;
                for (uint32_t q = 0; q < TK; q++) {
                    const float pq = s->top_p[kk * TK + q];
                    if (pq > pmax) pmax = pq;
                    if (s->top_id[kk * TK + q] == y) py = pq;
                }
                if (py >= 0.5f && py >= pmax - 1e-6f) w = c->dec_boost;
            }
            r->wrow_h[k] = w;
        }
    }
    *glog = pt_rows(logits, row, m, V);
    bool ok = *glog && ds4_gpu_tensor_write(r->tid, 0, s->top_id + (size_t)off * TK, (uint64_t)m * TK * 4) &&
              ds4_gpu_tensor_write(r->tp, 0, s->top_p + (size_t)off * TK, (uint64_t)m * TK * 4) &&
              ds4_gpu_tensor_write(r->trest, 0, s->top_rest + off, (uint64_t)m * 4) &&
              (!dec_w || ds4_gpu_tensor_write(r->wrow, 0, r->wrow_h, (uint64_t)m * 4)) &&
              pt_loss_kl(c, r, *glog, logits, row, m, scale) &&
              ds4_gpu_tensor_read(r->loss, 0, r->loss_h, (uint64_t)m * 4) &&
              pt_split_mask(c, r, *glog, off, m);
    if (ok) { double l = 0; for (uint32_t k = 0; k < m; k++) l += r->loss_h[k]; *loss += l; *ntok += m; }
    if (ok && r->tail_on) for (uint32_t k = 0; k < m; k++) { r->tail_n++; r->tail_n1 += r->loss_h[k] > 1.f; r->tail_n2 += r->loss_h[k] > 2.f; }   /* 尾位计数(pt_run.tail_*) */
    r->dec_last = -1.0;
    if (ok && r->dec_on) for (uint32_t k = 0; k < m; k++) {   /* 决策位读数(见 pt_run.dec_*): 第 k 行预测的目标 = 答案第 off+k 位 */
        const size_t kk = (size_t)off + k;
        const int32_t y = s->sids[s->sa0 + kk];
        if (y != r->dec_ids[0] && y != r->dec_ids[1]) continue;
        r->dec_kl += r->loss_h[k]; r->dec_n++;
        r->dec_last = (r->dec_last < 0 ? 0.0 : r->dec_last) + r->loss_h[k];
        for (uint32_t q = 0; q < TK; q++) if (s->top_id[kk * TK + q] == y) { r->dec_tp += s->top_p[kk * TK + q]; break; }
    }
    return ok;
}

bool pt_step_sample(ds4_engine *e, const pt_cfg *c, pt_run *r, const pt_sample *s, int grad, double *loss_sum, uint32_t *ntok) {
    ds4_v41_state *st = &r->st;
    const ds4_model *mdl = &e->model;
    const uint32_t E = DS4_N_EMBD, HC = DS4_N_HC, K = r->K, cap = st->cap_tok;
    if (!pt_runnable(r, s)) return true;   /* 教师没给表(续算块超长)/ 超出 ctxlen / 非 one-hot 的长题不进 */
    /* ★前缀形态(10-25, core_ptrain.h pt_cfg.ctxlen)★: sn > cap 的 one-hot 样本, 前 pfx 位只做普通预填(全部层都跑 —— 解码器层的窗口也要前缀键;
     * 不存档、不反传、出口只算末行), 最后 n 位存档 + 反传。pfx 对齐到最大压缩比(pt_pfx_align): 组界不跨前缀/尾窗。
     * 损失只算尾窗里的目标: 第一个进损失的目标 token a0 = max(sa0, pfx+1), 表从第 off = a0−sa0 位起, 它的 logits 行 = a0−1−pfx。 */
    /* 前缀尽量推到第一个目标前(sa0−1 向下对齐): 尾窗只放要算损失的行; 但尾窗不得超 cap, 所以下界 sn−cap(向上对齐) —— 对话题(sa0 小)走的是下界。
     * 对齐粒度 pt_pfx_align()(最大压缩比): 前缀/尾窗的块界落在组界上, 见 core_ptrain.h */
    /* 第一个要算损失的目标 = sa0 + l0(l0 = 只当上下文的头几位, 分支续写料的学生前缀, pt_sample.l0; 老料 0) */
    uint32_t pfx = 0;
    const uint32_t off = pt_loss_offset(r, s, &pfx), n = s->sn - pfx;
    r->pfx = pfx;
    if (off >= s->m) return true;   /* 没有目标落在本次尾窗里，分母也必须排除它 */
    const uint32_t m = s->m - off, r0 = s->sa0 + off - 1u - pfx;
    const double q0 = pt_tick(c);
    /* ★按篇接力(pt_run.cont_s)★: 上一道刚好是这道的前缀(整段 [0, pfx) 逐 id 同, 状态里也正好 pfx 个位置)⇒ 不清状态、不预填, 直接接着算尾窗。
     * 同一篇 2.8 万位的轨迹切成 28 段时, 不接力每段都要从 0 重新预填(总量随篇长平方涨), 接力后每个位置只前向一次。 */
    const bool cont = pfx && r->cont_s && r->cont_s->sn == pfx && st->n_past == pfx && !c->poison && !memcmp(r->cont_s->sids, s->sids, (size_t)pfx * 4);
    r->cont_s = NULL;
    if (!cont) pt_state_reset(st);
    st->ced_skip = 0; st->head_last_only = 0;
    if (pfx && !cont) {
        v41_tsave *keep = st->tsave;
        /* 前缀块: 不存档; 出口只算末行(省 2048×129280 的 GEMM, 反正没人读)。★解码器回放关掉★: tsave=NULL + head_last_only 正好是生成路的
         * 条件(core_v41_forward.c do_replay), 回放让解码器层每块只跑末 140 行、窗口钳窄 —— 推理的近似, 训练的上下文要每层每位都算满。
         * 10-25 19:3x contcheck: 回放开着时从头预填与接力(全算)的段损失差 5.1e-3; 18:08/18:56 两趟 ctxlen 4096 的前缀都走了回放。 */
        const int rp = g_ds4_v41_replay;
        g_ds4_v41_replay = 0;
        st->tsave = NULL; st->head_last_only = 1;
        bool pok = true;
        for (uint32_t c0 = 0; pok && c0 < pfx; ) {
            const uint32_t nc = pfx - c0 < cap ? pfx - c0 : cap;
            pok = v41_forward(e, st, s->sids + c0, nc);
            c0 += nc;
        }
        g_ds4_v41_replay = rp;
        st->tsave = keep; st->head_last_only = 0;
        if (!pok) return false;
    }
    const uint64_t ringb = (uint64_t)DS4_N_SWA * DS4_N_HEAD_DIM * 4;
    if (pfx) for (uint32_t il = 0; il < DS4_N_LAYER; il++)   /* 环头快照: 尾窗前向末尾的环提交会把它盖成尾窗末 128 键, 逐层重算前还原(core_ptrain_layer.c) */
        if (r->ring_snap[il] && !ds4_gpu_tensor_copy(r->ring_snap[il], 0, st->win[il], 0, ringb)) return false;
    r->save.save_act = (grad && !c->poison) ? 1 : 0;
    const bool fwd_ok = v41_forward(e, st, s->sids + pfx, n);
    r->save.save_act = 0;
    if (!fwd_ok) return false;
    if (pfx) for (uint32_t il = 0; il < DS4_N_LAYER; il++)   /* 提交完的环头另存: 反传重算会把它还原成前缀那份, 反传完拷回来, 下一段才能接力 */
        if (r->ring_post[il] && !ds4_gpu_tensor_copy(r->ring_post[il], 0, st->win[il], 0, ringb)) return false;
    const double q1 = pt_tick(c);
    ds4_gpu_tensor *glog = NULL;
    bool ok = pt_loss_rows(c, r, st->logits, r0, s, off, loss_sum, ntok, &glog);
    r->dec_slot[0] = r->dec_last;
    const double q2 = pt_tick(c);
    double q3 = q2, q4 = q2;
    if (ok && grad && (c->layer_lo < DS4_N_LAYER - 1u || st->q4)) {
        if (st->q4) {
            ok = qwen4_exit_bwd(e, r, glog, r0, m, n);
            q3 = pt_tick(c);
            if (ok) ok = pt_layers_bwd(e, c, r, n);
            q4 = pt_tick(c);
        } else {
            /* 多层: 出口梯度铺回整段(答案位以外的行为 0) → RMSNorm → hc_pre 得末层输出处的 g_hc / g_pre, 再逐层往下 */
            ds4_gpu_tensor *gv = pt_rows(r->gxn, r0, m, E);
            ok = gv && ds4_gpu_tensor_fill_f32(r->gxn, 0.f, (uint64_t)n * E) &&
                 v41_exit_bwd_proj(mdl, e->weights.output, gv, glog, m) &&
                 ds4_gpu_bwd_rms_norm_tensor(r->gx, r->gxn, st->x, mdl->map, mdl->size, e->weights.output_norm->abs_offset, E, n, DS4_RMS_EPS, 0) &&
                 ds4_gpu_tensor_fill_f32(r->ghc, 0.f, (uint64_t)n * HC * E) &&
                 ds4_gpu_bwd_hc_pre_tensor(r->ghc, r->gpre, r->gx, st->hc, st->pre_mix, E, HC, n);
            q3 = pt_tick(c);
            if (ok) ok = pt_layers_bwd(e, c, r, n);
            q4 = pt_tick(c);
            if (gv) ds4_gpu_tensor_free(gv);
        }
    } else if (ok && grad) {
        const uint32_t il = DS4_N_LAYER - 1u;
        ds4_gpu_tensor *x = pt_rows(st->x, r0, m, E), *hc = pt_rows(st->hc, r0, m, (uint64_t)HC * E), *hcm = pt_rows(st->hc2, r0, m, (uint64_t)HC * E);
        ds4_gpu_tensor *pre = pt_rows(st->pre_mix, r0, m, HC), *post = pt_rows(st->post, r0, m, HC), *comb = pt_rows(st->comb, r0, m, (uint64_t)HC * HC);
        ds4_gpu_tensor *y = pt_rows(st->y, r0, m, E), *xin = pt_rows(r->save.moe_in[il], r0, m, E);
        ok = x && hc && hcm && pre && post && comb && y && xin &&
             v41_exit_bwd_proj(mdl, e->weights.output, r->gxn, glog, m) &&
             ds4_gpu_bwd_rms_norm_tensor(r->gx, r->gxn, x, mdl->map, mdl->size, e->weights.output_norm->abs_offset, E, m, DS4_RMS_EPS, 0) &&
             ds4_gpu_tensor_fill_f32(r->ghc, 0.f, (uint64_t)m * HC * E) &&
             ds4_gpu_bwd_hc_pre_tensor(r->ghc, r->gpre, r->gx, hc, pre, E, HC, m) &&
             ds4_gpu_bwd_hc_post_tensor(r->gy, NULL, NULL, NULL, r->ghc, y, hcm, post, comb, E, HC, m) &&
             ds4_gpu_bwd_amp_tensor(r->gA[il], r->gB[il], NULL, r->gy, xin, st->ampA[il], st->ampB[il], r->T, r->gT, m, E, K);
        ds4_gpu_tensor *vs[] = { x, hc, hcm, pre, post, comb, y, xin };
        for (size_t i = 0; i < sizeof vs / sizeof vs[0]; i++) if (vs[i]) ds4_gpu_tensor_free(vs[i]);
        q3 = q4 = pt_tick(c);   /* 只训末层: 出口到放大器是闭式的一段, 整段记在出口反传里 */
    }
    if (glog) ds4_gpu_tensor_free(glog);
    if (c->prof && grad) {   /* 只记训练题(评估/探针不算), 各段与整题墙钟对账: 段和 ≈ 墙钟, 差的就是段外的开销 */
        r->tm[PT_TM_FWD] += q1 - q0; r->tm[PT_TM_LOSS] += q2 - q1; r->tm[PT_TM_EXIT] += q3 - q2; r->tm[PT_TM_LAYERS] += q4 - q3;
        r->tm[PT_TM_Q] += pt_tick(c) - q0; r->tm_n++;
    }
    if (!ok) fprintf(stderr, "ds4: [ptrain] 样本前向/反传失败(长 %u, 答案 %u 行)\n", s->sn, m);
    if (ok && pfx) for (uint32_t il = 0; il < DS4_N_LAYER && ok; il++)
        if (r->ring_post[il]) ok = ds4_gpu_tensor_copy(st->win[il], 0, r->ring_post[il], 0, ringb) != 0;
    /* 前缀形态的样本(含第一段: 它没有前缀, 反传也不碰环头)跑完, 状态就是整段 [0, sn): 留给下一段接力。 poison 会把窗口填 NaN, 不接 */
    if (ok && c->ctxlen > c->maxlen && !c->poison && st->n_past == s->sn) r->cont_s = s;
    return ok;
}

bool pt_save_amp(const pt_cfg *c, pt_run *r, const char *dir) {
    mkdir(dir, 0755);
    const uint32_t E = DS4_N_EMBD, K = r->K;
    const uint64_t nel = (uint64_t)K * E;
    float *buf = xmalloc((size_t)nel * 4);
    bool ok = true;
    for (uint32_t il = c->layer_lo; il <= c->layer_hi && ok; il++) {
        char p[1200]; snprintf(p, sizeof p, "%s/amp_L%02u.bin", dir, il);
        FILE *f = fopen(p, "wb");
        if (!f) { ok = false; break; }
        /* 只写 ③ 那段(行 [k2, K)): ② 的前 k2 行是冻结的原件, 留在 ② 目录里, 挂载时引擎按秩拼回同一形状 */
        const uint64_t o2 = (uint64_t)r->k2 * E, n3 = nel - o2;
        const int32_t hd[3] = { (int32_t)E, (int32_t)(K - r->k2), 1 };   /* 1 = f32(训练产物原值落盘; 要省盘再走 fp4x32) */
        ok = fwrite(hd, 4, 3, f) == 3;
        if (ok) ok = ds4_gpu_tensor_read(r->st.ampA[il], o2 * 4, buf, n3 * 4) && fwrite(buf, 4, n3, f) == n3;
        if (ok) ok = ds4_gpu_tensor_read(r->st.ampB[il], o2 * 4, buf, n3 * 4) && fwrite(buf, 4, n3, f) == n3;
        fclose(f);
    }
    free(buf);
    if (ok) {   /* 底座指纹: ③ 是解在这一份 ② 上的, 引擎挂 ③ 时重算比对(core_v41_amp.c v41_pt_base_ok) */
        unsigned n = 0;
        const uint64_t h = (g_ds4_v41_amp_dir && g_ds4_v41_amp_dir[0]) ? ds4_gr_dir_fnv(g_ds4_v41_amp_dir, DS4_N_LAYER, &n) : DS4_GR_FNV_SEED;
        char p[1200]; snprintf(p, sizeof p, "%s/base.fnv", dir);
        FILE *f = fopen(p, "w");
        ok = f && fprintf(f, "%016llx %u\n", (unsigned long long)h, n) > 0;
        if (f) fclose(f);
    }
    if (ok) ok = pt_frozen_vq_save(c, dir);
    if (ok) ok = q4_lora_save(c, r, dir);
    if (!ok) fprintf(stderr, "ds4: [ptrain] ③ 落盘失败 %s\n", dir);
    return ok;
}
#endif /* !DS4_NO_GPU */
typedef int ds4_core_ptrain_bwd_nonempty_tu;
