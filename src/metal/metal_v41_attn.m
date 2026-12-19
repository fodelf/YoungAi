/* metal_v41_attn.m — V4.1 稀疏注意力 / indexer 三件 / 设备采样的 Metal 发射(2026-10-08)。契约 ds4_gpu_v41.h; 核在 metal/v41_attn.metal、v41_sample.metal。
 * Metal 没有解码整步 graph, 所以 posd 口径只是"位置从设备读"(核里支持), 暂存 prepare 三件在这里是按上限先长够(语义同 CUDA)。 */
#import "metal_v41.h"

static v41_scratch g_v41_cand_blk;   /* 候选块的 [n][nb] 分 + [n][nb] 标记 */

int ds4_gpu_v41_sparse_attn_tensor(ds4_gpu_tensor *o, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kv_win, const ds4_gpu_tensor *kv_comp, const ds4_gpu_tensor *idx,
                                   const void *model_map, uint64_t model_size, uint64_t sink_offset, uint32_t n_tok, uint32_t pos0, uint32_t window, uint32_t ng,
                                   uint32_t topk, uint32_t ratio, uint32_t n_head, uint32_t head_dim, float scale, int full_block, int ring, uint32_t win_lo,
                                   const ds4_gpu_tensor *posd, uint32_t pos_cap) {
    (void)ratio; (void)pos_cap;
    if (!o || !q || !kv_win || head_dim != 512u || (n_head % 8u) || n_tok == 0) { fprintf(stderr, "ds4: [v41-metal] sparse attn 只实现 head_dim 512、头数 8 的倍数\n"); return 0; }
    if (!full_block && !ring) { fprintf(stderr, "ds4: [v41-metal] sparse attn: 主路窗口必须是环(decode.md D1)\n"); return 0; }
    if (ds4_gpu_tensor_bytes(kv_win) < (uint64_t)(window + n_tok) * head_dim * 4) { fprintf(stderr, "ds4: [v41-metal] 窗口缓冲不够 %u+%u 行\n", window, n_tok); return 0; }
    uint64_t so = 0;
    id<MTLBuffer> sb = v41_model_buf(model_map, model_size, sink_offset, (uint64_t)n_head * 4, &so, "v41 sink");
    if (!sb) return 0;
    const int hasc = kv_comp && idx;
    v41_attn_args a = { pos0, window, hasc ? ng : 0u, hasc ? topk : 0u, n_head, head_dim, full_block ? n_tok : 0u, ring ? 1u : 0u, win_lo, posd ? 1u : 0u, hasc ? 1u : 0u, 0,
                        scale, 0, 0, 0 };
    /* ★解码小批分段(2026-10-17 M5)★: n ≤ 8 时原核一 threadgroup 串行扫全部键, 长上下文下 GPU 只开 n×8 个 threadgroup。
     * 键按 V41_ATTN_SPLIT_KEYS 一段分到 grid.z(最多 V41_ATTN_SPLIT_MAX 段), 再由 reduce 核合并(在线 softmax 的 max/sum 合法合并)。
     * 段数按实际可见键数估(主机知道位置时: 窗口里可见行 + 实际可选压缩组); 设备位置(posd)时只能按上限。
     * 32 键一段、最多 32 段是这个核的形状参数(与瓦片尺寸同类, 不随请求变): 部分和暂存 = n·头·S·(hd+2)·4 B, S 封顶也是给暂存封顶。 */
    enum { V41_ATTN_SPLIT_KEYS = 32u, V41_ATTN_SPLIT_MAX = 32u };
    uint64_t kmax = (uint64_t)window + n_tok + (hasc ? topk : 0u);
    if (!posd) {
        const uint64_t vis = (uint64_t)pos0 + n_tok;
        const uint64_t kw = (full_block ? (uint64_t)window + n_tok : (vis < (uint64_t)window + n_tok ? vis : (uint64_t)window + n_tok));
        const uint64_t kc = hasc ? (ng < topk ? ng : topk) : 0u;
        if (kw + kc < kmax) kmax = kw + kc;
    }
    uint32_t S = (uint32_t)((kmax + V41_ATTN_SPLIT_KEYS - 1u) / V41_ATTN_SPLIT_KEYS);
    if (S > V41_ATTN_SPLIT_MAX) S = V41_ATTN_SPLIT_MAX;
    if (n_tok <= DS4_V41_GEMV_MAX_TOK && S > 1u) {
        static v41_scratch g_attn_part;
        id<MTLBuffer> pb = v41_grow(&g_attn_part, (uint64_t)n_tok * n_head * S * (head_dim + 2u) * 4u, "v41 attn split");
        if (pb) {
            a.pad = S;
            v41_bind b1[] = { V41_A(a), V41_B(pb, 0), V41_T(q), V41_T(kv_win), V41_T(kv_comp), V41_T(idx), V41_T(posd) };
            if (!v41_launch("kernel_v41_sparse_attn_split", b1, 7, MTLSizeMake(n_tok, n_head / 8u, S), MTLSizeMake(256, 1, 1))) return 0;
            v41_bind b2[] = { V41_A(a), V41_T(o), V41_B(pb, 0), V41_B(sb, (NSUInteger)so) };
            return v41_launch("kernel_v41_sparse_attn_reduce", b2, 4, MTLSizeMake(n_tok, n_head / 8u, 1), MTLSizeMake(256, 1, 1));
        }
    }
    v41_bind b[] = { V41_A(a), V41_T(o), V41_T(q), V41_T(kv_win), V41_T(kv_comp), V41_T(idx), V41_B(sb, (NSUInteger)so), V41_T(posd) };
    /* 预填(n_tok > 8)、推理路: simdgroup MMA 版, 压缩 KV 先预解成 half(half 激活, 门是 NLL; 训练原语留在下面的 f32 原核, 见 ds4_gpu_v41_set_half_prefill) */
    if (g_v41_half_prefill && n_tok > DS4_V41_GEMV_MAX_TOK) {
        static v41_scratch g_ckv_half;
        id<MTLBuffer> kh = nil;
        if (hasc && ng > 0u && !posd) {
            kh = v41_grow(&g_ckv_half, (uint64_t)ng * 512u * 2u, "v41 ckv half");
            if (kh) {
                v41_bind bp[] = { V41_T(kv_comp), V41_B(kh, 0), V41_A(ng) };
                if (!v41_launch("kernel_v41_ckv_predecode", bp, 3, MTLSizeMake(ng, 1, 1), MTLSizeMake(128, 1, 1))) return 0;
                a.pad = 1u;
            }
        }
        v41_bind bm[] = { V41_A(a), V41_T(o), V41_T(q), V41_T(kv_win), V41_T(kv_comp), V41_T(idx), V41_B(sb, (NSUInteger)so), V41_T(posd),
                          kh ? V41_B(kh, 0) : V41_B(sb, (NSUInteger)so) };
        return v41_launch("kernel_v41_sparse_attn_mma", bm, 9, MTLSizeMake(n_tok, n_head / 8u, 1), MTLSizeMake(128, 1, 1));
    }
    return v41_launch("kernel_v41_sparse_attn", b, 8, MTLSizeMake(n_tok, n_head / 8u, 1), MTLSizeMake(256, 1, 1));
}
int ds4_gpu_v41_attn_scratch_prepare(uint32_t n_tok, uint32_t n_head, uint32_t head_dim) { (void)n_tok; (void)n_head; (void)head_dim; return 1; }   /* 标量核不用暂存 */
int ds4_gpu_v41_indexer_scratch_prepare(uint32_t n_tok, uint32_t n_head) { (void)n_tok; (void)n_head; return 1; }
void ds4_gpu_v41_set_indexer_mma(int on) { (void)on; }   /* Metal 只有标量打分核(张量核版是 CUDA 的默认路, 2026-10-20); 开关在这里没有对象 */

static uint32_t v41_cand_ns(uint32_t ng, uint32_t bs, uint32_t cap) { const uint64_t full = (uint64_t)cap * bs; return full < ng ? (uint32_t)full : ng; }
int ds4_gpu_v41_indexer_score_tensor(ds4_gpu_tensor *score, const ds4_gpu_tensor *q, const ds4_gpu_tensor *k, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *cand_list,
                                     uint32_t cand_bs, uint32_t cand_cap, uint32_t n_tok, uint32_t pos0, uint32_t ng, uint32_t n_head, uint32_t dk, uint32_t ratio,
                                     const ds4_gpu_tensor *posd) {
    if (!score || !q || !k || !weights || (dk % 32u) || ratio == 0 || n_tok == 0) return 0;
    if (dk / 32u > 4u) { fprintf(stderr, "ds4: [v41-metal] indexer 打分核只实现 dk ≤ 128\n"); return 0; }
    if (posd && n_tok > 8u) return 0;
    if (ng == 0) return 1;
    if (cand_list && (cand_bs == 0u || cand_cap == 0u)) return 0;
    const uint32_t ns = cand_list ? v41_cand_ns(ng, cand_bs, cand_cap) : ng;
    uint32_t gblocks = (ns + 7u) / 8u;
    if (gblocks > 65535u) gblocks = 65535u;
    v41_idx_args a = { pos0, ng, n_head, dk, ratio, posd ? 1u : 0u, cand_list ? 1u : 0u, cand_bs, cand_cap, n_tok, 0, 0 };
    v41_bind b[] = { V41_A(a), V41_T(score), V41_T(q), V41_T(k), V41_T(weights), V41_T(cand_list), V41_T(posd) };
    return v41_launch("kernel_v41_indexer_score", b, 7, MTLSizeMake(n_tok, gblocks, 1), MTLSizeMake(256, 1, 1));
}
int ds4_gpu_v41_candidate_scratch_prepare(uint32_t n_tok, uint32_t nb) {
    if (n_tok == 0u || nb == 0u) return 1;
    return v41_grow(&g_v41_cand_blk, (uint64_t)n_tok * nb * 5u, "v41 候选块") ? 1 : 0;
}
int ds4_gpu_v41_candidate_blocks_tensor(ds4_gpu_tensor *cand_list, const ds4_gpu_tensor *score, uint32_t n_tok, uint32_t pos0, uint32_t ng, uint32_t ratio,
                                        uint32_t topk_blocks, uint32_t block_size, const ds4_gpu_tensor *posd) {
    if (!cand_list || !score || block_size == 0 || ratio == 0 || topk_blocks == 0 || n_tok == 0) return 0;
    if (posd && n_tok > 8u) return 0;
    if (ng == 0) return 1;
    const uint32_t nb = (ng + block_size - 1u) / block_size;
    id<MTLBuffer> blk = v41_grow(&g_v41_cand_blk, (uint64_t)n_tok * nb * 5u, "v41 候选块");
    if (!blk) return 0;
    v41_cand_args a = { pos0, ng, ratio, topk_blocks, block_size, posd ? 1u : 0u, n_tok, nb };
    v41_bind b[] = { V41_A(a), V41_T(cand_list), V41_T(score), V41_T(posd), V41_B(blk, 0) };
    return v41_launch("kernel_v41_candidate", b, 5, MTLSizeMake(n_tok, 1, 1), MTLSizeMake(256, 1, 1));
}
int ds4_gpu_v41_indexer_topk_tensor(ds4_gpu_tensor *idx, const ds4_gpu_tensor *score, uint32_t n_tok, uint32_t ng, uint32_t topk, uint32_t ratio, const ds4_gpu_tensor *posd,
                                    const ds4_gpu_tensor *cand_list, uint32_t cand_bs, uint32_t cand_cap) {
    if (!idx || !score || topk == 0 || n_tok == 0) return 0;
    if (posd && (n_tok > 8u || ratio == 0u)) return 0;
    if (cand_list && (cand_bs == 0u || cand_cap == 0u)) return 0;
    if (ng == 0) return 1;
    v41_idx_args a = { 0, ng, 0, 0, ratio, posd ? 1u : 0u, cand_list ? 1u : 0u, cand_bs, cand_cap, n_tok, topk, 0 };
    v41_bind b[] = { V41_A(a), V41_T(idx), V41_T(score), V41_T(posd), V41_T(cand_list) };
    return v41_launch("kernel_v41_topk", b, 5, MTLSizeMake(n_tok, 1, 1), MTLSizeMake(256, 1, 1));
}
static inline uint32_t v41_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float v41_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int v41_h_finite(float f) { return (v41_f2u(f) & 0x7f800000u) != 0x7f800000u; }
static inline uint32_t v41_h_fkey(float f) { const uint32_t u = v41_f2u(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
static inline uint64_t v41_h_mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31; return x;
}
static inline float v41_h_u01(uint64_t seed, int32_t pos, uint32_t i, uint32_t salt) {
    const uint64_t x = v41_h_mix64(seed ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(uint32_t)pos +
                                           0xD1B54A32D192ED03ULL * (uint64_t)i +
                                           0x8CB92BA72F3D8DD7ULL * (uint64_t)(salt + 1u)));
    const uint32_t m = (uint32_t)(x >> 41);
    const uint64_t r = x << 23;
    const int n = r ? __builtin_clzll(r) : 41;
    return v41_u2f(((uint32_t)(126 - n) << 23) | m);
}
static inline uint64_t v41_h_fixw(float e) {
    const double s = (double)e * 65536.0;
    const double ip = floor(s);
    uint64_t hi = (uint64_t)ip;
    uint64_t lo = (uint64_t)((s - ip) * 16777216.0 + 0.5);
    if (lo >= 16777216ULL) { lo -= 16777216ULL; hi += 1ULL; }
    return (hi << 32) | lo;
}
static uint32_t v41_h_radix_select(const float *l, uint32_t V, uint32_t floor_key, int mass, float M, float inv_T, uint64_t target) {
    uint32_t prefix = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        uint64_t hist[256]; memset(hist, 0, sizeof(hist));
        for (uint32_t i = 0; i < V; i++) {
            const float v = l[i];
            if (!v41_h_finite(v)) continue;
            const uint32_t k = v41_h_fkey(v);
            if (k < floor_key || (k & mask) != prefix) continue;
            const uint64_t w = mass ? v41_h_fixw((float)exp((double)(v - M) * (double)inv_T)) : 1ULL;
            hist[(k >> shift) & 0xFFu] += w;
        }
        uint64_t cum = 0ULL, rest = target; uint32_t sel = 0u;
        for (int b = 255; b >= 0; b--) {
            const uint64_t hv = hist[b];
            cum += hv;
            if (cum >= target) { sel = (uint32_t)b; rest = target - (cum - hv); break; }
        }
        prefix |= (sel << shift);
        target = rest;
        if (target == 0ULL) return 0u;
    }
    return prefix;
}
static uint32_t v41_h_gate(const float *l, uint32_t V, float inv_T, float min_p, uint32_t top_k, float top_p, float *M_out, int32_t *Mi_out) {
    float M = -1e38f; int32_t Mi = -1;
    for (uint32_t i = 0; i < V; i++) {
        const float v = l[i];
        if (v41_h_finite(v) && (Mi < 0 || v > M)) { M = v; Mi = (int32_t)i; }
    }
    *M_out = M; *Mi_out = Mi;
    if (Mi < 0) return 0u;
    uint32_t cut = 0u;
    if (min_p > 0.0f) cut = v41_h_fkey((float)((double)M + log((double)min_p) / (double)inv_T));
    uint32_t kfloor = 0u;
    if (top_k > 0u && top_k < V) {
        kfloor = v41_h_radix_select(l, V, 0u, 0, M, inv_T, (uint64_t)top_k);
        if (kfloor > cut) cut = kfloor;
    }
    if (top_p < 1.0f) {
        uint64_t Z = 0ULL;
        for (uint32_t i = 0; i < V; i++) {
            const float v = l[i];
            if (!v41_h_finite(v) || v41_h_fkey(v) < kfloor) continue;
            Z += v41_h_fixw((float)exp((double)(v - M) * (double)inv_T));
        }
        uint64_t target = (uint64_t)ceil((double)(Z >> 32) * (double)top_p) * 4294967296ULL +
                          (uint64_t)ceil((double)(Z & 0xFFFFFFFFULL) * (double)top_p);
        if (target > Z) target = Z;
        if (target == 0ULL) target = 1ULL;
        const uint32_t pfloor = v41_h_radix_select(l, V, kfloor, 1, M, inv_T, target);
        if (pfloor > cut) cut = pfloor;
    }
    return cut;
}
static int v41_sample_host_fallback(ds4_gpu_tensor *out, const ds4_gpu_tensor *logits, const ds4_gpu_tensor *qlogits,
                                    const ds4_gpu_tensor *pos, const ds4_gpu_tensor *tok, const v41_sample_args *a) {
    if (!v41_host_sync()) return 0;
    uint8_t *ob = (uint8_t *)[ds4_gpu_tensor_buffer(out) contents];
    const uint8_t *lb = (const uint8_t *)[ds4_gpu_tensor_buffer(logits) contents];
    const uint8_t *pb = (const uint8_t *)[ds4_gpu_tensor_buffer(pos) contents];
    const uint8_t *tb = (const uint8_t *)[ds4_gpu_tensor_buffer(tok) contents];
    const uint8_t *qb = qlogits ? (const uint8_t *)[ds4_gpu_tensor_buffer(qlogits) contents] : NULL;
    if (!ob || !lb || !pb || !tb || (a->has_q && !qb)) return 0;
    int32_t *out_p = (int32_t *)(ob + ds4_gpu_tensor_offset(out));
    const float *log_p = (const float *)(lb + ds4_gpu_tensor_offset(logits));
    const float *qlog_p = qb ? (const float *)(qb + ds4_gpu_tensor_offset(qlogits)) : NULL;
    const int32_t *pos_p = (const int32_t *)(pb + ds4_gpu_tensor_offset(pos));
    const int32_t *tok_p = (const int32_t *)(tb + ds4_gpu_tensor_offset(tok));
    const uint32_t V = a->V, salt_g = 2u * a->stream, salt_a = 2u * a->stream + 1u;
    for (uint32_t blk = 0; blk < a->n_rows; blk++) {
        const uint32_t r = a->row0 + blk;
        const float *l = log_p + (uint64_t)r * V;
        const int32_t p = pos_p[r];
        const int32_t d = (blk + 1u < a->n_rows) ? tok_p[r + 1u] : -1;
        int haveq = (d >= 0 && a->has_q != 0u && qlog_p != NULL);
        const float *lq = haveq ? (qlog_p + (uint64_t)blk * V) : NULL;
        int32_t *o = out_p + 4u * blk;
        float M = 0.0f, Mq = 0.0f; int32_t Mi = -1, Mqi = -1;
        const uint32_t cut = v41_h_gate(l, V, a->inv_T, a->min_p, a->top_k, a->top_p, &M, &Mi);
        if (Mi < 0) { o[0] = o[1] = o[2] = o[3] = 0; continue; }
        uint32_t cutq = 0u; double Zp = 1.0, Zq = 1.0;
        if (haveq) {
            cutq = v41_h_gate(lq, V, a->inv_T, a->min_p, a->top_k, a->top_p, &Mq, &Mqi);
            if (Mqi < 0) haveq = 0;
        }
        if (haveq) {
            double zp = 0.0, zq = 0.0;
            for (uint32_t i = 0; i < V; i++) {
                const float v = l[i], vq = lq[i];
                if (v41_h_finite(v) && v41_h_fkey(v) >= cut) zp += exp((double)(v - M) * (double)a->inv_T);
                if (v41_h_finite(vq) && v41_h_fkey(vq) >= cutq) zq += exp((double)(vq - Mq) * (double)a->inv_T);
            }
            Zp = zp; Zq = zq;
        }
        double gb = -1e300, gxb = -1e300, zk = 0.0, md = 0.0, mqd = 0.0;
        int32_t gi = -1, gxi = -1;
        for (uint32_t i = 0; i < V; i++) {
            const float v = l[i];
            if (haveq && (int32_t)i == d) {
                const float vq = lq[i];
                mqd = (v41_h_finite(vq) && v41_h_fkey(vq) >= cutq) ? exp((double)(vq - Mq) * (double)a->inv_T) : 0.0;
            }
            if (!v41_h_finite(v) || v41_h_fkey(v) < cut) continue;
            const double m = exp((double)(v - M) * (double)a->inv_T);
            zk += m;
            if ((int32_t)i == d) md = m;
            const double u = (double)v41_h_u01(a->seed, p, i, salt_g);
            const double g = -log(-log1p(-u));
            const double key = (double)v * (double)a->inv_T + g;
            if (gi < 0 || key > gb) { gb = key; gi = (int32_t)i; }
            if (haveq) {
                const float vq = lq[i];
                const double qm = (v41_h_finite(vq) && v41_h_fkey(vq) >= cutq) ? exp((double)(vq - Mq) * (double)a->inv_T) : 0.0;
                const double rres = m / Zp - qm / Zq;
                if (rres > 0.0) { const double rk = log(rres) + g; if (gxi < 0 || rk > gxb) { gxb = rk; gxi = (int32_t)i; } }
            } else if ((int32_t)i != d && (gxi < 0 || key > gxb)) { gxb = key; gxi = (int32_t)i; }
        }
        int32_t acc = 0;
        if (d >= 0) {
            const double pd = (zk > 0.0) ? (md / zk) : 0.0;
            if (pd <= 0.0) acc = 0;
            else if (gxi < 0) acc = 1;
            else if (haveq) { const double qd = (Zq > 0.0) ? (mqd / Zq) : 0.0; acc = (qd <= 0.0 || (double)v41_h_u01(a->seed, p, (uint32_t)d, salt_a) < pd / qd) ? 1 : 0; }
            else acc = ((double)v41_h_u01(a->seed, p, (uint32_t)d, salt_a) < pd) ? 1 : 0;
        }
        o[0] = gi >= 0 ? gi : Mi; o[1] = acc; o[2] = gxi >= 0 ? gxi : o[0]; o[3] = Mi;
    }
    return 1;
}

int ds4_gpu_v41_sample_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *logits, uint32_t row0, uint32_t n_rows, uint32_t n_vocab, const ds4_gpu_tensor *pos,
                              const ds4_gpu_tensor *tok, const ds4_gpu_sample_params *sp, const ds4_gpu_tensor *qlogits) {
    if (!out || !logits || !pos || !tok || !sp || n_rows == 0u || n_vocab == 0u) return 0;
    if (!(sp->temperature > 0.0f)) return 0;
    const uint64_t last = (uint64_t)row0 + n_rows;
    if (ds4_gpu_tensor_bytes(out) < (uint64_t)n_rows * 16u || ds4_gpu_tensor_bytes(logits) < last * n_vocab * 4u || ds4_gpu_tensor_bytes(pos) < last * 4u ||
        ds4_gpu_tensor_bytes(tok) < last * 4u) return 0;
    if (qlogits && (row0 != 0u || (n_rows > 1u && ds4_gpu_tensor_bytes(qlogits) < (uint64_t)(n_rows - 1u) * n_vocab * 4u))) return 0;
    float top_p = sp->top_p; if (!(top_p > 0.0f) || top_p > 1.0f) top_p = 1.0f;
    v41_sample_args a;
    memset(&a, 0, sizeof a);
    a.seed = sp->seed; a.V = n_vocab; a.row0 = row0; a.n_rows = n_rows; a.top_k = sp->top_k > 0 ? (uint32_t)sp->top_k : 0u; a.stream = sp->stream;
    a.has_q = qlogits ? 1u : 0u; a.inv_T = 1.0f / sp->temperature; a.min_p = sp->min_p > 0.0f ? sp->min_p : 0.0f; a.top_p = top_p;
    static int sample_use_cpu = -1;
    if (sample_use_cpu < 0) {
        const char *fe = getenv("DS4_METAL_FORCE_CPU_SAMPLE");
        sample_use_cpu = (fe && fe[0] && fe[0] != '0') ? 1 : 0;
    }
    if (!sample_use_cpu) {
        if (!g_initialized && !ds4_gpu_init()) return 0;
        id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_v41_sample");
        if (pso && pso.maxTotalThreadsPerThreadgroup >= 256) {
            v41_bind b[] = { V41_A(a), V41_T(out), V41_T(logits), V41_T(qlogits), V41_T(pos), V41_T(tok) };
            return v41_launch("kernel_v41_sample", b, 6, MTLSizeMake(n_rows, 1, 1), MTLSizeMake(256, 1, 1));
        }
        sample_use_cpu = 1;
        fprintf(stderr, "ds4: [v41-metal] kernel_v41_sample pipeline 不可用 (%s), 自动回退 CPU 采样\n",
                ds4_engine_v41_last_error()[0] ? ds4_engine_v41_last_error() : "unsupported");
        ds4_v41_error_clear();
    }
    return v41_sample_host_fallback(out, logits, qlogits, pos, tok, &a);
}
