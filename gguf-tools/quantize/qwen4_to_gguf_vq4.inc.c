/* qwen4_to_gguf_vq4.inc.c — DQVL v4 (dim=4 per-expert F16 cb + LE bitstream) blob writer. */

#define VQ4_BLOB_VER   4u
#define VQ4_MAT_MAGIC  DS4VQ_MAT4_MAGIC
#define VQ4_HDR        32u

typedef struct {
    int ok, nc, dim;
} vq4_info;

static vq4_info vq4_probe_layer_opt(const char *pre) {
    vq4_info r = {0, 0, 0};
    char n[192];
    snprintf(n, sizeof n, "%s.ffn.experts.0.vq.cb", pre);
    const v41_st_ent *cb0 = v41_st_find(&S, n);
    if (!cb0 || cb0->nd < 2) return r;
    r.nc = (int)cb0->shape[0];
    r.dim = (int)cb0->shape[1];
    r.ok = (r.dim == 4);
    return r;
}

static vq4_info vq4_probe_layer(const char *pre) {
    char n[192];
    snprintf(n, sizeof n, "%s.ffn.experts.0.vq.cb", pre);
    (void)need(n);
    return vq4_probe_layer_opt(pre);
}

static uint64_t vq4_payload_bytes(const char *pre, int e, const char *m, int *nc_out,
                                  uint64_t *rows_out, uint64_t *brow_out) {
    char n[192];
    snprintf(n, sizeof n, "%s.ffn.experts.%d.vq.cb", pre, e);
    const v41_st_ent *cb = need(n);
    if (cb->shape[1] != 4 || strcmp(cb->dtype, "F16")) die("DQV4 expects F16 [nc,4] cb");
    const int nc = (int)cb->shape[0];
    int nb = 0; while ((1 << nb) < nc) nb++;
    if (nb < 8 || nb > 12) die("DQV4 nbit out of 8..12");
    snprintf(n, sizeof n, "%s.ffn.experts.%d.%s.vq.idx", pre, e, m);
    const v41_st_ent *ix = need(n);
    snprintf(n, sizeof n, "%s.ffn.experts.%d.%s.vq.gain", pre, e, m);
    const v41_st_ent *g = need(n);
    if (ix->shape[0] != g->shape[0] || strcmp(g->dtype, "F16")) die("DQV4 gain shape/dtype mismatch");
    const uint64_t cols = (!strcmp(m, "w2")) ? (uint64_t)C.moe_ff : (uint64_t)C.hidden_size;
    const uint64_t brow = ((cols / 4u) * (uint64_t)nb + 7u) / 8u;
    if ((uint64_t)ix->shape[1] != brow) die("DQV4 idx brow mismatch");
    if (nc_out) *nc_out = nc;
    if (rows_out) *rows_out = (uint64_t)ix->shape[0];
    if (brow_out) *brow_out = brow;
    return VQ4_HDR + (uint64_t)ix->shape[0] * (2u + brow) + 8u;
}

static void plan_vqblob_v4(const char *pre, int L, int nexp, const char *gname) {
    static const char *mats[3] = {"w1", "w3", "w2"};
    uint64_t total = (16u + (uint64_t)nexp * 3u * 8u + 15u) & ~15ull;
    for (int e = 0; e < nexp; e++) {
        char n[192];
        snprintf(n, sizeof n, "%s.ffn.experts.%d.vq.cb", pre, e);
        const v41_st_ent *cb = need(n);
        total += ((uint64_t)cb->nbytes + 15u) & ~15ull;
    }
    for (int e = 0; e < nexp; e++) {
        for (int w = 0; w < 3; w++) {
            total += (vq4_payload_bytes(pre, e, mats[w], NULL, NULL, NULL) + 15u) & ~15ull;
        }
    }
    uint64_t ne[1] = {total};
    add_job_vq3(QJ_VQBLOB3, gname, DS4_GGT_VQBLOB, 1, ne, total, pre, L, NULL);
}

static uint64_t gen_vqblob_v4(const job_t *j) {
    const int L = j->layer, nexp = j->nexp;
    const char *pre = j->src;
    static const char *mats[3] = {"w1", "w3", "w2"};
    const uint64_t cb_start = (16u + (uint64_t)nexp * 3u * 8u + 15u) & ~15ull;
    uint64_t *cb_offs = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)nexp);
    uint64_t off = cb_start;
    for (int e = 0; e < nexp; e++) {
        char n[192];
        snprintf(n, sizeof n, "%s.ffn.experts.%d.vq.cb", pre, e);
        const v41_st_ent *cb = need(n);
        cb_offs[e] = off;
        off += ((uint64_t)cb->nbytes + 15u) & ~15ull;
    }
    const uint64_t payload_start = off;
    uint64_t total = payload_start;
    for (int e = 0; e < nexp; e++) {
        for (int w = 0; w < 3; w++) {
            total += (vq4_payload_bytes(pre, e, mats[w], NULL, NULL, NULL) + 15u) & ~15ull;
        }
    }
    uint8_t *o = buf(total);
    memset(o, 0, payload_start);
    const uint32_t hdr[4] = {DS4VQ_BLOB_MAGIC, VQ4_BLOB_VER, (uint32_t)L, (uint32_t)nexp};
    memcpy(o, hdr, 16);
    for (int e = 0; e < nexp; e++) {
        char n[192];
        snprintf(n, sizeof n, "%s.ffn.experts.%d.vq.cb", pre, e);
        const v41_st_ent *cb = need(n);
        memcpy(o + cb_offs[e], sdata(cb), cb->nbytes);
    }
    uint64_t *tab = (uint64_t *)(o + 16);
    off = payload_start;
    for (int e = 0; e < nexp; e++) {
        for (int w = 0; w < 3; w++) {
            int nc = 0;
            uint64_t rows = 0, brow = 0;
            const uint64_t pb = vq4_payload_bytes(pre, e, mats[w], &nc, &rows, &brow);
            const uint64_t cols = (w == 2) ? (uint64_t)C.moe_ff : (uint64_t)C.hidden_size;
            uint32_t nbit = 0; while ((1u << nbit) < (uint32_t)nc) nbit++;
            char ni[192], ng[192];
            snprintf(ni, sizeof ni, "%s.ffn.experts.%d.%s.vq.idx", pre, e, mats[w]);
            snprintf(ng, sizeof ng, "%s.ffn.experts.%d.%s.vq.gain", pre, e, mats[w]);
            const uint8_t *ixp = sdata(need(ni)), *gp = sdata(need(ng));
            tab[e * 3 + w] = off;
            uint8_t *p = o + off;
            const uint32_t mg = VQ4_MAT_MAGIC, r32 = (uint32_t)rows, c32 = (uint32_t)cols, flags = 0u;
            const uint16_t d16 = 4u, n16 = (uint16_t)nc;
            memcpy(p, &mg, 4); memcpy(p + 4, &d16, 2); memcpy(p + 6, &n16, 2);
            memcpy(p + 8, &r32, 4); memcpy(p + 12, &c32, 4);
            memcpy(p + 16, &flags, 4); memcpy(p + 20, &nbit, 4); memcpy(p + 24, &cb_offs[e], 8);
            memcpy(p + VQ4_HDR, gp, rows * 2u);
            memcpy(p + VQ4_HDR + rows * 2u, ixp, rows * brow);
            memset(p + VQ4_HDR + rows * (2u + brow), 0, 8u);
            const uint64_t apb = (pb + 15u) & ~15ull;
            if (apb > pb) memset(p + pb, 0, apb - pb);
            off += apb;
        }
    }
    free(cb_offs);
    if (off != total) die("v4 blob byte accounting mismatch");
    return total;
}
