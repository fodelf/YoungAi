/* gen_mini_v41_gguf.c — 生成用于三级分层缓存(VRAM/RAM/SSD)逐位对拍验证的紧凑同构 DeepSeek V4.1 Mini 模型。
 *
 * 产物(<out_dir>):
 *   - mini_v41.gguf          (~18 MB): 4 层(压缩比 0/1/2/2), E=512, 32 专家 top-4, DQVL v3(L0-1 13bit + L2-3 12bit)
 *                                      + fp4x32 骨架 + GPT-2 字节级 BPE 词表, 100% 走真实 V4.1 CUDA/Metal 核
 *   - engram_0.safetensors   (~1.1 MB): 4096 行 FP8(256B E4M3 + 8B UE8M0, 落在精确 FP4 E2M1 格点上供 DSE4 无损对拍)
 *   - engram_1.safetensors   (~1.1 MB): 同上第二张 engram 表
 *
 * 用法: ./gen_mini_v41_gguf <out_dir>
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "src/common/ds4_fp8.h"
#include "src/common/ds4_quantfmt.h"
#include "vq_fmt.h"

#define GGUF_MAGIC 0x46554747u
#define GGUF_VER   3u
#define GGUF_ALIGN 128u

enum {
    KV_U32 = 4, KV_I32 = 5, KV_F32 = 6, KV_BOOL = 7, KV_STR = 8, KV_ARR = 9, KV_U64 = 10
};
enum {
    T_F32 = 0, T_I32 = 26, T_I64 = 27, T_BF16 = 30, T_VQBLOB = 42, T_FP4X32 = 43, T_FP8_32X32 = 44
};

typedef struct { uint8_t *b; size_t len, cap; } buf_t;
static void b_reserve(buf_t *x, size_t add) {
    if (x->len + add <= x->cap) return;
    size_t nc = x->cap ? x->cap * 2u : 65536u;
    while (nc < x->len + add) nc *= 2u;
    x->b = (uint8_t *)realloc(x->b, nc);
    if (!x->b) { fprintf(stderr, "oom\n"); exit(1); }
    x->cap = nc;
}
static void b_put(buf_t *x, const void *p, size_t n) { b_reserve(x, n); memcpy(x->b + x->len, p, n); x->len += n; }
static void b_zero(buf_t *x, size_t n) { b_reserve(x, n); memset(x->b + x->len, 0, n); x->len += n; }
static void b_u8(buf_t *x, uint8_t v) { b_put(x, &v, 1); }
static void b_u32(buf_t *x, uint32_t v) { b_put(x, &v, 4); }
static void b_i32(buf_t *x, int32_t v) { b_put(x, &v, 4); }
static void b_u64(buf_t *x, uint64_t v) { b_put(x, &v, 8); }
static void b_f32(buf_t *x, float v) { b_put(x, &v, 4); }
static void b_str(buf_t *x, const char *s) { uint64_t n = strlen(s); b_u64(x, n); b_put(x, s, n); }
static void b_align(buf_t *x, size_t a) { size_t r = x->len % a; if (r) b_zero(x, a - r); }

static uint32_t n_kv = 0;
static void kv_u32(buf_t *m, const char *k, uint32_t v) { b_str(m, k); b_u32(m, KV_U32); b_u32(m, v); n_kv++; }
static void kv_u64(buf_t *m, const char *k, uint64_t v) { b_str(m, k); b_u32(m, KV_U64); b_u64(m, v); n_kv++; }
static void kv_f32(buf_t *m, const char *k, float v)    { b_str(m, k); b_u32(m, KV_F32); b_f32(m, v); n_kv++; }
static void kv_bool(buf_t *m, const char *k, uint8_t v) { b_str(m, k); b_u32(m, KV_BOOL); b_u8(m, v ? 1u : 0u); n_kv++; }
static void kv_str(buf_t *m, const char *k, const char *v) { b_str(m, k); b_u32(m, KV_STR); b_str(m, v); n_kv++; }
static void kv_arr_i32(buf_t *m, const char *k, const int32_t *v, uint32_t n) {
    b_str(m, k); b_u32(m, KV_ARR); b_u32(m, KV_I32); b_u64(m, n);
    for (uint32_t i = 0; i < n; i++) b_i32(m, v[i]);
    n_kv++;
}
static void kv_arr_u32(buf_t *m, const char *k, const uint32_t *v, uint32_t n) {
    b_str(m, k); b_u32(m, KV_ARR); b_u32(m, KV_U32); b_u64(m, n);
    for (uint32_t i = 0; i < n; i++) b_u32(m, v[i]);
    n_kv++;
}
static void kv_arr_u64(buf_t *m, const char *k, const uint64_t *v, uint32_t n) {
    b_str(m, k); b_u32(m, KV_ARR); b_u32(m, KV_U64); b_u64(m, n);
    for (uint32_t i = 0; i < n; i++) b_u64(m, v[i]);
    n_kv++;
}
static void kv_arr_f32(buf_t *m, const char *k, const float *v, uint32_t n) {
    b_str(m, k); b_u32(m, KV_ARR); b_u32(m, KV_F32); b_u64(m, n);
    for (uint32_t i = 0; i < n; i++) b_f32(m, v[i]);
    n_kv++;
}

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static uint32_t rnd_u32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rnd_sym(float amp) {
    return ((float)(int32_t)(rnd_u32() & 0xFFFFu) - 32768.0f) * (amp / 32768.0f);
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static uint16_t f32_to_f16_bits(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

typedef struct { char name[96]; uint32_t nd, type; uint64_t d[3], off; } tdesc_t;
static tdesc_t g_td[512];
static uint32_t g_nt = 0;

static uint8_t *add_tensor(buf_t *dat, const char *name, uint32_t type, uint32_t nd,
                           uint64_t d0, uint64_t d1, uint64_t d2, size_t nbytes) {
    b_align(dat, GGUF_ALIGN);
    tdesc_t *t = &g_td[g_nt++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->nd = nd; t->type = type; t->d[0] = d0; t->d[1] = d1; t->d[2] = d2; t->off = dat->len;
    b_zero(dat, nbytes);
    return dat->b + t->off;
}

static void add_f32_1d(buf_t *dat, const char *name, uint64_t n, float val, float jitter) {
    float *p = (float *)add_tensor(dat, name, T_F32, 1, n, 1, 1, (size_t)n * 4u);
    for (uint64_t i = 0; i < n; i++) p[i] = val + (jitter > 0.f ? rnd_sym(jitter) : 0.f);
}
static void add_f32_2d(buf_t *dat, const char *name, uint64_t d0, uint64_t d1, float amp) {
    float *p = (float *)add_tensor(dat, name, T_F32, 2, d0, d1, 1, (size_t)(d0 * d1) * 4u);
    for (uint64_t i = 0; i < d0 * d1; i++) p[i] = rnd_sym(amp);
}
static void add_bf16_2d(buf_t *dat, const char *name, uint64_t d0, uint64_t d1, float amp) {
    uint16_t *p = (uint16_t *)add_tensor(dat, name, T_BF16, 2, d0, d1, 1, (size_t)(d0 * d1) * 2u);
    for (uint64_t i = 0; i < d0 * d1; i++) p[i] = f32_to_bf16(rnd_sym(amp));
}
static void add_fp4_2d(buf_t *dat, const char *name, uint64_t d0, uint64_t d1, float amp, int is_out) {
    const uint64_t nel = d0 * d1, nblk = nel / 32u;
    uint8_t *dst = add_tensor(dat, name, T_FP4X32, 2, d0, d1, 1, (size_t)nblk * 17u);
    float * row = (float *)malloc((size_t)d0 * sizeof(float));
    for (uint64_t r = 0; r < d1; r++) {
        /* output.weight 只让可打印 ASCII 字节 token(id 42..98)占优, 防止 --temp 0 首步采到 EOS(id=1)提前停机 */
        const float a = (!is_out || (r >= 42u && r <= 98u)) ? amp : 0.0f;
        for (uint64_t c = 0; c < d0; c++) row[c] = a > 0.f ? rnd_sym(a) : 0.0f;
        ds4_quant_fp4x32(row, d0 / 32u, dst + (size_t)(r * (d0 / 32u)) * 17u);
    }
    free(row);
}

/* 构造 DQVL v3 层专家包: L0/L1 为 13-bit(nc=8192, 带位平面), L2/L3 为 12-bit(nc=4096);
 * 每个载荷起点取 %128==96 ⇒ ix(=pay+32+512*2=pay+1056)与 ex 均 128B 对齐, 驻留路与虚拟池路全过 vqs_blob_fits! */
static void add_vq_blob_v3(buf_t *dat, uint32_t layer, uint32_t nexp, uint32_t dim, uint32_t mid) {
    const int is_13b = (layer < 2u);
    const uint32_t nc = is_13b ? 8192u : 4096u;
    const uint32_t flags = is_13b ? 3u : 1u;
    buf_t b = {0};
    b_u32(&b, DS4VQ_BLOB_MAGIC);
    b_u32(&b, 3u);
    b_u32(&b, layer);
    b_u32(&b, nexp);
    const size_t slot_pos = b.len;
    b_zero(&b, (size_t)nexp * 3u * 8u);
    b_align(&b, 128u);
    const uint64_t cb_off = b.len;
    b_reserve(&b, (size_t)nc * 8u);
    for (size_t i = 0; i < (size_t)nc * 8u; i++) {
        /* 合法有限 E4M3: 符号随机, 阶码 3..7, 尾数 0..6(严禁 0x7f/0xff NaN) */
        const uint32_t u = rnd_u32();
        const uint8_t sign = (uint8_t)((u & 0x80u));
        const uint8_t exp  = (uint8_t)(3u + ((u >> 8) % 5u));
        const uint8_t mant = (uint8_t)((u >> 16) % 7u);
        b.b[b.len++] = (uint8_t)(sign | (exp << 3) | mant);
    }

    uint64_t slots[32 * 3];
    for (uint32_t e = 0; e < nexp; e++) {
        for (uint32_t w = 0; w < 3u; w++) {
            const uint32_t rows = (w == 2u) ? dim : mid;
            const uint32_t cols = (w == 2u) ? mid : dim;
            const uint32_t nidx = cols / 8u;
            const uint32_t mrow = (nidx * 12u + 7u) / 8u;
            while ((b.len % 128u) != 96u) b_u8(&b, 0);
            slots[e * 3u + w] = b.len;
            b_u32(&b, DS4VQ_MAT3_MAGIC);
            uint16_t d16 = 8u, n16 = (uint16_t)nc;
            b_put(&b, &d16, 2); b_put(&b, &n16, 2);
            b_u32(&b, rows); b_u32(&b, cols);
            b_u32(&b, flags); b_u32(&b, 12u);
            b_u64(&b, cb_off);
            /* 行增益随 (layer, e, w, r) 变化: 一旦分层缓存槽错位或漏拷, 输出 logits 立即失配 */
            for (uint32_t r = 0; r < rows; r++) {
                const float g = 0.02f + 0.001f * (float)((e + w * 3u + (r & 7u)) % 19u);
                const uint16_t gh = f32_to_f16_bits(g);
                b_put(&b, &gh, 2);
            }
            const size_t ix_bytes = (size_t)rows * mrow;
            b_reserve(&b, ix_bytes);
            for (size_t i = 0; i < ix_bytes; i++) b.b[b.len++] = (uint8_t)(rnd_u32() & 0xFFu);
            if (is_13b) {
                const size_t ex_bytes = ((size_t)rows * nidx + 7u) / 8u;
                b_reserve(&b, ex_bytes);
                for (size_t i = 0; i < ex_bytes; i++) b.b[b.len++] = (uint8_t)(rnd_u32() & 0xFFu);
            }
            b_zero(&b, 8u);
        }
    }
    memcpy(b.b + slot_pos, slots, sizeof(slots));
    char nm[64]; snprintf(nm, sizeof nm, "blk.%u.ffn_exps_vq.blob", layer);
    uint8_t *dst = add_tensor(dat, nm, T_VQBLOB, 1, b.len, 1, 1, b.len);
    memcpy(dst, b.b, b.len);
    free(b.b);
}

/* 写 GPT-2 字节级 BPE 词表(1024 词 = 9 个特殊 token + 256 单字节码点 + 759 扩展词) */
static void utf8_cp(char *out, uint32_t cp) {
    int n = 0;
    if (cp <= 0x7fu) out[n++] = (char)cp;
    else { out[n++] = (char)(0xc0u | (cp >> 6)); out[n++] = (char)(0x80u | (cp & 0x3fu)); }
    out[n] = '\0';
}
static uint32_t gpt2_cp(uint32_t b) {
    if ((b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || b >= 174u) return b;
    uint32_t n = 0;
    for (uint32_t x = 0; x < 256u; x++) {
        if ((x >= 33u && x <= 126u) || (x >= 161u && x <= 172u) || x >= 174u) continue;
        if (x == b) return 256u + n;
        n++;
    }
    return b;
}
static void emit_vocab_kv(buf_t *m) {
    static const char *spec[9] = {
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
        "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>", "｜DSML｜", "<｜deepseek_image｜>"
    };
    b_str(m, "tokenizer.ggml.tokens"); b_u32(m, KV_ARR); b_u32(m, KV_STR); b_u64(m, 1024u);
    for (int i = 0; i < 9; i++) b_str(m, spec[i]);
    for (uint32_t b = 0; b < 256u; b++) { char s[8]; utf8_cp(s, gpt2_cp(b)); b_str(m, s); }
    for (uint32_t i = 265u; i < 1024u; i++) { char s[32]; snprintf(s, sizeof s, "tok_%04u", i); b_str(m, s); }
    n_kv++;
    b_str(m, "tokenizer.ggml.merges"); b_u32(m, KV_ARR); b_u32(m, KV_STR); b_u64(m, 0u);
    n_kv++;
}

/* 写合成 FP8 engram 分片: 权重取精确 FP4 E2M1 格点对应的 E4M3 字节, 使 DSE4 转换后与原 FP8 分片输出逐字节全等 */
static void write_engram_shard(const char *path, uint32_t n_rows, uint32_t hd) {
    static const uint8_t fp4_e4m3[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    const uint64_t w_off = 4096u, w_sz = (uint64_t)n_rows * hd, s_sz = (uint64_t)n_rows * (hd / 32u);
    buf_t f = {0};
    const char *hdr = "{\"__metadata__\":{\"format\":\"pt\"}}";
    b_u64(&f, strlen(hdr)); b_put(&f, hdr, strlen(hdr));
    b_zero(&f, (size_t)(w_off - f.len));
    b_reserve(&f, (size_t)(w_sz + s_sz));
    for (uint64_t i = 0; i < w_sz; i++) f.b[f.len++] = fp4_e4m3[rnd_u32() & 15u];
    for (uint64_t i = 0; i < s_sz; i++) f.b[f.len++] = (uint8_t)(122u + (rnd_u32() % 4u)); /* 2^-5 .. 2^-2 */
    b_align(&f, 4096u);
    FILE *fp = fopen(path, "wb");
    if (!fp || fwrite(f.b, 1, f.len, fp) != f.len) { perror(path); exit(1); }
    fclose(fp);
    free(f.b);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <out_dir>\n", argv[0]); return 2; }
    const char *dir = argv[1];
    mkdir(dir, 0755);

    char eg0[512], eg1[512], gguf_path[512];
    snprintf(eg0, sizeof eg0, "%s/engram_0.safetensors", dir);
    snprintf(eg1, sizeof eg1, "%s/engram_1.safetensors", dir);
    snprintf(gguf_path, sizeof gguf_path, "%s/mini_v41.gguf", dir);
    write_engram_shard(eg0, 4096u, 256u);
    write_engram_shard(eg1, 4096u, 256u);

    buf_t meta = {0}, dat = {0};
    kv_str(&meta, "general.architecture", "deepseek4");
    kv_str(&meta, "general.name", "DeepSeek-V4.1-Mini-Test");
    kv_u32(&meta, "general.alignment", GGUF_ALIGN);
    kv_u32(&meta, "deepseek4.block_count", 4u);
    kv_u32(&meta, "deepseek4.embedding_length", 512u);
    kv_u32(&meta, "deepseek4.vocab_size", 1024u);
    kv_u32(&meta, "deepseek4.attention.head_count", 64u);
    kv_u32(&meta, "deepseek4.attention.head_count_kv", 1u);
    kv_u32(&meta, "deepseek4.attention.key_length", 512u);
    kv_u32(&meta, "deepseek4.attention.value_length", 512u);
    kv_u32(&meta, "deepseek4.rope.dimension_count", 64u);
    kv_u32(&meta, "deepseek4.attention.q_lora_rank", 256u);
    kv_u32(&meta, "deepseek4.attention.output_lora_rank", 128u);
    kv_u32(&meta, "deepseek4.attention.output_group_count", 8u);
    kv_u32(&meta, "deepseek4.expert_count", 32u);
    kv_u32(&meta, "deepseek4.expert_used_count", 4u);
    kv_u32(&meta, "deepseek4.expert_feed_forward_length", 512u);
    kv_u32(&meta, "deepseek4.expert_shared_count", 1u);
    kv_u32(&meta, "deepseek4.hash_layer_count", 0u);
    kv_u32(&meta, "deepseek4.attention.sliding_window", 128u);
    kv_u32(&meta, "deepseek4.attention.indexer.head_count", 32u);
    kv_u32(&meta, "deepseek4.attention.indexer.key_length", 128u);
    kv_u32(&meta, "deepseek4.attention.indexer.top_k", 64u);
    kv_u32(&meta, "deepseek4.hyper_connection.count", 4u);
    kv_u32(&meta, "deepseek4.hyper_connection.sinkhorn_iterations", 20u);

    const uint32_t cr[4] = {0u, 1u, 2u, 2u};
    const float clamp[4] = {10.0f, 10.0f, 10.0f, 10.0f};
    kv_arr_u32(&meta, "deepseek4.attention.compress_ratios", cr, 4u);
    kv_arr_f32(&meta, "deepseek4.swiglu_clamp_exp", clamp, 4u);
    kv_u64(&meta, "deepseek4.rope.scaling.original_context_length", 65536ULL);
    kv_f32(&meta, "deepseek4.rope.freq_base", 10000.0f);
    kv_f32(&meta, "deepseek4.rope.scaling.factor", 16.0f);
    kv_f32(&meta, "deepseek4.rope.scaling.yarn_beta_fast", 32.0f);
    kv_f32(&meta, "deepseek4.rope.scaling.yarn_beta_slow", 1.0f);
    kv_f32(&meta, "deepseek4.attention.compress_rope_freq_base", 160000.0f);
    kv_f32(&meta, "deepseek4.expert_weights_scale", 1.5f);
    kv_f32(&meta, "deepseek4.attention.layer_norm_rms_epsilon", 1.0e-20f);
    kv_f32(&meta, "deepseek4.hyper_connection.epsilon", 1.0e-6f);
    kv_bool(&meta, "deepseek4.expert_weights_norm", 1u);

    kv_u64(&meta, "deepseek4.context_length", 4096ULL);
    const int32_t kv_src[2] = {1, 2}, eng_l[2] = {1, 3};
    const uint64_t eng_r[2] = {4096ULL, 4096ULL};
    kv_arr_i32(&meta, "deepseek4.attention.kv_source_layers", kv_src, 2u);
    kv_arr_i32(&meta, "deepseek4.attention.index_source_layers", kv_src, 2u);
    kv_u32(&meta, "deepseek4.attention.candidate.source_layer", 2u);
    kv_u32(&meta, "deepseek4.attention.candidate.topk_blocks", 8u);
    kv_u32(&meta, "deepseek4.attention.candidate.block_size", 16u);
    kv_arr_i32(&meta, "deepseek4.engram.layer_ids", eng_l, 2u);
    kv_arr_u64(&meta, "deepseek4.engram.num_embeddings", eng_r, 2u);
    kv_str(&meta, "deepseek4.engram.0.table_path", eg0);
    kv_u64(&meta, "deepseek4.engram.0.weight_offset", 4096ULL);
    kv_u64(&meta, "deepseek4.engram.0.scale_offset", 4096ULL + 4096ULL * 256ULL);
    kv_str(&meta, "deepseek4.engram.1.table_path", eg1);
    kv_u64(&meta, "deepseek4.engram.1.weight_offset", 4096ULL);
    kv_u64(&meta, "deepseek4.engram.1.scale_offset", 4096ULL + 4096ULL * 256ULL);
    kv_u32(&meta, "deepseek4.engram.max_ngram_size", 4u);
    kv_u32(&meta, "deepseek4.engram.head_count", 8u);
    kv_u32(&meta, "deepseek4.engram.head_dim", 256u);
    kv_u32(&meta, "deepseek4.engram.vocab_size", 1024u);
    kv_u32(&meta, "deepseek4.engram.compressed_vocab_size", 1024u);
    kv_u32(&meta, "deepseek4.engram.pad_id_compressed", 0u);
    emit_vocab_kv(&meta);

    /* 顶层骨架与 engram 哈希张量 */
    add_fp4_2d(&dat, "token_embd.weight", 512u, 1024u, 0.08f, 0);
    add_f32_1d(&dat, "output_norm.weight", 512u, 1.0f, 0.02f);
    add_fp4_2d(&dat, "output.weight", 512u, 1024u, 0.12f, 1);

    int32_t *tmap = (int32_t *)add_tensor(&dat, "engram.token_map", T_I32, 1, 1024u, 1, 1, 1024u * 4u);
    for (int i = 0; i < 1024; i++) tmap[i] = i;
    int64_t *mult = (int64_t *)add_tensor(&dat, "engram.multipliers", T_I64, 2, 4u, 2u, 1, 8u * 8u);
    for (int i = 0; i < 8; i++) mult[i] = (int64_t)(1315423911ULL + (uint64_t)i * 2654435761ULL);
    int64_t *prim = (int64_t *)add_tensor(&dat, "engram.primes", T_I64, 3, 8u, 3u, 2u, 48u * 8u);
    int64_t *offs = (int64_t *)add_tensor(&dat, "engram.offsets", T_I64, 2, 24u, 2u, 1, 48u * 8u);
    static const int64_t p24[24] = {
        131,137,139,149,151,157,163,167, 173,179,181,191,193,197,199,211, 127,113,109,107,103,101,97,89
    };
    for (int e = 0; e < 2; e++) {
        int64_t cur = 0;
        for (int c = 0; c < 24; c++) {
            prim[e * 24 + c] = p24[c];
            offs[e * 24 + c] = cur;
            cur += p24[c]; /* sum = 3597 <= 4096 */
        }
    }

    /* 4 个 Transformer 层 */
    for (uint32_t l = 0; l < 4u; l++) {
        char nm[96];
        #define NM(fmt) (snprintf(nm, sizeof nm, fmt, l), nm)
        add_f32_2d(&dat, NM("blk.%u.hc_attn_fn.weight"), 2048u, 24u, 0.01f);
        add_f32_1d(&dat, NM("blk.%u.hc_attn_scale.weight"), 3u, 0.05f, 0.0f);
        add_f32_1d(&dat, NM("blk.%u.hc_attn_base.weight"), 24u, 0.0f, 0.1f);
        add_f32_1d(&dat, NM("blk.%u.attn_norm.weight"), 512u, 1.0f, 0.02f);
        add_fp4_2d(&dat, NM("blk.%u.attn_q_a.weight"), 512u, 256u, 0.05f, 0);
        add_f32_1d(&dat, NM("blk.%u.attn_q_a_norm.weight"), 256u, 1.0f, 0.02f);
        add_fp4_2d(&dat, NM("blk.%u.attn_q_b.weight"), 256u, 32768u, 0.05f, 0);
        add_fp4_2d(&dat, NM("blk.%u.attn_kv.weight"), 512u, 512u, 0.05f, 0);
        add_f32_1d(&dat, NM("blk.%u.attn_kv_a_norm.weight"), 512u, 1.0f, 0.02f);
        add_f32_1d(&dat, NM("blk.%u.attn_sinks.weight"), 64u, 0.0f, 0.0f);
        add_fp4_2d(&dat, NM("blk.%u.attn_output_a.weight"), 4096u, 1024u, 0.04f, 0);
        add_fp4_2d(&dat, NM("blk.%u.attn_output_b.weight"), 1024u, 512u, 0.04f, 0);
        if (l == 1u || l == 2u) {
            add_bf16_2d(&dat, NM("blk.%u.attn_compressor_kv.weight"), 512u, 512u, 0.05f);
            if (cr[l] > 1u) add_bf16_2d(&dat, NM("blk.%u.attn_compressor_gate.weight"), 512u, 512u, 0.05f);
            add_f32_1d(&dat, NM("blk.%u.attn_compressor_norm.weight"), 512u, 1.0f, 0.02f);
            add_bf16_2d(&dat, NM("blk.%u.indexer.wk.weight"), 512u, 128u, 0.05f);
            add_f32_1d(&dat, NM("blk.%u.indexer.k_norm.weight"), 128u, 1.0f, 0.02f);
            add_fp4_2d(&dat, NM("blk.%u.indexer.attn_q_b.weight"), 256u, 4096u, 0.05f, 0);
            add_bf16_2d(&dat, NM("blk.%u.indexer.proj.weight"), 512u, 32u, 0.05f);
        }
        add_f32_2d(&dat, NM("blk.%u.hc_ffn_fn.weight"), 2048u, 24u, 0.01f);
        add_f32_1d(&dat, NM("blk.%u.hc_ffn_scale.weight"), 3u, 0.05f, 0.0f);
        add_f32_1d(&dat, NM("blk.%u.hc_ffn_base.weight"), 24u, 0.0f, 0.1f);
        add_f32_1d(&dat, NM("blk.%u.ffn_norm.weight"), 512u, 1.0f, 0.02f);
        add_bf16_2d(&dat, NM("blk.%u.ffn_gate_inp.weight"), 512u, 32u, 0.3f);
        add_f32_1d(&dat, NM("blk.%u.exp_probs_b.bias"), 32u, 0.0f, 0.0f);
        add_vq_blob_v3(&dat, l, 32u, 512u, 512u);
        add_fp4_2d(&dat, NM("blk.%u.ffn_gate_shexp.weight"), 512u, 512u, 0.04f, 0);
        add_fp4_2d(&dat, NM("blk.%u.ffn_up_shexp.weight"), 512u, 512u, 0.04f, 0);
        add_fp4_2d(&dat, NM("blk.%u.ffn_down_shexp.weight"), 512u, 512u, 0.04f, 0);
        if (l == 1u || l == 3u) {
            const uint64_t d0 = 6144u, d1 = 2560u, w_el = d0 * d1, s_el = w_el / 1024u;
            uint8_t *wkv = add_tensor(&dat, NM("blk.%u.engram_wkv.weight"), T_FP8_32X32, 2, d0, d1, 1, (size_t)(w_el + s_el));
            for (uint64_t i = 0; i < w_el; i++) wkv[i] = (uint8_t)(((rnd_u32() & 1u) << 7) | (3u << 3) | (rnd_u32() % 5u));
            for (uint64_t i = 0; i < s_el; i++) wkv[w_el + i] = 121u; /* 2^-6 */
            add_f32_2d(&dat, NM("blk.%u.engram_q.weight"), 512u, 4u, 0.05f);
            add_f32_2d(&dat, NM("blk.%u.engram_k.weight"), 512u, 4u, 0.05f);
        }
        #undef NM
    }

    /* 拼装完整 GGUF v3 文件 */
    buf_t out = {0};
    b_u32(&out, GGUF_MAGIC);
    b_u32(&out, GGUF_VER);
    b_u64(&out, g_nt);
    b_u64(&out, n_kv);
    b_put(&out, meta.b, meta.len);
    for (uint32_t i = 0; i < g_nt; i++) {
        b_str(&out, g_td[i].name);
        b_u32(&out, g_td[i].nd);
        for (uint32_t d = 0; d < g_td[i].nd; d++) b_u64(&out, g_td[i].d[d]);
        b_u32(&out, g_td[i].type);
        b_u64(&out, g_td[i].off);
    }
    b_align(&out, GGUF_ALIGN);
    b_put(&out, dat.b, dat.len);

    FILE *fp = fopen(gguf_path, "wb");
    if (!fp || fwrite(out.b, 1, out.len, fp) != out.len) { perror(gguf_path); return 1; }
    fclose(fp);
    fprintf(stderr, "gen_mini_v41_gguf: wrote %s (%.2f MiB, %u tensors, %u kv) + engram_0/1.safetensors\n",
            gguf_path, (double)out.len / 1048576.0, g_nt, n_kv);
    free(meta.b); free(dat.b); free(out.b);
    return 0;
}
