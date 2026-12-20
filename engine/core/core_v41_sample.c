/* core_v41_sample.c — V4.1 生成路"取下一个 token"的分岔(2026-09-28): 设备采样核 / 设备 argmax / 主机惩罚路, 以及验证批结果的拼装。
 *
 * 为什么单拆一个文件: 09-28 采样默认改成模型卡配方(温 1.0)之后, 请求不带 temperature 就走采样路; 09-28 尺(真实 CFO 请求, 同一二进制):
 * 贪心纯解码 29.24 t/s / 采样纯解码 28.92 / 贪心+投机 42.49 —— 主机采样本身每步只贵 0.32 ms(1%), 真正丢的是投机(−32%)。
 * 投机要在采样下成立, 验证就得是拒绝采样(接受 ⇔ 均匀数 < 目标分布给草稿的概率, 拒绝从残差抽), 那一步的分子分母都在设备上,
 * 所以采样搬进设备核(cuda_v41_sample.inc.cu), 主机只读 16 B/行 —— 与贪心路 argmax 同一个槽位、同一条读回路。
 *
 * 三条路的分岔(core_v41_api.c 决定, 这里执行):
 *   温度 ≤ 0 且无惩罚 → 设备 argmax(老路一字不动, 门 = 温 0 输出逐字节回归);
 *   温度 > 0 且无惩罚 → 设备采样核(st->dev_sample), 投机照走;
 *   任一惩罚非零     → 读回整行, 主机罚完交给 V4 路同一份采样器(温 0 时它给 argmax); 惩罚要看 token 史, 投机不接。
 * 出错会怎样: want 拼错(接受位填了残差或反之)⇒ 投机与纯解码分布分叉, 采样下看不出逐字节, 门在 tests/cuda_sample_selftest.c
 * (核的边缘分布 = 目标分布)与 d1 的 dflt 模式(贪心路逐字节)。 */
#include "core_internal.h"
#include <stdarg.h>

static pthread_mutex_t g_v41_err_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_v41_err_buf[512];

void ds4_v41_error_clear(void) {
    pthread_mutex_lock(&g_v41_err_mu);
    g_v41_err_buf[0] = '\0';
    pthread_mutex_unlock(&g_v41_err_mu);
}

void ds4_v41_set_error(const char *fmt, ...) {
    if (!fmt || !fmt[0]) return;
    pthread_mutex_lock(&g_v41_err_mu);
    if (!g_v41_err_buf[0]) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(g_v41_err_buf, sizeof(g_v41_err_buf), fmt, ap);
        va_end(ap);
    }
    pthread_mutex_unlock(&g_v41_err_mu);
}

const char *ds4_engine_v41_last_error(void) {
    return g_v41_err_buf;
}

const char *ds4_engine_v41_model_tag(ds4_engine *e) {
    (void)e;
    return (DS4_MODEL_VARIANT == DS4_VARIANT_QWEN4) ? "Qwen4" : "V4.1";
}

#ifndef DS4_NO_GPU

/* ★工具语法位取 argmax★(2026-10-11, 与上游 antirez/ds4 22ca6ab 同一条规则): 采样请求里 DSML 标签/参数头/JSON 标点这些协议字节取贪心,
 * 参数值(文件内容/命令)照请求采样 —— 值也贪心的话长文件体会复读。不这么做: 温 1 实测 20 条工具调用 2 条标签被采歪
 * (<parameter> 丢了 DSML 前缀; </ 之后直接 EOS), 解析失败整条调用作废(issue fodelf/YoungAi#1)。
 * 第 i 行之前的文本 = 服务端已收到的 + batch[1..i](接受前缀), 所以逐位问; 某位没接受草稿, 后面的位用不上, 不再问。
 * 贪心位的验证 = 草稿等于 argmax 才接受(贪心投机的判据), 采样位仍是拒绝采样 —— 混在一轮里, 每位的边缘分布各自正确。
 * 槽 [3] 是采样核顺手写的原始 argmax(cuda_v41_sample.inc.cu 头注释); argmax 路(温 0)本来就是 [0], 不问。 */
void v41_sample_pick(const ds4_v41_state *st, const int32_t *slot, const int32_t *batch, uint32_t n, int32_t *want) {
    const ds4_decode_sampling *sp = st->psamp ? st->psamp : &g_decode_sampling;
    bool ask = st->dev_sample && sp->greedy_fn, live = sp->force_fn != NULL;   /* live: 第 i 行之前的草稿全被接受, 这一行会落地 */
    for (uint32_t i = 0; i < n; i++) {
        const int32_t *s = slot + 4u * i;
        const int32_t f = live ? sp->force_fn(sp->force_ud, batch ? batch + 1 : NULL, i) : -1;
        if (f >= 0) want[i] = f;
        else if (ask && sp->greedy_fn(sp->greedy_ud, batch ? batch + 1 : NULL, i)) want[i] = s[3];
        else want[i] = (st->dev_sample && batch && i + 1u < n) ? (s[1] ? batch[i + 1u] : s[2]) : s[0];
        if (!(batch && i + 1u < n && want[i] == batch[i + 1u])) ask = live = false;
    }
}

bool v41_device_next(ds4_v41_state *st, ds4_gpu_tensor *am, uint32_t row0, uint32_t n, const int32_t *batch, int32_t *want) {
    int32_t slot[(DS4_MTP_MAX_BLOCK + 2u) * 4u];
    if (!am || n == 0u || n > DS4_MTP_MAX_BLOCK + 2u) return false;   /* 槽够不够 16·n 字节由核入口按 out->bytes 判 */
    if (st->dev_sample) {
        if (!ds4_gpu_v41_sample_tensor(am, st->logits, row0, n, DS4_N_VOCAB, st->pos, st->tok, &st->samp, n > 1u ? st->spec_q : NULL) ||
            !ds4_gpu_synchronize() || !ds4_gpu_tensor_read(am, 0, slot, (uint64_t)n * 16u)) return false;
    } else {
        /* argmax 核只写槽的第 0 个 int, 逐行发、逐行读(直发路只在暖身步/捕获失败重来时走, n 次同步无所谓) */
        for (uint32_t i = 0; i < n; i++) {
            slot[4u * i + 1u] = slot[4u * i + 2u] = slot[4u * i + 3u] = 0;
            if (!ds4_gpu_v41_argmax_tensor(am, st->logits, row0 + i, DS4_N_VOCAB) || !ds4_gpu_synchronize() ||
                !ds4_gpu_tensor_read(am, 0, &slot[4u * i], 4)) return false;
        }
    }
    v41_sample_pick(st, slot, batch, n, want);
    return true;
}

/* 逐步 logits 指纹(2026-10-11, KV 复用精确门 kv_reuse_gate.sh): 主机惩罚路每读回一行就记一个加权和(权重随 id 变, 两个 logit 换位也变)。
 * 只比 token 太粗: 检查点漏存一组压缩 KV 只让 logit 动一点, argmax 翻不动(10-11 变异实测: 漏恢复余行, 200 个 token 照样全对)。
 * 请求带 frequency_penalty 1e-30 就走这条路: 从 ~10 的 logit 里减 1e-30 在 fp32 下是空操作, logits 逐位不变, 只是顺带关了投机。 */
static double g_lsum[DS4_V41_LOGIT_LOG]; static int g_lsum_n;
void v41_logit_log_reset(void) { g_lsum_n = 0; ds4_v41_error_clear(); }
int ds4_engine_v41_logit_sums(const double **out) { *out = g_lsum; return g_lsum_n; }

bool v41_next_token(ds4_v41_state *st, ds4_gpu_tensor *am, uint32_t row, float *rowbuf, uint64_t *rng, v41_hist *h, int32_t *out) {
    if (!rowbuf) return v41_device_next(st, am, row, 1u, NULL, out);
    const ds4_decode_sampling *sp = st->psamp ? st->psamp : &g_decode_sampling;   /* 并发: 每请求自己的采样面 */
    if (!ds4_gpu_synchronize() ||
        !ds4_gpu_tensor_read(st->logits, (uint64_t)row * DS4_N_VOCAB * 4u, rowbuf, (uint64_t)DS4_N_VOCAB * 4u)) return false;
    if (g_lsum_n < DS4_V41_LOGIT_LOG && !st->psamp) {   /* 单请求路才记(并发请求态各有采样面, 不进这本账) */
        double sum = 0; for (uint32_t v = 0; v < DS4_N_VOCAB; v++) sum += (double)rowbuf[v] * (double)(1u + (v & 15u));
        g_lsum[g_lsum_n++] = sum;
    }
    if (h && h->n && (sp->dry_multiplier > 0.f || sp->freq_penalty != 0.f || sp->presence_penalty != 0.f))
        ds4_decode_penalize(rowbuf, DS4_N_VOCAB, h->tok, h->n, h->brk, sp->freq_penalty, sp->presence_penalty,
                            sp->dry_multiplier, sp->dry_base, sp->dry_allowed_length);
    const int32_t f = sp->force_fn ? sp->force_fn(sp->force_ud, NULL, 0) : -1;   /* 调用方指定这一位(v41_sample_pick 同一条规则) */
    if (f >= 0) { *out = f; if (h && h->n < h->cap) h->tok[h->n++] = f; return true; }
    /* 惩罚路同一条工具语法位规则(v41_sample_pick): 温 0 时采样器给罚后的 argmax */
    const float temp = (sp->greedy_fn && sp->greedy_fn(sp->greedy_ud, NULL, 0)) ? 0.f : sp->temperature;
    *out = (int32_t)ds4_sample_logits(rowbuf, (int)DS4_N_VOCAB, temp, sp->top_k, sp->top_p, sp->min_p, rng);
    if (h && h->n < h->cap) h->tok[h->n++] = *out;
    return true;
}
#else
int ds4_engine_v41_logit_sums(const double **out) { if (out) *out = NULL; return 0; }
#endif /* !DS4_NO_GPU */
typedef int ds4_core_v41_sample_nonempty_tu;
