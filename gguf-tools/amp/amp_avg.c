/* amp_avg.c — 把几份同起点、同形状的 ③(低秩放大器 amp_Lnn.bin: 头 int32 {E, K, 1} + A[K][E] + B[K][E] f32, core_ptrain_bwd.c pt_save_amp 落的)
 * 逐坐标平均成一份(2026-11-05)。
 *
 * 用法: gguf-tools/amp/amp_avg <出目录> <③ 目录>...        层集合按第一份目录里有哪些 amp_Lnn.bin 定; base.fnv 从第一份拷, 各份必须一致。
 *
 * 为什么要它: 11-05 vl047(0.20733 / 85.94) 之后从它续的两轮(lr 5e-6 / 2.5e-6)都退, 逐位拆账是同起点的随机游走 —— 每轮自信桶修好 ~47 位 /
 *   打坏 ~68 位, 换 lr 只缩步长不改方向。三份 ③ 是同一个点附近的三次抽样, 取平均 = 取中心(权重平均/SWA 的老办法), 只花一次判决(10 分钟),
 *   比再烧一轮 55 分钟便宜。平均的是因子 A、B 各自, 不是乘积: 乘积 A_i^T B_i 的平均要秩 ×n, 引擎拼回同一形状时秩是定的;
 *   因子平均到一阶等于乘积平均, 二阶项 ∝ (ΔA)(ΔB), 下面把每份对均值的相对偏差 ‖ΔA‖/‖Ā‖ 打出来, 偏差 1e-2 量级时二阶项可忽略, 到 1e-1 这份平均就不作数。
 * 出错会怎样: 任一份头不同(E / K / 类型)或 base.fnv 不同就退出不写 —— 不同形状或不同底座 ② 的 ③ 平均出来是垃圾, 引擎挂上照样跑, 只有判决尺看得出。 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

static int read_text(const char *p, char *buf, size_t n) {
    FILE *f = fopen(p, "r"); if (!f) return 0;
    size_t r = fread(buf, 1, n - 1, f); fclose(f); buf[r] = 0; return r > 0;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "用法: %s <出目录> <③ 目录>...(至少 2 份)\n", argv[0]); return 2; }
    const char *out = argv[1]; const int n = argc - 2; char **in = argv + 2;
    char fnv0[128], p0[1200]; snprintf(p0, sizeof p0, "%s/base.fnv", in[0]);
    if (!read_text(p0, fnv0, sizeof fnv0)) { fprintf(stderr, "读不到 %s\n", p0); return 1; }
    for (int i = 1; i < n; i++) {
        char p[1200], t[128]; snprintf(p, sizeof p, "%s/base.fnv", in[i]);
        if (!read_text(p, t, sizeof t) || strcmp(t, fnv0)) { fprintf(stderr, "%s 的 base.fnv 与 %s 不同, 不是同一份 ②\n", in[i], in[0]); return 1; }
    }
    {   /* 出目录通常是 pt-<标签>/ckpt_e01 两级都不存在, 先建父级 */
        char par[1200]; snprintf(par, sizeof par, "%s", out); char *s = strrchr(par, '/');
        if (s && s != par) { *s = 0; mkdir(par, 0755); }
        mkdir(out, 0755);
    }
    int nl = 0;
    for (unsigned il = 0; il < 100; il++) {
        char p[1200]; snprintf(p, sizeof p, "%s/amp_L%02u.bin", in[0], il);
        FILE *f0 = fopen(p, "rb"); if (!f0) continue;
        int32_t hd[3]; if (fread(hd, 4, 3, f0) != 3) { fprintf(stderr, "%s 头读不到\n", p); return 1; }
        fclose(f0);
        const size_t nel = (size_t)2 * (size_t)hd[0] * (size_t)hd[1];   /* A + B */
        float *acc = calloc(nel, 4), *cur = malloc(nel * 4), **all = malloc(sizeof(float *) * (size_t)n);
        if (!acc || !cur || !all) { fprintf(stderr, "内存不够\n"); return 1; }
        for (int i = 0; i < n; i++) {
            snprintf(p, sizeof p, "%s/amp_L%02u.bin", in[i], il);
            FILE *f = fopen(p, "rb"); int32_t h[3];
            if (!f || fread(h, 4, 3, f) != 3 || memcmp(h, hd, sizeof h) || fread(cur, 4, nel, f) != nel) { fprintf(stderr, "%s 缺、头不同或长度不对(要 E %d K %d)\n", p, hd[0], hd[1]); return 1; }
            fclose(f);
            all[i] = malloc(nel * 4); memcpy(all[i], cur, nel * 4);
            for (size_t k = 0; k < nel; k++) acc[k] += cur[k];
        }
        for (size_t k = 0; k < nel; k++) acc[k] /= (float)n;
        double na = 0, dmax = 0;   /* 相对偏差: 每份对均值的 ‖Δ‖ / ‖均值‖, 报最大的那份 */
        for (size_t k = 0; k < nel; k++) na += (double)acc[k] * acc[k];
        for (int i = 0; i < n; i++) {
            double d = 0; for (size_t k = 0; k < nel; k++) { double x = all[i][k] - acc[k]; d += x * x; }
            d = sqrt(d / (na > 0 ? na : 1)); if (d > dmax) dmax = d; free(all[i]);
        }
        snprintf(p, sizeof p, "%s/amp_L%02u.bin", out, il);
        FILE *fo = fopen(p, "wb");
        if (!fo || fwrite(hd, 4, 3, fo) != 3 || fwrite(acc, 4, nel, fo) != nel) { fprintf(stderr, "写不了 %s\n", p); return 1; }
        fclose(fo);
        printf("L%02u E %d K %d: 最大相对偏差 %.4f\n", il, hd[0], hd[1], dmax);
        free(acc); free(cur); free(all); nl++;
    }
    char p[1200]; snprintf(p, sizeof p, "%s/base.fnv", out);
    FILE *fo = fopen(p, "w"); if (!fo || fputs(fnv0, fo) == EOF) { fprintf(stderr, "写不了 %s\n", p); return 1; }
    fclose(fo);
    printf("平均了 %d 份 × %d 层 → %s\n", n, nl, out);
    return nl ? 0 : 1;
}
