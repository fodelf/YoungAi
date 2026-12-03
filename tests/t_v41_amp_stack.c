/* t_v41_amp_stack.c — V4.1 插件按秩三路拼接(②+③+④)与 base.fnv / 缓存失效测试(2026-12-02, Metal GPU 真核执行, 不要大模型)。
 * 与 t_ptrain_norm.c 相同: core_internal.h 与 server_internal.h 的 now_sec 冲突, 不包含 test_internal.h。 */
#include "../src/core/core_internal.h"
#include "../src/common/ds4_gr_fnv.h"
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef DS4_NO_GPU
void test_assert(bool cond, const char *file, int line, const char *expr);
#define TEST_ASSERT(expr) test_assert((expr), __FILE__, __LINE__, #expr)
void test_v41_seed(uint64_t s);
float test_v41_randf(void);
float test_v41_bf16r(float x);
ds4_gpu_tensor *test_v41_tensor(const void *src, uint64_t bytes);
int test_v41_read(const ds4_gpu_tensor *t, void *dst, uint64_t bytes);
int test_v41_cmp(const char *name, const float *got, const float *ref, uint64_t n, float tol, float floor_);

static void write_amp_f32(const char *dir, uint32_t il, uint32_t D, uint32_t K, float *A, float *B) {
    char p[512]; snprintf(p, sizeof p, "%s/amp_L%02u.bin", dir, il);
    FILE *f = fopen(p, "wb"); TEST_ASSERT(f != NULL);
    int32_t hd[3] = { (int32_t)D, (int32_t)K, 1 };
    for (uint32_t i = 0; i < K * D; i++) { A[i] = test_v41_randf() * 0.5f; B[i] = test_v41_randf() * 0.5f; }
    TEST_ASSERT(fwrite(hd, 4, 3, f) == 3 && fwrite(A, 4, (size_t)K * D, f) == (size_t)K * D && fwrite(B, 4, (size_t)K * D, f) == (size_t)K * D);
    fclose(f);
}

static void write_fnv_text(const char *dir, unsigned long long h, unsigned cnt) {
    char p[512]; snprintf(p, sizeof p, "%s/base.fnv", dir);
    FILE *f = fopen(p, "w"); TEST_ASSERT(f != NULL);
    fprintf(f, "%016llx %u\n", h, cnt);
    fclose(f);
}

static void accum_cpu(const float *x, const float *A, const float *B, uint32_t n, uint32_t D, uint32_t K, double *acc) {
    for (uint32_t t = 0; t < n; t++) for (uint32_t k = 0; k < K; k++) {
        double tk = 0.0;
        for (uint32_t e = 0; e < D; e++) tk += (double)x[(uint64_t)t * D + e] * B[(uint64_t)k * D + e];
        for (uint32_t d = 0; d < D; d++) acc[(uint64_t)t * D + d] += tk * A[(uint64_t)k * D + d];
    }
}

void test_v41_amp_stack3(void) {
    test_v41_seed(0x41C41ULL);
    const ds4_shape saved_shape = g_ds4_shape;
    const char *saved_amp = g_ds4_v41_amp_dir, *saved_pt = g_ds4_v41_pt_dir, *saved_cal = g_ds4_v41_cal_dir;
    g_ds4_v41_amp_dir = g_ds4_v41_pt_dir = g_ds4_v41_cal_dir = NULL;
    g_ds4_shape.n_layer = 2; g_ds4_shape.n_embd = 64; g_ds4_shape.n_expert = 4; g_ds4_shape.n_expert_used = 2; g_ds4_shape.n_hc = 4;
    v41_plugins_clear_all();

    char root[] = "/tmp/ds4_amp3_XXXXXX";
    TEST_ASSERT(mkdtemp(root) != NULL);
    char d2[320], d3[320], d4[320], d4b[320];
    snprintf(d2, sizeof d2, "%s/d2", root); snprintf(d3, sizeof d3, "%s/d3", root);
    snprintf(d4, sizeof d4, "%s/d4", root); snprintf(d4b, sizeof d4b, "%s/d4_bad", root);
    TEST_ASSERT(!mkdir(d2, 0700) && !mkdir(d3, 0700) && !mkdir(d4, 0700) && !mkdir(d4b, 0700));

    const uint32_t n = 5, D = 64, k2 = 4, k3 = 6, k4 = 8;
    float *A2 = malloc((size_t)k2 * D * 4), *B2 = malloc((size_t)k2 * D * 4);
    float *A3 = malloc((size_t)k3 * D * 4), *B3 = malloc((size_t)k3 * D * 4);
    float *A4 = malloc((size_t)k4 * D * 4), *B4 = malloc((size_t)k4 * D * 4);
    write_amp_f32(d2, 0, D, k2, A2, B2);
    write_amp_f32(d3, 0, D, k3, A3, B3);
    write_amp_f32(d4, 0, D, k4, A4, B4);
    write_amp_f32(d4b, 0, D, k4, A4, B4);   /* 同形状但错误指纹 */
    write_amp_f32(d4, 0, D, k4, A4, B4);    /* 再写回正确权重供后续参考对拍 */
    write_fnv_text(d3, (unsigned long long)DS4_GR_FNV_SEED, 0);
    write_fnv_text(d4, (unsigned long long)DS4_GR_FNV_SEED, 0);
    write_fnv_text(d4b, 0xdeadbeefULL, 1);

    ds4_v41_state st; memset(&st, 0, sizeof st); st.cap_tok = n; st.n = n;
    TEST_ASSERT(v41_amp_load(&st, d2, d3, d4));
    TEST_ASSERT(st.ampK[0] == k2 + k3 + k4 && st.ampK[1] == 0);

    float *x = malloc((size_t)n * D * 4), *y0 = malloc((size_t)n * D * 4), *got = malloc((size_t)n * D * 4), *ref = malloc((size_t)n * D * 4);
    double *acc = malloc((size_t)n * D * sizeof(double));
    for (uint32_t i = 0; i < n * D; i++) {
        x[i] = test_v41_bf16r(test_v41_randf());
        y0[i] = test_v41_bf16r(test_v41_randf());
        acc[i] = (double)y0[i];
    }
    accum_cpu(x, A2, B2, n, D, k2, acc);
    accum_cpu(x, A3, B3, n, D, k3, acc);
    accum_cpu(x, A4, B4, n, D, k4, acc);
    for (uint32_t i = 0; i < n * D; i++) ref[i] = test_v41_bf16r((float)acc[i]);

    st.xn = test_v41_tensor(x, (uint64_t)n * D * 4);
    st.y = test_v41_tensor(y0, (uint64_t)n * D * 4);
    TEST_ASSERT(st.xn && st.y);
    TEST_ASSERT(v41_amp_apply(&st, 0));
    TEST_ASSERT(test_v41_read(st.y, got, (uint64_t)n * D * 4));
    test_v41_cmp("amp_stack3 y+=x(B2A2+B3A3+B4A4)", got, ref, (uint64_t)n * D, 2e-3f, 1e-3f);
    ds4_gpu_tensor_free(st.xn); ds4_gpu_tensor_free(st.y); st.xn = st.y = NULL;
    v41_amp_free(&st);

    /* 错误指纹拒载 + 缓存按 cal_dir 切换失效 */
    memset(&st, 0, sizeof st); st.cap_tok = n; st.n = n;
    TEST_ASSERT(!v41_amp_load(&st, d2, d3, d4b));
    TEST_ASSERT(v41_amp_load(&st, d2, d3, NULL));
    TEST_ASSERT(st.ampK[0] == k2 + k3);
    v41_amp_free(&st);
    v41_plugins_clear_all();

    char fbuf[512];
    const char *dirs[] = { d2, d3, d4, d4b };
    for (int i = 0; i < 4; i++) {
        snprintf(fbuf, sizeof fbuf, "%s/amp_L00.bin", dirs[i]); unlink(fbuf);
        snprintf(fbuf, sizeof fbuf, "%s/base.fnv", dirs[i]); unlink(fbuf);
        rmdir(dirs[i]);
    }
    rmdir(root);
    free(A2); free(B2); free(A3); free(B3); free(A4); free(B4);
    free(x); free(y0); free(got); free(ref); free(acc);
    g_ds4_shape = saved_shape;
    g_ds4_v41_amp_dir = saved_amp; g_ds4_v41_pt_dir = saved_pt; g_ds4_v41_cal_dir = saved_cal;
}
#endif
typedef int ds4_t_v41_amp_stack_nonempty_tu;
