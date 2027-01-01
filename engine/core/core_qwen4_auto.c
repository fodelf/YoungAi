/* core_qwen4_auto.c — Portable PLE table resolution and automatic ②/④ sidecar discovery for Qwen4. */
#include "core_internal.h"
#include "core_qwen4.h"
#include "core_q4rs.h"
#include "young_gr_fnv.h"
#include <dirent.h>
#include <sys/stat.h>

#ifndef DS4_NO_GPU
static char g_q4_auto_amp[4096];
static char g_q4_auto_cal[4096];
#endif

static bool q4_is_reg(const char *p) {
    struct stat st;
    return p && p[0] && stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static bool q4_is_dir(const char *p) {
    struct stat st;
    return p && p[0] && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool q4_path_join(char *out, size_t cap, const char *a, const char *b) {
    if (!out || !cap || !a || !b || !a[0] || !b[0]) return false;
    const size_t la = strlen(a), lb = strlen(b);
    const size_t sep = (a[la - 1] == '/') ? 0u : 1u;
    if (la + sep + lb >= cap) return false;
    memcpy(out, a, la);
    if (sep) out[la] = '/';
    memcpy(out + la + sep, b, lb + 1u);
    return true;
}

static const char *q4_basename(const char *p) {
    if (!p || !p[0]) return "";
    const char *sl = strrchr(p, '/');
    return sl ? sl + 1 : p;
}

static void q4_dirname(const char *p, char *dir, size_t cap) {
    if (!dir || !cap) return;
    const char *sl = p ? strrchr(p, '/') : NULL;
    if (!sl) {
        snprintf(dir, cap, ".");
        return;
    }
    const size_t n = (size_t)(sl - p);
    if (n == 0u) {
        snprintf(dir, cap, "/");
        return;
    }
    const size_t cpy = n < cap - 1u ? n : cap - 1u;
    memcpy(dir, p, cpy);
    dir[cpy] = '\0';
}

bool qwen4_ple_resolve_path(char *out, size_t cap) {
    if (!out || !cap) return false;
    out[0] = '\0';
    const char *edir = ds4_engine_v41_engram_dir();
    const char *base = q4_basename(g_ds4_qwen4.ple_table_path);

    if (edir && edir[0]) {
        if (q4_is_dir(edir)) {
            if (base[0] && q4_path_join(out, cap, edir, base) && q4_is_reg(out)) return true;
            if (q4_path_join(out, cap, edir, "Qwen4-35B-A3B-ple-iq4nl128.engram4") && q4_is_reg(out)) return true;
            return q4_path_join(out, cap, edir, "Qwen4-35B-A3B-ple-iq4nl.engram4");
        }
        snprintf(out, cap, "%s", edir);
        return true;
    }

    if (g_ds4_qwen4.model_path[0] && base[0]) {
        char mdir[4096];
        q4_dirname(g_ds4_qwen4.model_path, mdir, sizeof mdir);
        if (q4_path_join(out, cap, mdir, base) && q4_is_reg(out)) return true;
    }

    snprintf(out, cap, "%s", g_ds4_qwen4.ple_table_path);
    return out[0] != '\0';
}

#ifndef DS4_NO_GPU
static bool q4_dir_has_sidecar_weights(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return false;
    struct dirent *de;
    bool ok = false;
    while (!ok && (de = readdir(d)) != NULL) {
        const size_t n = strlen(de->d_name);
        ok = n > 4u && strcmp(de->d_name + n - 4u, ".bin") == 0 &&
             (!strncmp(de->d_name, "amp_L", 5u) || !strncmp(de->d_name, "gr_L", 4u) ||
              !strncmp(de->d_name, "rb_L", 4u));
    }
    closedir(d);
    return ok;
}

static void q4_strip_gguf(const char *model_path, char *stem, size_t cap) {
    snprintf(stem, cap, "%s", model_path ? model_path : "");
    char *dot = strrchr(stem, '.');
    if (dot && strcmp(dot, ".gguf") == 0 && !strchr(dot, '/')) *dot = '\0';
}

static bool q4_find_restore_dir(const char *model_path, char *out, size_t cap) {
    char stem[4096];
    q4_strip_gguf(model_path, stem, sizeof stem);
    const size_t ls = strlen(stem);
    if (!ls) return false;
    const char *q4suf = "-restore.q4rs.bin";
    if (ls + strlen(q4suf) < cap) {
        snprintf(out, cap, "%s%s", stem, q4suf);
        if (q4rs_is_file(out)) return true;
    }
    const char *suf = "-restore-engine";
    const size_t lf = strlen(suf);
    if (ls + lf >= cap) { out[0] = '\0'; return false; }
    memcpy(out, stem, ls);
    memcpy(out + ls, suf, lf + 1u);
    if (q4_is_dir(out) && q4_dir_has_sidecar_weights(out)) return true;
    out[0] = '\0';
    return false;
}

static bool q4_cal_dir_matches(const char *dir, uint64_t want_h, unsigned want_cnt) {
    if (!q4_is_dir(dir)) return false;
    char p[4096];
    if (!q4_path_join(p, sizeof p, dir, "base.fnv")) return false;
    FILE *f = fopen(p, "rb");
    if (!f) return false;
    unsigned long long h = 0;
    unsigned c = 0;
    const int got = fscanf(f, "%llx %u", &h, &c);
    fclose(f);
    if (got != 2 || (uint64_t)h != want_h || c != want_cnt) return false;
    return q4_dir_has_sidecar_weights(dir);
}

static bool q4_read_pick_line(const char *pick_path, char *pk, size_t cap, time_t *mt) {
    struct stat st;
    if (stat(pick_path, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    FILE *f = fopen(pick_path, "rb");
    if (!f) return false;
    const bool ok = fgets(pk, (int)cap, f) != NULL;
    fclose(f);
    if (!ok) return false;
    pk[strcspn(pk, "\r\n")] = '\0';
    if (!pk[0] || strchr(pk, '/') != NULL || strstr(pk, "..") != NULL) return false;
    *mt = st.st_mtime;
    return true;
}

static bool q4_find_cal_dir(const char *model_path, const char *amp_dir, char *out, size_t cap) {
    unsigned cnt = 0;
    const uint64_t want_h = ds4_gr_dir_fnv(amp_dir, DS4_N_LAYER, &cnt);

    char stem[4096];
    q4_strip_gguf(model_path, stem, sizeof stem);
    const char *suf = "-posttrain-cal";
    if (stem[0] && strlen(stem) + strlen(suf) < cap) {
        char cand[4096];
        snprintf(cand, sizeof cand, "%s%s", stem, suf);
        if (q4_cal_dir_matches(cand, want_h, cnt)) {
            snprintf(out, cap, "%s", cand);
            return true;
        }
    }

    char mdir[4096], cal_root[4096];
    q4_dirname(model_path, mdir, sizeof mdir);
    if (!q4_path_join(cal_root, sizeof cal_root, mdir, "posttrain_cal") || !q4_is_dir(cal_root)) return false;

    DIR *d = opendir(cal_root);
    if (!d) return false;
    struct dirent *de;
    bool found = false;
    time_t best_mt = 0;
    char best[4096] = "";
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char sub[4096], pick[4096], target[4096], pk[128];
        if (!q4_path_join(sub, sizeof sub, cal_root, de->d_name) || !q4_is_dir(sub)) continue;
        time_t mt = 0;
        if (q4_path_join(pick, sizeof pick, sub, "pick.txt") && q4_read_pick_line(pick, pk, sizeof pk, &mt)) {
            if (!q4_path_join(target, sizeof target, sub, pk)) continue;
        } else {
            struct stat st;
            if (stat(sub, &st) != 0) continue;
            mt = st.st_mtime;
            snprintf(target, sizeof target, "%s", sub);
        }
        if (!q4_cal_dir_matches(target, want_h, cnt)) continue;
        if (!found || mt > best_mt || (mt == best_mt && strcmp(target, best) > 0)) {
            found = true;
            best_mt = mt;
            snprintf(best, sizeof best, "%s", target);
        }
    }
    closedir(d);
    if (!found) return false;
    snprintf(out, cap, "%s", best);
    return true;
}
#endif

void qwen4_auto_sidecars(const char *model_path, bool has_explicit_zchain) {
#ifndef DS4_NO_GPU
    if (!model_path || !model_path[0]) return;
    if (!has_explicit_zchain) {
        g_q4_auto_amp[0] = '\0';
        if (q4_find_restore_dir(model_path, g_q4_auto_amp, sizeof g_q4_auto_amp)) {
            ds4_engine_v41_set_amp_dir(g_q4_auto_amp);
            fprintf(stderr, "ds4: [自动挂载] 反修还原侧车 ②: %s (不想挂就 --zchain off)\n", g_q4_auto_amp);
        } else if (g_ds4_v41_amp_dir == g_q4_auto_amp) {
            ds4_engine_v41_set_amp_dir(NULL);
        }
    }

    const char *amp = ds4_engine_v41_amp_dir();
    if (!g_ds4_v41_cal_explicit) {
        if (amp && amp[0] && q4_find_cal_dir(model_path, amp, g_q4_auto_cal, sizeof g_q4_auto_cal)) {
            g_ds4_v41_cal_dir = g_q4_auto_cal;
            v41_amp_cache_drop();
            fprintf(stderr, "ds4: [自动挂载] 校准外挂 ④: %s (不想挂就 --posttrain-cal off)\n", g_q4_auto_cal);
        } else if (g_ds4_v41_cal_dir == g_q4_auto_cal) {
            g_ds4_v41_cal_dir = NULL;
            v41_amp_cache_drop();
        }
    }
#else
    (void)model_path;
    (void)has_explicit_zchain;
#endif
}

uint32_t qwen4_effective_ctx_for_mem(uint32_t ctx, uint32_t np, int n_predict) {
#ifndef DS4_NO_GPU
    (void)n_predict;
    const uint64_t ws = ds4_gpu_recommended_max_working_set_bytes();
    if (ws == 0u) return ctx;
    /* Qwen4 全注意力层 KV: 10 层 ≈ 21,120 B/tok, 开 MTP 多 1 层 ≈ 22,560 B/tok; 预算按工作集 1/16 与 tier 规划同口径 */
    const bool mtp_on = (ds4_engine_v41_dspark() && g_ds4_q4_weights.mtp.ready);
    const uint64_t kv_bpt = mtp_on ? 22560ull : 21120ull;
    const uint64_t target_kv = ws / 16u;
    uint32_t cap = (uint32_t)(target_kv / kv_bpt);
    cap &= ~1023u;
    /* 长会话兜底至少保 8192 输出余量(够思考收口 + 完整文件工具调用), 且不越过模型元数据 ctx */
    const uint64_t min_ctx64 = (uint64_t)np + 8192ull + (uint64_t)DS4_MTP_MAX_BLOCK + 2ull;
    const uint32_t min_ctx = (min_ctx64 < (uint64_t)ctx) ? (uint32_t)min_ctx64 : ctx;
    if (cap < min_ctx) cap = min_ctx;
    if (cap < ctx) return cap;
#else
    (void)np;
    (void)n_predict;
#endif
    return ctx;
}

uint32_t qwen4_clamp_ctx_for_mem(uint32_t ctx, uint32_t np, int n_predict) {
    const uint32_t cap = qwen4_effective_ctx_for_mem(ctx, np, n_predict);
#ifndef DS4_NO_GPU
    if (cap < ctx) {
        static int logged = 0;
        if (!logged) {
            logged = 1;
            const uint64_t ws = ds4_gpu_recommended_max_working_set_bytes();
            fprintf(stderr, "ds4: [qwen4-metal] 裁剪上限 ctx %u → %u (按建议工作集 %.2f GiB 留余量)\n",
                    ctx, cap, (double)ws / (1024.0 * 1024.0 * 1024.0));
        }
    }
#endif
    return cap;
}

uint32_t qwen4_clamp_chunk_for_mem(const ds4_model *m, uint32_t ck, uint32_t ctx) {
#ifndef DS4_NO_GPU
    const uint64_t ws = ds4_gpu_recommended_max_working_set_bytes();
    if (ws == 0u || ck <= 64u) return ck;
    const ds4_qwen4_cfg *c = &g_ds4_qwen4;
    const ds4_tier_plan *tp = ds4_tier_active_plan();
    const uint64_t model_b = (tp && tp->use_virtual_arena)
        ? (tp->vram_dense_bytes + tp->vram_layers_bytes + tp->vram_arena_bytes)
        : ((m && m->size > m->tensor_data_pos) ? (m->size - m->tensor_data_pos) : 0ull);
    uint64_t n_lin = 0u;
    for (uint32_t il = 0u; il < DS4_N_LAYER; il++) {
        if (((int)il + 1) % c->full_interval != 0) n_lin++;
    }
    const int mtp_on = (ds4_engine_v41_dspark() && g_ds4_q4_weights.mtp.ready) ? 1 : 0;
    const uint64_t gdn_b = n_lin * 32ull * 128ull * 128ull * 4ull * (mtp_on ? 2ull : 1ull);
    const uint64_t kv_b = (uint64_t)ctx * 22560ull;
    const bool has_sc = ds4_engine_v41_amp_dir() || ds4_engine_v41_posttrain_dir() || ds4_engine_v41_posttrain_cal_dir();
    const uint64_t amp_b = has_sc ? ((uint64_t)DS4_N_LAYER * 296ull * (uint64_t)DS4_N_EMBD * 12ull) : 0ull;
    const uint64_t fixed_b = model_b + gdn_b + kv_b + amp_b;
    const uint64_t rem = (ws > fixed_b) ? (ws - fixed_b) : 0ull;
    const uint64_t target = (rem * 3u) / 4u;
    const uint64_t HC = (uint64_t)c->n_hc, E = (uint64_t)DS4_N_EMBD;
    const uint64_t SFF = (uint64_t)c->n_shared_ff, K = (uint64_t)DS4_N_EXPERT_USED, FF = (uint64_t)DS4_N_FF_EXP;
    const uint64_t ng = (uint64_t)(c->idx_compress_ratio > 0 ? (ctx / (uint32_t)c->idx_compress_ratio + 2u) : 2u);
    const uint64_t bpt = (8ull * HC * E + 7ull * E + 3ull * SFF + 28672ull + ng) * 4ull
                       + K * (E + FF) * 4ull + (uint64_t)c->ple_dim * 4ull;
    const uint32_t dyn = bpt ? (uint32_t)(target / bpt) : ck;
    uint32_t p2 = 64u;
    while (p2 * 2u <= dyn && p2 * 2u <= ck) p2 <<= 1;
    if (p2 > 512u) p2 = 512u;
    return p2 < ck ? p2 : ck;
#else
    (void)m; (void)ctx;
    return ck;
#endif
}

void qwen4_maybe_release_prefill_scratch(void) {
#ifndef DS4_NO_GPU
    const uint64_t ws = ds4_gpu_recommended_max_working_set_bytes();
    const uint64_t sb = ds4_gpu_v41_scratch_bytes();
    if (ws > 0u && sb >= (4ull << 20))
        (void)ds4_gpu_v41_scratch_release();
#endif
}
