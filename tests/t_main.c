/* t_main.c — ds4_test 运行器: suite 登记表 + --help/--list + main。
 * 原单文件 tests/ds4_test.c 本体(重构阶段8 机械拆分): 各 suite 抽出为 tests/t_*.c,
 * 跨文件助手与 suite 入口声明在 tests/test_internal.h。 */
#include "test_internal.h"
#include "../ds4_v41_api.h"

/* 运行器登记表: flag=命令行开关, name=进度打印名, desc=--help 一行说明。
 * (typedef 曾在 daa6237 随 --penalty-unit 套件误删, 运行器因此编不过;
 * 采样惩罚单测的重建见重构阶段8, 对着现行采样器 API 写, 不复活旧 helpers。) */
typedef struct {
    const char *flag;
    const char *name;
    const char *desc;
    void (*fn)(void);
    int needs_model;   /* 1=要真模型: 缺时 SKIP 不 FAIL(无模型机器 make test 才有意义) */
} ds4_test_entry;

static const ds4_test_entry test_entries[] = {
#ifndef DS4_NO_GPU
    {"--long-context", "long-context", "long-context story fact-recall regression", test_long_story_fact_recall, 1},
    {"--tool-call-quality", "tool-call-quality", "model emits valid DSML tool calls", test_tool_call_quality, 1},
    {"--logprob-vectors", "logprob-vectors", "official API top-logprob vector comparison on the standard Metal path", test_official_logprob_vectors, 1},
    {"--local-golden-vectors", "local-golden-vectors", "local top-k/logit drift regression for long Metal prefill", test_local_golden_vectors, 1},
    {"--metal-short-prefill", "metal-short-prefill", "Metal ratio-4 short prefill regression", test_metal_short_prefill_ratio4, 1},
    {"--metal-kernels", "metal-kernels", "isolated Metal kernel numeric regressions", test_metal_kernel_group, 0},
#ifdef __APPLE__
    {"--metal-tensor-lifetime", "metal-tensor-lifetime", "bounded buffer lifetime (no model)", test_metal_tensor_lifetime, 0},
    {"--metal-v41-memory", "metal-v41-memory", "cached workspace allocation and failed-forward cleanup (no model)", test_metal_v41_memory, 0},
    {"--metal-v41", "metal-v41", "DeepSeek V4.1 Metal primitives vs src/common golden + finite differences (no model)", test_metal_v41_group, 0},
#endif
    {"--bwd-attn", "bwd-attn", "sparse-attention backward vs finite differences, 64 heads, pos0 = 0/2/6 (ctxlen prefix form; both backends, no model)", test_v41_bwd_attn, 0},
    {"--ptrain-norm", "ptrain-norm", "training token normalization across unequal segments and partial batches (no model)", test_ptrain_norm, 0},
    {"--metal-tensor-equivalence", "metal-tensor-equivalence", "fast/quality Metal prompt-logit and greedy equivalence", test_metal_mpp_equivalence, 1},
    {"--asr", "asr", "speech recognition (Moonshine, src/model/asr) vs ONNX golden: encoder + per-step logits (SKIP without gguf/asr model)", test_asr_units, 0},
#endif
    {"--server", "server", "server parser/rendering/cache unit tests", test_server_unit_group, 0},
    {"--tp-allreduce", "tp-allreduce", "tensor-parallel all-reduce transport loopback", test_tp_allreduce, 0},
    {"--engine-units", "engine-units", "sampler/penalty API unit tests (no model)", test_engine_units, 0},
    {"--rax", "rax", "rax radix tree unit tests (no model)", test_rax_units, 0},
    {"--tier-plan", "tier-plan", "Strata 3-tier dynamic programming planner & DSE4 engram unit tests (no model)", test_tier_plan_units, 0},
};

static void test_print_help(const char *prog) {
    printf("Usage: %s [--all | TEST...]\n\n", prog);
    puts("Tests:");
    puts("  --all");
    puts("      Run every test. This is the default, ordered from slower to faster.");
    for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
        printf("  %-20s %s\n", test_entries[i].flag, test_entries[i].desc);
    }
    puts("  --list");
    puts("      Print test names only.");
#ifndef DS4_NO_GPU
    puts("  --metal-mpp-equivalence");
    puts("      Compatibility alias for --metal-tensor-equivalence.");
#endif
    puts("  -h, --help");
    puts("      Show this help.");
    puts("\nEnvironment:");
    puts("  --model FILE         GGUF model for the real-model suites (default ds4flash.gguf).");
    puts("  --engram-dir DIR     V4.1: directory with the n-gram table shards (same as ds4 / ds4-server --engram-dir).");
    puts("  --long-prompt FILE   Rendered long-context story fact prompt.");
    puts("  --vector-file FILE   Simple official-vector fixture.");
    puts("  --local-golden FILE  Local top-k golden-vector fixture.");
    puts("  --mpp-case NAME      Run only Tensor equivalence cases whose id contains NAME.");
    puts("  --keep-metal4        Keep Metal4 enabled during the logprob-vector suite.");
}

static const ds4_test_entry *test_find_entry(const char *arg) {
#ifndef DS4_NO_GPU
    if (!strcmp(arg, "--metal-mpp-equivalence")) {
        arg = "--metal-tensor-equivalence";
    }
#endif
    for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
        if (!strcmp(arg, test_entries[i].flag)) return &test_entries[i];
    }
    return NULL;
}

static void test_run_entry(const ds4_test_entry *entry) {
    if (entry->needs_model) {
        FILE *mf = fopen(test_model_path(), "rb");
        if (!mf) {
            fprintf(stderr, "%s: SKIP (model '%s' 不存在 — 该套件要真模型, 见 --model)\n",
                    entry->name, test_model_path());
            return;
        }
        fclose(mf);
    }
    int before = test_failures;
    fprintf(stderr, "%s:\n", entry->name);
    entry->fn();
    fprintf(stderr, "%s: ", entry->name);
    ds4_log(stderr,
            test_failures == before ? DS4_LOG_OK : DS4_LOG_ERROR,
            "%s",
            test_failures == before ? "OK" : "ERR");
    fputc('\n', stderr);
}

const char *g_test_model = NULL;
const char *g_test_vector_file = NULL;
const char *g_test_long_prompt = NULL;
const char *g_test_mpp_case = NULL;
const char *g_test_local_golden = NULL;
int g_test_keep_metal4 = 0;

static const char *test_need_value(int *i, int argc, char **argv) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "ds4-test: %s requires a value\n", argv[*i]);
        exit(2);
    }
    return argv[++*i];
}

int main(int argc, char **argv) {
    bool run_all = argc == 1;
    bool selected[sizeof(test_entries) / sizeof(test_entries[0])] = {0};

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--all")) {
            run_all = true;
        } else if (!strcmp(argv[i], "--list")) {
            for (size_t j = 0; j < sizeof(test_entries) / sizeof(test_entries[0]); j++) {
                puts(test_entries[j].flag);
            }
            return 0;
        } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            test_print_help(argv[0]);
            return 0;
        } else if (!strcmp(argv[i], "--model")) {
            g_test_model = test_need_value(&i, argc, argv);
        } else if (!strcmp(argv[i], "--engram-dir")) {
            ds4_engine_v41_set_engram_dir(test_need_value(&i, argc, argv));
        } else if (!strcmp(argv[i], "--vector-file")) {
            g_test_vector_file = test_need_value(&i, argc, argv);
        } else if (!strcmp(argv[i], "--long-prompt")) {
            g_test_long_prompt = test_need_value(&i, argc, argv);
        } else if (!strcmp(argv[i], "--mpp-case")) {
            g_test_mpp_case = test_need_value(&i, argc, argv);
        } else if (!strcmp(argv[i], "--local-golden")) {
            g_test_local_golden = test_need_value(&i, argc, argv);
        } else if (!strcmp(argv[i], "--keep-metal4")) {
            g_test_keep_metal4 = 1;
        } else {
            const ds4_test_entry *entry = test_find_entry(argv[i]);
            if (!entry) {
                fprintf(stderr, "ds4-test: unknown test switch: %s\n", argv[i]);
                test_print_help(argv[0]);
                return 2;
            }
            selected[(size_t)(entry - test_entries)] = true;
        }
    }

    if (run_all) {
        for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
            test_run_entry(&test_entries[i]);
        }
    } else {
        for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
            if (selected[i]) test_run_entry(&test_entries[i]);
        }
    }

#ifndef DS4_NO_GPU
    test_close_engines();
#endif

    if (test_failures) {
        fprintf(stderr, "ds4 tests: %d failure(s)\n", test_failures);
        return 1;
    }
    puts("ds4 tests: ok");
    return 0;
}
