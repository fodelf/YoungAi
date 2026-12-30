/* server_config.c — 机械拆分自 ds4_server.c (12787-13152 行): 命令行解析与 usage。 */

#include "server_internal.h"
#include "../core/core_tier_plan.h"
/* ★客户端不给上限 = 不设上限, 界就是 ctx − 提示★(2026-09-22, 用户令"SERVER_DEFAULT_MAX_TOKENS = 393,216
 * 不要, 这些东西都不对")。以前这里写死 393216(384K), 是一个谁也说不出依据的数: 1M 上下文下它比 ctx 小,
 * 等于服务端替客户端定了一个没人知道的闸。生成该停在哪只有两个合法答案 —— 模型吐 EOS, 或者位置撞到 ctx;
 * 两处 clamp(server_generate_v41.c ctx−prompt / server_generate_body2.inc room)本来就在做后者, 所以这里
 * 给 INT_MAX 就是"不设上限"。运维要硬闸有 --max-output-tokens(默认 0 = 不武装), 调用方要短输出自己传 max_tokens。
 * 实撞代价(09-22): 探针与服务端各自的上限把"写完第八节自己停"切成了"顶格不停", 整天按错的形态查了一遍。
 * 常量在 server_types2.h(trace 也要认它)。 */
#ifndef DS4_NO_GPU
#include "young_gpu.h"
#endif

static int parse_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v <= 0 || v > INT_MAX) {
        server_log(DS4_LOG_DEFAULT, "ds4-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonneg_int_arg(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!s[0] || *end || v < 0 || v > INT_MAX) {
        server_log(DS4_LOG_DEFAULT, "ds4-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return (int)v;
}

static float parse_float_arg(const char *s, const char *opt, float minv, float maxv) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (!s[0] || *end || v < minv || v > maxv) {
        server_log(DS4_LOG_DEFAULT, "ds4-server: invalid value for %s: %s", opt, s);
        exit(2);
    }
    return v;
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc) {
        server_log(DS4_LOG_DEFAULT, "ds4-server: missing value for %s", opt);
        exit(2);
    }
    return argv[++(*i)];
}

void log_context_memory(ds4_backend backend, int ctx_size) {
    ds4_context_memory m = ds4_context_memory_estimate(backend, ctx_size);
    server_log(DS4_LOG_DEFAULT,
               "ds4-server: context buffers %.2f MiB (ctx=%d, backend=%s, prefill_chunk=%u, raw_kv_rows=%u, compressed_kv_rows=%u)",
               (double)m.total_bytes / (1024.0 * 1024.0),
               ctx_size,
               ds4_backend_name(backend),
               m.prefill_cap,
               m.raw_cap,
               m.comp_cap);
}


/* 跨文件全局 (声明在 server_types2.h): 渲染/引导层没有 cfg 可传, 走全局。 */
int g_base_native = 0;
bool g_primer_compact = false;

void usage(FILE *fp) {
    fprintf(fp,
        "Usage: ds4-server [options]\n"
        "\n"
        "Model and runtime:\n"
        "  -m, --model FILE\n"
        "      GGUF model path. Default: ds4flash.gguf\n"
        "  -n, --tokens N\n"
        "      Default max output tokens when the client omits a limit.\n"
        "      Default: no cap - generation ends at EOS or at the context edge (ctx - prompt).\n"
        "  --max-output-tokens N\n"
        "      Hard server-side cap on output tokens per request, overriding larger client limits.\n"
        "      0 disables; protects a single-worker local server from runaway generations. Default: 0\n"
        "  --dry-multiplier F [--dry-base F] [--dry-allowed-length N]\n"
        "      DRY sequence-repetition penalty on the V4.1 decode path, applied to every request (works at temperature 0).\n"
        "      0 disables (default: bare model output). Defaults: base 1.75, allowed length 2\n"
        "  --nothink\n"
        "      Force non-thinking mode for every request, ignoring client thinking configs.\n"
        "      For served base models without think training.\n"
        "  --tool-primer\n"
        "      Seed tool-enabled turns with the DSML tool-call opener (base/continuation\n"
        "      models act by continuing a prefix, not by following instructions).\n"
        "  --residual FILE\n"
        "      1-bit residual expert sidecar GGUF layered over the base quant.\n"
        "  --vq-dir DIR\n"
        "      VQ codebook sidecar directory (takes precedence over --residual).\n"
        "  --spec\n"
        "      DSpark speculative decoding + online scheduler (greedy-lossless).\n"
        "  --no-dspark\n"
        "      V4.1: turn off speculative decoding (on by default; greedy requests only,\n"
        "      output byte-identical to plain decoding; sampled requests always decode plainly).\n"
        "  --no-kv-reuse\n      V4.1: prefill every request from token 0 (default: resume from the previous prompt's KV).\n"
        "  --draft-gguf FILE | --draft-zchain FILE\n"
        "      Standalone DSpark drafter GGUF and its amplifier sidecar.\n"
        "  --vision-gguf FILE|off\n      Vision tower sidecar GGUF (DeepSeek-ViT + aligner); image blocks go through it. Default: <model stem>.vision.gguf next to\n"
        "      the model when it exists (weights are read per image and dropped afterwards, never resident); off = never attach one.\n"
        "  --posttrain DIR\n"
        "      V4.1 three-file deploy, third file: post-training gain directory multiplied into --zchain.\n"
        "  --posttrain-cal DIR|off\n"
        "      Optional second post-training overlay (Qwen4 auto-loads matching calibration by base.fnv; off disables).\n"
        "  --engram-dir DIR\n"
        "      Folder or file for the n-gram/PLE table (else sibling next to model, then GGUF metadata path).\n"
        "  --mm-image-cmd CMD\n"
        "      External multimodal image encoder command (default: probe ./mm-ui).\n"
        "  --mem-budget-mb N\n"
        "      Arm the memory guardrails (watchdog 90%% abort, L1 85%% load gate,\n"
        "      expert resident/stream AUTO verdict). Unset = disarmed.\n"
        "  --prefill-chunk N\n"
        "      Prefill batch chunk cap in tokens (0 = whole prompt as one batch).\n"
        "  --batch N\n"
        "      Merge up to N concurrent non-streaming tool-free chat requests into one\n"
        "      batched decode (0 disables; max 8). Default: 0\n"
        "  --base-native\n"
        "      Render chat as base-model native scaffolding (# User:/# Assistant:)\n"
        "      instead of DSML role frames; for served base models.\n"
        "  --primer-compact\n"
        "      Tool-primer injects only semantic anchors into the KV (client-visible\n"
        "      text remains full DSML).\n"
        "  -t, --threads N\n"
        "      CPU helper threads for lightweight host-side work.\n"
        "  --chdir DIR\n"
        "      Change working directory before loading the model or runtime assets.\n"
        "  --quality\n"
        "      Prefer exact kernels where faster approximate paths exist; MTP uses strict verification.\n"
        "  --dir-steering-file FILE\n"
        "      Load one f32 direction vector per layer for directional steering.\n"
        "  --dir-steering-ffn F\n"
        "      Apply steering after FFN outputs: y -= F*v*dot(v,y). Default with file: 1\n"
        "  --dir-steering-attn F\n"
        "      Apply steering after attention outputs. Default: 0\n"
        "  --warm-weights\n"
        "      Touch mapped tensor pages before serving. Slower startup, fewer first-use stalls.\n"
        "  --power N\n"
        "      Target GPU duty cycle percentage, 1..100. Default: 100\n"
        "  --metal | --cuda | --cpu | --backend NAME\n"
        "      Select backend explicitly. Defaults to Metal on macOS and CUDA on CUDA builds.\n"
        "  --strict-fp\n"
        "      Strict IEEE-754 shader math (safe math + f32 raw KV + exp2/log2 RoPE)\n"
        "      for cross-GPU parity lanes. Metal only.\n"
        "  --expert-pool-mb N | --expert-pool-pinned SPEC | --expert-pool-auto-pin-top N | --expert-pool-prefetch-top N\n"
        "      Resident routed-expert LRU pool: MiB budget (0 = off), pin whitelist\n"
        "      (\"L20:1,2;L21:7\"), auto-pin top-N, prefetch margin. Metal only.\n"
        "  --expert-pin-file FILE | --expert-pin-mlock-mb N | --resid-pin-mlock-mb N\n"
        "      Frequency hot-expert mlock pins: pin list file, wired budget, and the\n"
        "      residual sidecar's wired budget (0 = off). Metal only.\n"
        "\n"
        "HTTP API:\n"
        "  --host HOST\n"
        "      Bind address. Default: 127.0.0.1\n"
        "  --port N\n"
        "      Bind port. Default: 8000\n"
        "  --cors\n"
        "      Add Access-Control-Allow-* headers for browser JS clients. Does not change --host.\n"
        "  --trace FILE\n"
        "      Write a human-readable session trace: prompts, cache decisions, output, tool calls.\n"
        "  --asr DIR\n"
        "      Speech recognition model directory (Moonshine safetensors + config + tokenizer); serves POST /v1/audio/transcriptions (16 kHz mono 16-bit WAV body).\n"
        "\n"
        "Thinking and sampling:\n"
        "  Requests default to non-thinking mode. thinking={type:enabled}, think=true,\n"
        "  reasoning_effort=high|max, or model=deepseek-reasoner turns thinking on.\n"
        "  Only reasoning_effort=max or output_config.effort=max requests Think Max.\n"
        "  Think Max is applied only when the context is at least " DS4_STRINGIFY(DS4_THINK_MAX_MIN_CONTEXT)
        " tokens; smaller contexts use high.\n"
        "  thinking={type:disabled}, think=false, or model=deepseek-chat selects non-thinking mode.\n"
        "  Sampling knobs a request leaves out fall back to the model card's recipe:\n"
        "  DeepSeek V4.1: temperature=1, top_p=1, min_p=0.02, no top-k cap.\n"
        "  Qwen4-35B-A3B Thinking: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,\n"
        "  presence_penalty=0.0, repetition_penalty=1.0; default output limits 262,144\n"
        "  reasoning + 131,072 final = 393,216 tokens within 1M context.\n"
        "  In thinking mode, client sampling knobs are ignored like the official API.\n"
        "  V4.1 path: knobs a request sends are honoured as sent, thinking mode included.\n"
        "  Greedy decoding needs an explicit temperature=0 (ruler scripts send it); speculative\n"
        "  decoding only runs under greedy, so sampled requests decode plain.\n"
        "  Thinking that never closes </think> returns as reasoning_content with empty\n"
        "  content and finish_reason=length (official reasoner shape), not as an answer.\n"
        "\n"
        "Disk KV cache:\n"
        "  --kv-disk-dir DIR\n"
        "      Enable disk KV checkpoints in DIR. The directory is created if needed.\n"
        "  --kv-disk-space-mb N\n"
        "      Disk budget for checkpoint files. Default when enabled: 4096\n"
        "  --kv-cache-min-tokens N\n"
        "      Do not save or load checkpoints shorter than N tokens. Default: 512\n"
        "  --kv-cache-cold-max-tokens N\n"
        "      Cold first prompts in [min,N] are saved automatically. 0 disables cold saves. Default: 30000\n"
        "  --kv-cache-continued-interval-tokens N\n"
        "      Save at absolute aligned frontiers spaced about N tokens apart. 0 disables. Default: 10000\n"
        "  --kv-cache-boundary-trim-tokens N\n"
        "      Trim this many tail tokens before cold boundary saves to avoid tokenizer boundary merges. Default: 32\n"
        "  --kv-cache-boundary-align-tokens N\n"
        "      Align cold boundary saves down to this token multiple. 0 disables alignment. Default: 2048\n"
        "  --kv-cache-reject-different-quant\n"
        "      Refuse checkpoints written by the same model with a different routed-expert quantization.\n"
        "  --disable-exact-dsml-tool-replay\n"
        "      Disable the tool-id -> exact sampled DSML map. Tool history falls back to canonical JSON rendering.\n"
        "  --tool-memory-max-ids N\n"
        "      Maximum exact tool-call IDs kept in RAM for replay. Default: 100000\n"
        "\n"
        "  Cache triggers:\n"
        "      cold       save a stable prefix of a long first prompt before generation starts\n"
        "      continued  save absolute aligned restart frontiers during long prefill or generation\n"
        "      evict      save the live conversation before another request replaces it\n"
        "      shutdown   save the live conversation when the server exits cleanly\n"
        "\n"
        "Normal server command:\n"
        "  ./ds4-server -m gguf/qwen4/<model>.gguf   (context comes from model metadata; backend/MTP/sidecars auto-configure)\n"
        "\n"
        "Notes:\n"
        "  Use /v1/chat/completions, /v1/responses, /v1/completions, or /v1/messages.\n"
        "  GET / serves a browser chat page from web/chat.html (same origin, no --cors needed).\n"
        "  Disk KV caching is best for agents that resend long prompts with stable prefixes.\n"
        "\n"
        "  -h, --help\n"
        "      Show this help.\n");
    fprintf(fp, "\nDistributed inference:\n");
    ds4_dist_usage(fp);
}

static ds4_backend parse_backend_arg(const char *s, const char *arg) {
    if (!strcmp(s, "metal")) return DS4_BACKEND_METAL;
    if (!strcmp(s, "cuda")) return DS4_BACKEND_CUDA;
    if (!strcmp(s, "cpu")) return DS4_BACKEND_CPU;
    server_log(DS4_LOG_DEFAULT, "ds4-server: invalid %s value: %s", arg, s);
    server_log(DS4_LOG_DEFAULT, "ds4-server: valid server backends are: metal, cuda, cpu");
    exit(2);
}

static ds4_backend default_server_backend(void) {
#ifdef DS4_NO_GPU
    return DS4_BACKEND_CPU;
#elif defined(__APPLE__)
    return DS4_BACKEND_METAL;
#else
    return DS4_BACKEND_CUDA;
#endif
}

server_config parse_options(int argc, char **argv) {
    server_config c = {
        .engine = {
            .model_path = "ds4flash.gguf",
            .backend = default_server_backend(),
        },
        .host = "127.0.0.1",
        .port = 8000,
        .ctx_size = DS4_DEFAULT_CTX_SIZE,
        .default_tokens = SERVER_NO_OUTPUT_CAP,
        .max_output_tokens = 0,
        .dry_multiplier = 0.0f, .dry_base = 1.75f, .dry_allowed_length = 2,
        .force_nothink = false,
        .tool_primer = false,
        .tool_memory_max_ids = DS4_TOOL_MEMORY_DEFAULT_MAX_IDS,
    };
    c.kv_cache = kv_cache_default_options();

#ifndef DS4_NO_GPU
    /* GPU 侧成组 setter 的累积量: 解析完一次性下发(池 setter 一次收全四项)。 */
    uint64_t expert_pool_mb = 0;
    const char *expert_pool_pinned = NULL;
    uint32_t expert_pool_auto_pin_top = 0;
    uint32_t expert_pool_prefetch_top = 0;
    const char *expert_pin_file = NULL;
    uint64_t expert_pin_mlock_mb = 0;
    uint64_t resid_pin_mlock_mb = 0;
#endif
    bool directional_steering_scale_set = false;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            usage(stdout);
            exit(0);
        }
        char dist_parse_err[256] = {0};
        ds4_dist_cli_parse_result dist_parse =
            ds4_dist_parse_cli_arg(arg,
                                   &i,
                                   argc,
                                   argv,
                                   &c.engine.distributed,
                                   dist_parse_err,
                                   sizeof(dist_parse_err));
        if (dist_parse == DS4_DIST_CLI_ERROR) {
            server_log(DS4_LOG_DEFAULT,
                       "ds4-server: %s",
                       dist_parse_err[0] ? dist_parse_err : "invalid distributed option");
            exit(2);
        }
        if (dist_parse == DS4_DIST_CLI_MATCHED) continue;

        if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.engine.model_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--corr")) {
            c.engine.corr_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--zchain")) {
            c.engine.zchain_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--posttrain")) {
            /* 三文件部署第三件(V4.1): 与 --zchain 同构的增益目录, 装载时与 ② 逐元素相乘。与 CLI 同一个全局 setter。 */
            ds4_engine_v41_set_posttrain_dir(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--posttrain-cal")) {
            ds4_engine_v41_set_posttrain_cal_dir(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--engram-dir")) {
            ds4_engine_v41_set_engram_dir(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--finetune")) {
            c.engine.finetune_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--residual")) {
            c.engine.residual_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--vq-dir")) {
            c.engine.vq_dir_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--spec")) {
            c.engine.spec = true;
        } else if (!strcmp(arg, "--no-dspark")) {
            /* V4.1 投机 09-24 起默认开(温 0 请求走投机、输出与纯解码逐字节同; 带采样的请求自动走纯解码)。线上要关不必重编。
             * 解析期就设: 它还决定开模型时三塔的装载优先级。 */
            ds4_engine_v41_set_dspark(0);
        } else if (!strcmp(arg, "--no-kv-reuse")) { ds4_engine_v41_set_kv_reuse(0);   /* 只给 A/B 与精确门(kv_reuse_gate.sh) */
        } else if (!strcmp(arg, "--draft-gguf")) { c.engine.draft_gguf_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--vision-gguf")) { c.engine.vision_gguf_path = need_arg(&i, argc, argv, arg);   /* 视觉塔侧车(2026-10-13) */
        } else if (!strcmp(arg, "--draft-zchain")) { c.engine.draft_zchain_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mm-image-cmd")) {
            c.engine.mm_image_cmd = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mem-budget-mb")) {
            ds4_set_mem_budget_mb(parse_int_arg(need_arg(&i, argc, argv, arg), arg));
        } else if (!strcmp(arg, "--prefill-chunk")) {
            ds4_tool_set_prefill_chunk(parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg));
        } else if (!strcmp(arg, "--batch")) {
            c.batch_max = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (c.batch_max > DS4_SERVER_BATCH_LANES) {
                fprintf(stderr, "ds4-server: --batch %d exceeds lane cap, clamped to %d\n",
                        c.batch_max, DS4_SERVER_BATCH_LANES);   /* 静默钳=用户以为开了更多路 */
                c.batch_max = DS4_SERVER_BATCH_LANES;
            }
        } else if (!strcmp(arg, "--base-native")) {
            g_base_native = 1;
        } else if (!strcmp(arg, "--primer-compact")) {
            g_primer_compact = true;
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx")) {
            /* ★上下文没有参数★(用户 2026-09-22): 与 cli_opts.c 同一处理由。/v1/models 报的 context_length 与每条请求
             * 的 max_tokens 钳位都取 ds4_engine_v41_ctx()(模型元数据, server_main.c 起服时写进 ctx_size), 没有第二个数。 */
            fprintf(stderr, "ds4-server: 上下文由模型元数据(deepseek4.context_length)决定, 没有 %s 这个参数\n", arg);
            exit(2);
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens")) {
            c.default_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--max-output-tokens")) {
            c.max_output_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--dry-multiplier")) {
            c.dry_multiplier = (float)atof(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--dry-base")) {
            c.dry_base = (float)atof(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--dry-allowed-length")) {
            c.dry_allowed_length = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--nothink")) {
            c.force_nothink = true;
        } else if (!strcmp(arg, "--tool-primer")) {
            c.tool_primer = true;
        } else if (!strcmp(arg, "--soul")) {
            const char *soul_path = need_arg(&i, argc, argv, arg);
            FILE *sf = fopen(soul_path, "rb");
            if (!sf) { fprintf(stderr, "ds4-server: cannot open --soul %s\n", soul_path); exit(1); }
            fseek(sf, 0, SEEK_END);
            long sn = ftell(sf);
            fseek(sf, 0, SEEK_SET);
            g_soul_text = xmalloc((size_t)sn + 1u);
            if (fread(g_soul_text, 1, (size_t)sn, sf) != (size_t)sn) {
                fprintf(stderr, "ds4-server: short read on --soul %s\n", soul_path); exit(1);
            }
            g_soul_text[sn] = '\0';
            fclose(sf);
        } else if (!strcmp(arg, "--knowledge")) {
            knowledge_load(need_arg(&i, argc, argv, arg));   /* 知识环检索库 (--- 分块) */
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.engine.n_threads = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--chdir")) {
            c.chdir_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--host")) {
            c.host = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--port")) {
            c.port = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--cors")) {
            c.enable_cors = true;
        } else if (!strcmp(arg, "--trace")) {
            c.trace_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--render-anthropic")) {
            c.render_list = need_arg(&i, argc, argv, arg);   /* 渲染清单(一行 "请求体.json<TAB>输出前缀"), 见 server_main.c render_batch */
        } else if (!strcmp(arg, "--asr")) {
            c.asr_dir = need_arg(&i, argc, argv, arg);   /* 语音识别模型目录(server_asr.c, 2026-10-14) */
        } else if (!strcmp(arg, "--kv-disk-dir")) {
            c.kv_disk_dir = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--kv-disk-space-mb")) {
            c.kv_disk_space_mb = (uint64_t)parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-min-tokens")) {
            c.kv_cache.min_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-cold-max-tokens")) {
            c.kv_cache.cold_max_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-continued-interval-tokens")) {
            c.kv_cache.continued_interval_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-boundary-trim-tokens")) {
            c.kv_cache.boundary_trim_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-boundary-align-tokens")) {
            c.kv_cache.boundary_align_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-reject-different-quant")) {
            c.kv_cache_reject_different_quant = true;
        } else if (!strcmp(arg, "--disable-exact-dsml-tool-replay")) {
            c.disable_exact_dsml_tool_replay = true;
        } else if (!strcmp(arg, "--tool-memory-max-ids")) {
            c.tool_memory_max_ids = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (c.tool_memory_max_ids <= 0) {   /* 旧行为: 0 被 getter 静默兜回默认 100000 */
                fprintf(stderr, "ds4-server: --tool-memory-max-ids must be > 0 (got %d); "
                                "0 does not mean unlimited\n", c.tool_memory_max_ids);
                exit(1);
            }
        } else if (!strcmp(arg, "--quality")) {
            c.engine.quality = true;
        } else if (!strcmp(arg, "--power")) {
            c.engine.power_percent = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (c.engine.power_percent < 1 || c.engine.power_percent > 100) {
                server_log(DS4_LOG_DEFAULT, "ds4-server: --power must be between 1 and 100");
                exit(2);
            }
        } else if (!strcmp(arg, "--dir-steering-file")) {
            c.engine.directional_steering_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--dir-steering-ffn")) {
            c.engine.directional_steering_ffn = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--dir-steering-attn")) {
            c.engine.directional_steering_attn = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--warm-weights")) {
            c.engine.warm_weights = true;
#ifndef DS4_NO_GPU
        } else if (!strcmp(arg, "--strict-fp")) {
            ds4_gpu_set_strict_fp(1);
        } else if (!strcmp(arg, "--expert-pool-mb")) {
            expert_pool_mb = (uint64_t)parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--expert-pool-pinned")) {
            expert_pool_pinned = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--expert-pool-auto-pin-top")) {
            expert_pool_auto_pin_top = (uint32_t)parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--expert-pool-prefetch-top")) {
            expert_pool_prefetch_top = (uint32_t)parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--expert-pin-file")) {
            expert_pin_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--expert-pin-mlock-mb")) {
            expert_pin_mlock_mb = (uint64_t)parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--resid-pin-mlock-mb")) {
            resid_pin_mlock_mb = (uint64_t)parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
#endif
        } else if (!strcmp(arg, "--metal")) {
            c.engine.backend = DS4_BACKEND_METAL;
        } else if (!strcmp(arg, "--cuda")) {
            c.engine.backend = DS4_BACKEND_CUDA;
        } else if (!strcmp(arg, "--backend")) {
            c.engine.backend = parse_backend_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--cpu")) {
            c.engine.backend = DS4_BACKEND_CPU;
        } else if (ds4_tier_parse_cli_arg(arg, &i, argc, argv)) {
            continue;
        } else {
            server_log(DS4_LOG_DEFAULT, "ds4-server: unknown option: %s", arg);
            usage(stderr);
            exit(2);
        }
    }
    if (c.kv_cache.cold_max_tokens > 0 &&
        c.kv_cache.cold_max_tokens < c.kv_cache.min_tokens)
    {
        server_log(DS4_LOG_DEFAULT,
                   "ds4-server: --kv-cache-cold-max-tokens must be 0 or >= --kv-cache-min-tokens");
        exit(2);
    }
#ifndef DS4_NO_GPU
    ds4_gpu_set_expert_pool(expert_pool_mb, expert_pool_pinned,
                            expert_pool_auto_pin_top, expert_pool_prefetch_top);
    ds4_gpu_set_expert_pin(expert_pin_file, expert_pin_mlock_mb, resid_pin_mlock_mb);
#endif
    if (c.engine.directional_steering_file && !directional_steering_scale_set) {
        c.engine.directional_steering_ffn = 1.0f;
    }
    char dist_err[256];
    if (ds4_dist_prepare_engine_options(&c.engine.distributed,
                                        &c.engine,
                                        dist_err,
                                        sizeof(dist_err)) != 0) {
        server_log(DS4_LOG_DEFAULT, "ds4-server: %s", dist_err);
        exit(2);
    }
    return c;
}
