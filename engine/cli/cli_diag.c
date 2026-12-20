#include "young.h"
#include "young_distributed.h"
#include "linenoise.h"

/* ds4 CLI.
 *
 * One-shot mode builds a single DeepSeek chat prompt and exits.  Interactive
 * mode keeps a rendered token transcript plus one ds4_session, so follow-up
 * turns reuse the live Metal KV checkpoint just like the server does.  The CLI
 * deliberately keeps policy here and leaves graph/cache mechanics inside the
 * engine API. */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>
#include <unistd.h>
#include "cli_internal.h"


/* teacher-forced 逐位打分(2026-08-14 公开对拍): 读 ids 文件(空白分隔 token id),
 * 首 token prefill 后逐位: 导出全词表 raw logits → 强制喂真值下一 token。
 * 输出=量化器 DS4_DUMP_LOGITS 同构二进制(int32 S,V + fp32[S*V]) → anchor_metrics 直接对表。 */
/* 整文件读进内存(--image 的图片字节; 二进制, 不加 NUL 语义) */
static unsigned char *cli_read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    const long L = ftell(f); if (L < 0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char *b = malloc((size_t)L + 1); if (!b) { fclose(f); return NULL; }
    if (fread(b, 1, (size_t)L, f) != (size_t)L) { free(b); fclose(f); return NULL; }
    fclose(f); *len = (size_t)L; return b;
}
/* V4.1 贪心生成(P2c 冒烟出口): 逐 token 打印文本, 采样/会话/服务接入是 P5 */
static int v41_emit_print(int token, void *ud) {
    ds4_engine *engine = (ds4_engine *)ud;
    if (token == ds4_token_eos(engine)) return 1;
    size_t len = 0; char *txt = ds4_token_text(engine, token, &len);
    if (txt) { fwrite(txt, 1, len, stdout); fflush(stdout); }
    return 0;
}
/* 解码采样面: 不给 --temp 就是 ds4.h 的官方默认(温 1.0), 与服务端、V4 CLI 同一份数。以前 V4.1 路不给 --temp = 裸 argmax,
 * 帮助里写着 "Default: 1" 实际却是 0, 09-28 撞在"以五结尾"类请求的死循环上。尺脚本要贪心就显式 --temp 0。
 * top_k 0 = 全词表, 与 V4 CLI 的 ds4_session_sample(…, 0, …) 同口径。生成路与取料路(接受率陪审团要温度)都从这里设。 */
static void cli_v41_set_sampling(const cli_config *cfg) {
    const ds4_decode_sampling sp = {
        .temperature = cfg->gen.temperature, .top_p = cfg->gen.top_p, .min_p = cfg->gen.min_p,
        .top_k = cfg->gen.top_k, .seed = cfg->gen.seed, .freq_penalty = 0.f, .presence_penalty = 0.f,
        .dry_multiplier = cfg->gen.dry_multiplier, .dry_base = cfg->gen.dry_base > 1.f ? cfg->gen.dry_base : 1.75f,
        .dry_allowed_length = cfg->gen.dry_allowed_length > 0 ? cfg->gen.dry_allowed_length : 2,
    };
    ds4_engine_set_decode_sampling(&sp);
}
int run_v41_generation(ds4_engine *engine, const cli_config *cfg, const ds4_tokens *prompt) {
    if (cfg->gen.multi_probe > 0) return run_v41_multi_probe(engine, cfg, prompt);   /* 并发探针(cli_multi.c): 提示已按模板渲染好 */
    cli_v41_set_sampling(cfg);
    ds4_engine_v41_set_prof(cfg->gen.v41_prof);
    ds4_engine_v41_set_decoder_full(cfg->gen.decoder_full);
    /* 两个标志同时给 = 关(显式的"关"压过显式的"开", 免得脚本里两条都留着还以为开着); 都不给 = 默认开(1), 见 core_v41_api.c */
    ds4_engine_v41_set_dspark(cfg->gen.no_dspark ? 0 : (cfg->gen.dspark ? 2 : 1));
    ds4_engine_v41_set_graph(!cfg->gen.no_graph);
    ds4_engine_v41_set_vq_group(!cfg->gen.no_vq_group);
    ds4_engine_v41_set_emit_trace(cfg->gen.emit_trace);
    ds4_engine_v41_set_block(cfg->gen.dspark_block > 0 ? (unsigned)cfg->gen.dspark_block : 0u);
    ds4_engine_v41_set_verify_k(cfg->gen.verify_k > 0 ? (unsigned)cfg->gen.verify_k : 0u);
    ds4_engine_v41_set_draft_amp(cfg->gen.draft_amp);
    ds4_engine_v41_set_chunk(cfg->gen.v41_chunk);
    /* --image FILE(可多次): 提示里的占位 token 按图展开(core_v41_vision.c); 没给图就是纯文本 */
    struct ds4_v41_images *imgs = NULL;
    int *ptok = (int *)prompt->v, pn = (int)prompt->len;
    if (cfg->gen.n_images > 0) {
        ds4_v41_image_src src[CLI_MAX_IMAGES]; unsigned char *blob[CLI_MAX_IMAGES];
        for (int i = 0; i < cfg->gen.n_images; i++) {
            size_t len = 0;
            blob[i] = cli_read_file(cfg->gen.images[i], &len);
            if (!blob[i]) { fprintf(stderr, "ds4: --image 读不到 %s\n", cfg->gen.images[i]); for (int j = 0; j < i; j++) free(blob[j]); return 1; }
            src[i].data = blob[i]; src[i].len = len;
        }
        char err[256];
        imgs = ds4_v41_images_prepare(engine, prompt->v, (int)prompt->len, src, cfg->gen.n_images, &ptok, &pn, err, sizeof err);
        for (int i = 0; i < cfg->gen.n_images; i++) free(blob[i]);
        if (!imgs) { fprintf(stderr, "ds4: 图片处理失败: %s\n", err); return 1; }
    }
    int rc = ds4_engine_v41_generate_argmax(engine, ptok, pn, imgs, cfg->gen.n_predict, v41_emit_print, engine);
    fputc('\n', stdout);
    if (imgs) { ds4_v41_images_free(imgs); free(ptok); }
    return rc;
}

/* --gen-ids FILE: 文件里的 token id 当提示(整段预填), 之后照常解码续写。
 * ★为什么要它★(2026-09-22): 要判"解码路写的状态跟预填写的状态一不一样", 就得拿同一段上下文跑两次 ——
 * 一次让解码路自己写出来, 一次整段重新预填再续写。而真实请求的序列只有 token id 是准的:
 * 把文本重新分词拼不回引擎当时真吃的那一串(09-20 实撞 79 vs 75 个 token)。--score-ids 只出 logits 不续写,
 * 所以单独开这个口子。它不改任何执行路径, 与 -p 走的是同一个 run_v41_generation。 */
int run_gen_ids(ds4_engine *engine, const cli_config *cfg) {
    FILE *fi = fopen(cfg->gen.gen_ids_path, "r");
    if (!fi) { fprintf(stderr, "ds4: --gen-ids 打不开 %s\n", cfg->gen.gen_ids_path); return 1; }
    ds4_tokens prompt = {0};
    int t;
    while (fscanf(fi, "%d", &t) == 1) ds4_tokens_push(&prompt, t);
    fclose(fi);
    if (prompt.len < 1) { fprintf(stderr, "ds4: --gen-ids 文件里没有 token id\n"); ds4_tokens_free(&prompt); return 1; }
    if (!ds4_engine_is_v41(engine)) { fprintf(stderr, "ds4: --gen-ids 只接 V4.1 路\n"); ds4_tokens_free(&prompt); return 1; }
    fprintf(stderr, "ds4: --gen-ids 提示 %d token(按 id 原样喂, 不重新分词)\n", prompt.len);
    const int rc = run_v41_generation(engine, cfg, &prompt);
    ds4_tokens_free(&prompt);
    return rc;
}

int run_score_ids(ds4_engine *engine, const cli_config *cfg) {
    FILE *fi = fopen(cfg->gen.score_ids_path, "r");
    if (!fi) { fprintf(stderr, "ds4: --score-ids 打不开 %s\n", cfg->gen.score_ids_path); return 1; }
    int cap = 8192, n = 0, t;
    int *ids = malloc((size_t)cap * sizeof(int));
    while (fscanf(fi, "%d", &t) == 1) {
        if (n >= cap) { cap *= 2; ids = realloc(ids, (size_t)cap * sizeof(int)); }
        ids[n++] = t;
    }
    fclose(fi);
    if (n < 2) { fprintf(stderr, "ds4: score-ids 少于 2 token\n"); free(ids); return 1; }
    /* ★取料模式(mtp.md M6)★: 同一份 ids, 改成"一位一块 + 每位跑一轮草稿器", 出 (草稿隐态, 主模型隐态) 对
     * 与首位一致率。必须配 --decoder-full —— 块 1 时 CED 会让非末块不出 logits, 靶直接是错的(不报错)。 */
    if (cfg->gen.dcap_path) {
        /* ★这条路不经过 run_v41_generation, 所以那边设的几个开关这里要自己设一遍★
         * (2026-09-16 实撞: --draft-amp 在取料路上静默没生效, 判决数一模一样, 看着像"方法没用"。) */
        ds4_engine_v41_set_decoder_full(cfg->gen.decoder_full);
        ds4_engine_v41_set_draft_amp(cfg->gen.draft_amp);
        ds4_engine_v41_set_draft_amp_scale(cfg->gen.draft_amp_scale > 0.f ? cfg->gen.draft_amp_scale : 1.0f);
        ds4_engine_v41_set_prof(cfg->gen.v41_prof);
        ds4_engine_v41_set_block(cfg->gen.dspark_block > 0 ? (unsigned)cfg->gen.dspark_block : 0u);
        if (!cfg->gen.decoder_full)
            fprintf(stderr, "ds4: ★--dspark-capture 必须配 --decoder-full★(否则 CED 让每块不出 logits, 靶是错的)\n");
        cli_v41_set_sampling(cfg);   /* 温度给接受率陪审团(温 0 = 只出贪心一致率) */
        const int rc = ds4_engine_v41_dspark_capture(engine, ids, n, cfg->gen.dcap_path, cfg->gen.dcap_prompt);
        free(ids);
        return rc;
    }
    /* V4.1(2026-09-12): 分块增量前向出全位置 logits(同构输出, anchor_metrics 直接对表) */
    if (ds4_engine_is_v41(engine)) {
        ds4_engine_v41_set_prof(cfg->gen.v41_prof);
        ds4_engine_v41_set_score_aux(cfg->gen.score_nll_path, cfg->gen.score_topk_path,
                                     cfg->gen.score_topk, cfg->gen.score_rms_path, cfg->gen.score_no_logits);
        ds4_engine_v41_set_score_split(cfg->gen.score_split);
        int rc = ds4_engine_v41_score_ids(engine, ids, n, cfg->gen.score_out_path ? cfg->gen.score_out_path : "/tmp/ds4_score.bin",
                                          cfg->gen.v41_no_engram, cfg->gen.v41_chunk);
        free(ids); return rc;
    }
    ds4_session *session = NULL;
    if (ds4_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "ds4: --score-ids 需要图会话后端\n"); free(ids); return 1;
    }
    char err[160];
    /* 首 token 走正常 S=1 sync 预填(与 --dump-logits 同路)。旧"CUDA 挂死绕道"(空会话
     * eval 单步)已撤: ①当年的"sync 挂死"实为 timeout 进程组 SIGTTIN 停机误诊;
     * ②空会话 pos=0 的 decode 反而是双后端都没验证过的边角, CUDA 上实测
     * "cuda decode failed"(与模型无关, v2/allq2 同挂)。 */
    ds4_tokens first = { .v = ids, .len = 1, .cap = 1 };
    if (ds4_session_sync(session, &first, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: 首 token 预填失败: %s\n", err);
        ds4_session_free(session); free(ids); return 1;
    }
    const int vocab = ds4_engine_vocab_size(engine);
    float *logits = malloc((size_t)vocab * sizeof(float));
    FILE *fo = fopen(cfg->gen.score_out_path ? cfg->gen.score_out_path : "/tmp/ds4_score.bin", "wb");
    if (!fo || !logits) { fprintf(stderr, "ds4: score 输出打不开\n"); ds4_session_free(session); free(ids); return 1; }
    int hd[2] = { n, vocab };
    fwrite(hd, 4, 2, fo);
    for (int i = 1; i <= n; i++) {
        if (ds4_session_copy_logits(session, logits, vocab) != vocab) {
            fprintf(stderr, "ds4: 位置 %d 取 logits 失败\n", i - 1); break;
        }
        fwrite(logits, 4, (size_t)vocab, fo);
        if (i == n) break;
        if (ds4_session_eval(session, ids[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "ds4: 位置 %d 强制喂入失败: %s\n", i, err); break;
        }
        if (i % 128 == 0) fprintf(stderr, "[score] %d/%d\n", i, n);
    }
    fclose(fo); free(logits); free(ids);
    ds4_session_free(session);
    fprintf(stderr, "[score] 完成 S=%d V=%d → %s\n", n, vocab,
            cfg->gen.score_out_path ? cfg->gen.score_out_path : "/tmp/ds4_score.bin");
    return 0;
}

int run_logits_dump(ds4_engine *engine, const cli_config *cfg, const ds4_tokens *prompt) {
    ds4_session *session = NULL;
    if (ds4_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "ds4: --dump-logits requires a graph session backend\n");
        return 1;
    }
    if (cli_wait_distributed_route(cfg, session) != 0) {
        ds4_session_free(session);
        return 1;
    }

    char err[160];
    cli_prefill_progress progress = {
        .base_tokens = 0,
        .input_tokens = prompt->len,
        .use_color = ds4_log_is_tty(stderr),
    };
    ds4_session_set_progress(session, cli_prefill_progress_cb, &progress);
    ds4_session_set_display_progress(session,
                                     progress.use_color ? cli_prefill_progress_cb : NULL,
                                     progress.use_color ? &progress : NULL);
    if (ds4_session_sync(session, prompt, err, sizeof(err)) != 0) {
        ds4_session_set_progress(session, NULL, NULL);
        ds4_session_set_display_progress(session, NULL, NULL);
        fprintf(stderr, "ds4: prompt processing failed: %s\n", err);
        ds4_session_free(session);
        return 1;
    }
    ds4_session_set_progress(session, NULL, NULL);
    ds4_session_set_display_progress(session, NULL, NULL);

    const int vocab = ds4_engine_vocab_size(engine);
    float *logits = malloc((size_t)vocab * sizeof(logits[0]));
    if (!logits) {
        ds4_session_free(session);
        return 1;
    }
    if (ds4_session_copy_logits(session, logits, vocab) != vocab) {
        fprintf(stderr, "ds4: failed to copy session logits\n");
        free(logits);
        ds4_session_free(session);
        return 1;
    }

    FILE *fp = fopen(cfg->gen.dump_logits_path, "wb");
    if (!fp) {
        fprintf(stderr, "ds4: failed to open --dump-logits file: %s\n", cfg->gen.dump_logits_path);
        free(logits);
        ds4_session_free(session);
        return 1;
    }

    fprintf(fp, "{\n  \"source\":\"ds4\",\n  \"model\":");
    json_write_string(fp, cfg->engine.model_path, strlen(cfg->engine.model_path));
    fprintf(fp,
            ",\n  \"backend\":\"%s\",\n  \"quant_bits\":%d,\n"
            "  \"prompt_tokens\":%d,\n  \"ctx\":%d,\n  \"vocab\":%d,\n",
            ds4_backend_name(cfg->engine.backend),
            ds4_engine_routed_quant_bits(engine),
            prompt->len,
            cfg->gen.ctx_size,
            vocab);
    const int argmax = ds4_session_argmax(session);
    fputs("  \"argmax_token\":", fp);
    json_write_token(fp, engine, argmax);
    fprintf(fp, ",\n  \"argmax_logit\":%.9g,\n  \"logits\":[", logits[argmax]);
    for (int i = 0; i < vocab; i++) {
        if (i) fputc(',', fp);
        if ((i % 8) == 0) fputs("\n    ", fp);
        if (isfinite(logits[i])) {
            fprintf(fp, "%.9g", logits[i]);
        } else {
            fputs("null", fp);
        }
    }
    fputs("\n  ]\n}\n", fp);
    if (fclose(fp) != 0) {
        fprintf(stderr, "ds4: failed to close --dump-logits file: %s\n", cfg->gen.dump_logits_path);
        free(logits);
        ds4_session_free(session);
        return 1;
    }

    free(logits);
    ds4_session_free(session);
    return 0;
}

int run_logprob_dump(ds4_engine *engine, const cli_config *cfg, const ds4_tokens *prompt) {
    ds4_session *session = NULL;
    if (ds4_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "ds4: --dump-logprobs requires a graph session backend\n");
        return 1;
    }
    if (cli_wait_distributed_route(cfg, session) != 0) {
        ds4_session_free(session);
        return 1;
    }

    char err[160];
    cli_prefill_progress progress = {
        .base_tokens = 0,
        .input_tokens = prompt->len,
        .use_color = ds4_log_is_tty(stderr),
    };
    ds4_session_set_progress(session, cli_prefill_progress_cb, &progress);
    ds4_session_set_display_progress(session,
                                     progress.use_color ? cli_prefill_progress_cb : NULL,
                                     progress.use_color ? &progress : NULL);
    if (ds4_session_sync(session, prompt, err, sizeof(err)) != 0) {
        ds4_session_set_progress(session, NULL, NULL);
        ds4_session_set_display_progress(session, NULL, NULL);
        fprintf(stderr, "ds4: prompt processing failed: %s\n", err);
        ds4_session_free(session);
        return 1;
    }
    ds4_session_set_progress(session, NULL, NULL);
    ds4_session_set_display_progress(session, NULL, NULL);

    /* 贪心 argmax 续写: 钉生成区边界(anticycle 不再扫 prompt), 贪心路径投机门=1。 */
    ds4_session_mark_generation_start(session);
    ds4_session_set_spec_greedy(session, 1);

    FILE *fp = fopen(cfg->gen.dump_logprobs_path, "wb");
    if (!fp) {
        fprintf(stderr, "ds4: failed to open --dump-logprobs file: %s\n", cfg->gen.dump_logprobs_path);
        ds4_session_free(session);
        return 1;
    }

    int k = cfg->gen.dump_logprobs_top_k > 0 ? cfg->gen.dump_logprobs_top_k : 20;
    if (k > 128) k = 128;
    ds4_token_score *scores = calloc((size_t)k, sizeof(scores[0]));
    if (!scores) {
        fclose(fp);
        ds4_session_free(session);
        return 1;
    }

    fprintf(fp, "{\n  \"source\":\"ds4\",\n  \"prompt_tokens\":%d,\n  \"ctx\":%d,\n  \"top_k\":%d,\n  \"steps\":[\n",
            prompt->len, cfg->gen.ctx_size, k);
    int generated = 0;
    int max_tokens = cfg->gen.n_predict;
    int room = ds4_session_ctx(session) - ds4_session_pos(session);
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;
    for (; generated < max_tokens; generated++) {
        int n = ds4_session_top_logprobs(session, scores, k);
        int token = ds4_session_argmax(session);
        if (generated) fputs(",\n", fp);
        fprintf(fp, "    {\"step\":%d,\"selected\":", generated);
        json_write_token(fp, engine, token);
        fputs(",\"top_logprobs\":[", fp);
        for (int i = 0; i < n && scores[i].id >= 0; i++) {
            if (i) fputc(',', fp);
            fputs("{\"token\":", fp);
            json_write_token(fp, engine, scores[i].id);
            fprintf(fp, ",\"logit\":%.9g,\"logprob\":%.9g}", scores[i].logit, scores[i].logprob);
        }
        fputs("]}", fp);

        if (token == ds4_token_eos(engine)) break;
        if (ds4_session_eval(session, token, err, sizeof(err)) != 0) {
            fprintf(stderr, "ds4: decode failed while dumping logprobs: %s\n", err);
            free(scores);
            fclose(fp);
            ds4_session_free(session);
            return 1;
        }
    }
    fputs("\n  ]\n}\n", fp);
    if (fclose(fp) != 0) {
        fprintf(stderr, "ds4: failed to close --dump-logprobs file: %s\n", cfg->gen.dump_logprobs_path);
        free(scores);
        ds4_session_free(session);
        return 1;
    }
    free(scores);
    ds4_session_free(session);
    return 0;
}

int run_perplexity_file(ds4_engine *engine, const cli_config *cfg) {
    char *text = read_prompt_file(cfg->gen.perplexity_file_path, true);
    ds4_tokens tokens = {0};
    ds4_tokenize_text(engine, text, &tokens);
    free(text);

    /* Seed the graph with enough real context to stay on the normal Metal
     * prefill path; scoring starts immediately after this fixed prefix. */
    const int prefix_len = 32;
    if (tokens.len <= prefix_len) {
        fprintf(stderr, "ds4: --perplexity-file needs more than %d tokens\n", prefix_len);
        ds4_tokens_free(&tokens);
        return 1;
    }

    int scored = tokens.len - prefix_len;
    if (cfg->gen.n_predict > 0 && scored > cfg->gen.n_predict) scored = cfg->gen.n_predict;
    if (scored > cfg->gen.ctx_size - prefix_len) scored = cfg->gen.ctx_size - prefix_len;
    if (scored <= 0) {
        fprintf(stderr, "ds4: context too small for perplexity scoring\n");
        ds4_tokens_free(&tokens);
        return 1;
    }

    ds4_session *session = NULL;
    if (ds4_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "ds4: --perplexity-file requires a graph session backend\n");
        ds4_tokens_free(&tokens);
        return 1;
    }
    if (cli_wait_distributed_route(cfg, session) != 0) {
        ds4_session_free(session);
        ds4_tokens_free(&tokens);
        return 1;
    }

    ds4_tokens prefix = {0};
    for (int i = 0; i < prefix_len; i++) ds4_tokens_push(&prefix, tokens.v[i]);
    char err[160];
    if (ds4_session_sync(session, &prefix, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds4: perplexity initial token failed: %s\n", err);
        ds4_tokens_free(&prefix);
        ds4_session_free(session);
        ds4_tokens_free(&tokens);
        return 1;
    }
    ds4_tokens_free(&prefix);

    double nll = 0.0;
    for (int j = 0; j < scored; j++) {
        const int i = prefix_len + j;
        ds4_token_score score;
        if (!ds4_session_token_logprob(session, tokens.v[i], &score)) {
            fprintf(stderr, "ds4: failed to score token %d\n", i);
            ds4_session_free(session);
            ds4_tokens_free(&tokens);
            return 1;
        }
        nll -= (double)score.logprob;

        if (((j + 1) % 256) == 0 || j + 1 == scored) {
            fprintf(stderr, "ds4: perplexity scored %d/%d\r", j + 1, scored);
            fflush(stderr);
        }

        if (j + 1 < scored && ds4_session_eval(session, tokens.v[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "\nds4: perplexity decode failed at token %d: %s\n", i, err);
            ds4_session_free(session);
            ds4_tokens_free(&tokens);
            return 1;
        }
    }
    fputc('\n', stderr);

    const double avg_nll = nll / (double)scored;
    printf("tokens=%d scored=%d nll=%.9f avg_nll=%.9f ppl=%.9f\n",
           tokens.len, scored, nll, avg_nll, exp(avg_nll));

    ds4_session_free(session);
    ds4_tokens_free(&tokens);
    return 0;
}
