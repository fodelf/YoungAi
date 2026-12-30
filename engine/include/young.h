#ifndef DS4_H
#define DS4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Public engine boundary.
 * The CLI and server should treat ds4_engine as the loaded model and
 * ds4_session as one mutable inference timeline.  A session owns the live KV
 * cache and logits; callers provide full token prefixes and let
 * ds4_session_sync() reuse, extend, or rebuild the graph state.  Keep this
 * header narrow so HTTP/CLI code does not depend on tensor internals. */

typedef enum { DS4_BACKEND_METAL, DS4_BACKEND_CUDA, DS4_BACKEND_CPU } ds4_backend;

/* 官方 Reasoning Effort 三档 low/high/max = 50/75/100(默认 high); LOW 2026-10-18 加, 以前 low 被折成 75 与官方 encoding.py 不符 */
typedef enum { DS4_THINK_NONE, DS4_THINK_LOW, DS4_THINK_HIGH, DS4_THINK_MAX } ds4_think_mode;

typedef enum {
    DS4_LOG_DEFAULT,
    DS4_LOG_PREFILL,
    DS4_LOG_GENERATION,
    DS4_LOG_KVCACHE,
    DS4_LOG_TOOL,
    DS4_LOG_WARNING,
    DS4_LOG_TIMING,
    DS4_LOG_OK,
    DS4_LOG_ERROR,
} ds4_log_type;

typedef struct {
    int *v;
    int len;
    int cap;
} ds4_tokens;

typedef struct {
    int id;
    float logit;
    float logprob;
} ds4_token_score;

/* 采样默认: 温 1.0, 不截 top_p, min_p 0.02(2026-10-15 用户定, 各入口不带参数都落这里)。尾巴要砍, 决策位不能砍:
 * top_p 1.0 时 2 位量化模型每 ~160 token 从词表尾巴抽出一个垃圾(10-12 SVG 里混进 `#fant`/`排队`, 忠实度门证明不是采样器); 10-12 改 top_p 0.95 切了它,
 * 却在思考复读环里(top-1 0.99)把保留集截成只剩 top-1, 量化压到 2%~6% 的 `</think>` 抽不到 ⇒ 51 圈逐字相同、28 分钟出不来(fable5 10-15)。
 * min_p 门槛相对 top-1(0.99 ⇒ 0.0198): 乱码位(p<9e-4)照样切, `</think>` 大半留下。别回 0.05: 复读区砍光备选 = 退回贪心死循环(09-28)。根治在权重侧。 */
#define DS4_DEFAULT_TEMPERATURE 1.0f
#define DS4_DEFAULT_TOP_P 1.0f
#define DS4_DEFAULT_MIN_P 0.02f
/* Qwen4-35B-A3B 官方最佳实践默认配置(HF 模型卡):
 * - Thinking Mode 采样: temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
 * - Non-Thinking 采样:  temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
 * - Adequate Output Length (1M ctx): Reasoning Content 262,144 + Final Response 131,072 = 393,216
 * - Long Video Understanding / Frame Sampling: longest_edge=469,762,048 (224k video tokens), shortest_edge=4,096,
 *   fps=2, do_sample_frames=true, num_frames=-1 */
#define DS4_QWEN4_THINK_TEMPERATURE 1.0f
#define DS4_QWEN4_THINK_TOP_P 0.95f
#define DS4_QWEN4_THINK_TOP_K 20
#define DS4_QWEN4_THINK_MIN_P 0.0f
#define DS4_QWEN4_THINK_PRESENCE_PENALTY 0.0f
#define DS4_QWEN4_THINK_REPETITION_PENALTY 1.0f
#define DS4_QWEN4_NOTHINK_TEMPERATURE 0.7f
#define DS4_QWEN4_NOTHINK_TOP_P 0.80f
#define DS4_QWEN4_NOTHINK_TOP_K 20
#define DS4_QWEN4_NOTHINK_MIN_P 0.0f
#define DS4_QWEN4_REASONING_MAX_TOKENS 262144
#define DS4_QWEN4_FINAL_MAX_TOKENS 131072
#define DS4_QWEN4_DEFAULT_MAX_TOKENS (DS4_QWEN4_REASONING_MAX_TOKENS + DS4_QWEN4_FINAL_MAX_TOKENS)
#define DS4_QWEN4_VIDEO_LONGEST_EDGE 469762048ULL
#define DS4_QWEN4_VIDEO_SHORTEST_EDGE 4096ULL
#define DS4_QWEN4_VIDEO_FPS 2
#define DS4_QWEN4_VIDEO_DO_SAMPLE_FRAMES 1
#define DS4_QWEN4_VIDEO_NUM_FRAMES (-1)
typedef struct { float temperature, top_p, min_p, presence_penalty; int top_k; } ds4_sampling_defaults;
ds4_sampling_defaults ds4_default_sampling(bool is_qwen4, ds4_think_mode think_mode);
/* session 默认 ctx: CLI 与 server 共用, help 文本经 DS4_STRINGIFY 同源(改此处代码与文档一起变) */
#define DS4_DEFAULT_CTX_SIZE 32768
#define DS4_STRINGIFY_(x) #x
#define DS4_STRINGIFY(x) DS4_STRINGIFY_(x)
/* DeepSeek recommends Think Max only with >=384K ctx; below that keep ordinary thinking.
 * (无 u 后缀: server --help 经 DS4_STRINGIFY 拼文本, 比较端自行转 uint32。) */
#define DS4_THINK_MAX_MIN_CONTEXT 393216

typedef struct ds4_engine ds4_engine;
typedef struct ds4_session ds4_session;
typedef void (*ds4_session_progress_fn)(void *ud, const char *event, int current, int total);

typedef enum {
    DS4_DISTRIBUTED_NONE = 0,
    DS4_DISTRIBUTED_COORDINATOR,
    DS4_DISTRIBUTED_WORKER,
} ds4_distributed_role;

typedef struct {
    uint32_t start;
    uint32_t end;
    bool has_output;
    bool set;
} ds4_distributed_layers;

typedef struct {
    ds4_distributed_role role;
    ds4_distributed_layers layers;
    const char *listen_host;
    int listen_port;
    const char *coordinator_host;
    int coordinator_port;
    uint32_t prefill_chunk;
    uint32_t prefill_window;
    /* --dist-prefill-cap: 分布式会话 prefill 批上限(0=自动), 压宽批的专家工作集。 */
    uint32_t prefill_cap;
    uint32_t activation_bits;
    bool replay_check;
    bool debug;
    /* Tensor parallelism (Stage 2 skeleton). Distinct from the layer-pipeline
     * mode above: when tp_enabled, BOTH machines load the full layer stack and
     * run in lockstep, splitting the MoE down_proj input (ff) dimension and
     * summing partial [n_embd] outputs via an all-reduce over a dedicated TP
     * socket. tp_layers caps how many leading layers use the TP split (the rest
     * stay replicated) so the path can be brought up on 2-3 layers first. The
     * existing role/listen/coordinator host:port fields select who listens. */
    bool tp_enabled;
    uint32_t tp_layers;
    /* --reverse-connect: flip who dials whom (coordinator dials a listening
     * worker; TP 模式同义)。Works around a host where one connect direction
     * fails (observed: macOS Local Network privacy refusing in-process connect
     * over the thunderbolt bridge -> EHOSTUNREACH while nc succeeds). The
     * address flags swap accordingly (see dist_cli validation). */
    bool reverse_connect;
} ds4_distributed_options;

typedef struct {
    const char *model_path;
    /* Optional sidecar GGUF holding the per-layer go1b "hidden variable z^L"
     * four-loss correction tensors (blk.{L}.corr_*). When NULL, the engine
     * auto-detects ds4-go1b-corr.gguf next to model_path. Absent => pure 1-bit. */
    const char *corr_path;
    /* Optional 1-bit residual sidecar GGUF (blk.{L}.ffn_*_exps_res, go1b). When set,
     * the routed-MoE sums a second 1-bit layer into each expert. Absent => single 1-bit. */
    const char *residual_path;
    /* go-onebit DQZ2 侧车(--zchain FILE): 逐层 GE 每专家增益(乘进路由权重) + 逐 token
     * 的 routed 缩放 λ(x) + 冻结 z^L。缺省 => 读 GGUF 内嵌 blk.L.opt_*, 都无 => 裸底座。 */
    const char *zchain_path;
    /* --vq-dir: VQ 码本目录侧车(优先于 residual_path; 都缺则用 GGUF 内嵌 blob)。 */
    const char *vq_dir_path;
    /* --draft-gguf: 独立 DSpark drafter GGUF(仅 mtp.* 张量); 主模型自带 mtp.* 时优先。 */
    const char *draft_gguf_path;
    /* --draft-zchain: drafter 反修放大器侧车, 3 层链合并进主链槽 43..45。 */
    const char *draft_zchain_path;
    const char *finetune_path;   /* --finetune: 三文件部署的第三件, 契约见 ds4_zfinetune.h */
    const char *vision_gguf_path;   /* --vision-gguf: 视觉塔侧车 GGUF(视觉塔 + aligner + 各层 bias_vl, 2026-10-13; v41_to_gguf vision 模式出), 主 GGUF 不动; 不给 = 看不了图 */
    /* --mm-image-cmd: 多模态外部图像编码器命令(缺省探 ./mm-ui)。 */
    const char *mm_image_cmd;
    /* --spec: DSpark 投机解码 + 在线调度仲裁(投机/纯解码谁快用谁)。贪心 verify
     * 逐位对照 ⇒ token 序列与纯解码逐字一致, 只换速度不换输出。默认关。 */
    bool spec;
    ds4_backend backend;
    int n_threads;
    const char *directional_steering_file;
    float directional_steering_attn;
    float directional_steering_ffn;
    int power_percent;
    bool warm_weights;
    bool quality;
    bool inspect_only;
    bool tokenizer_only;   /* 只开词表(2026-10-26, ds4-server --render-anthropic): 不加 /tmp/ds4.lock 实例锁、不映射权重、不碰 GPU, 服务开着也能跑; 只许分词/渲染 */
    bool load_slice;
    uint32_t load_layer_start;
    uint32_t load_layer_end;
    bool load_output;
    ds4_distributed_options distributed;
} ds4_engine_options;

typedef void (*ds4_token_emit_fn)(void *ud, int token);
typedef void (*ds4_generation_done_fn)(void *ud);

typedef struct {
    uint64_t total_bytes;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t scratch_bytes;
    uint32_t prefill_cap;
    uint32_t raw_cap;
    uint32_t comp_cap;
} ds4_context_memory;

typedef struct {
    uint8_t *ptr;
    uint64_t len;
    uint64_t cap;
} ds4_session_snapshot;

typedef struct {
    char *path;
    uint64_t bytes;
} ds4_session_payload_file;

int ds4_engine_open(ds4_engine **out, const ds4_engine_options *opt);
void ds4_engine_close(ds4_engine *e);

/* Mode P/G dynamic-routing classifier: true => programming prompt (route to the
 * resident programming model), false => everyday prompt (route to the full
 * cached model). Model-free text heuristic; safe to call before opening any
 * engine, which is exactly what the router needs to pick the model. */
bool ds4_prompt_is_programming(const char *prompt);
void ds4_engine_summary(ds4_engine *e);
int ds4_engine_vocab_size(ds4_engine *e);
int ds4_engine_power(ds4_engine *e);
int ds4_engine_set_power(ds4_engine *e, int power_percent);
/* Multi-domain z-sidecar plugin hot-swap: free the current corr sidecar and
 * load `path` (~90MB, seconds). NULL/"" unloads (pure 1-bit). Call between
 * generations only. Returns 0 on success, -1 on load failure (previous corr
 * is kept in that case). */
int ds4_engine_corr_switch(ds4_engine *e, const char *path);
/* Multimodal registry (ds4_multimodal.c): "text" built in; the "image"
 * family auto-binds the frontend-domain UI-sketch encoder at open when
 * present (--mm-image-cmd > ./mm-ui, built by `make mm-ui`). Server
 * /v1/messages image content blocks consume the registry's TEXT form so
 * rendered prompts / disk-KV prefix keys / exact replay stay byte-stable.
 * NULL before open or on OOM (consumers must fail closed, not fake). */
struct ds4_mm;
struct ds4_mm *ds4_engine_mm(ds4_engine *e);
/* ---- Sampling-lane policy (问答/编程链路的一等抽象) ----
 * The frontend that knows the request shape (server/agent/cli/dist coordinator)
 * declares which lane the session is generating for; the core sampler scopes
 * repeat/anticycle penalties by lane:
 *   FREE          - free content (chat answers, agent prose): freq penalty and
 *                   anticycle bans apply.
 *   TOOL_SYNTAX   - forced tool-call syntax emission: raw logits, no penalties
 *                   (a penalty-diverted syntax token corrupts the protocol).
 *   COPY_EMISSION - copy-constrained value emission (server primer values):
 *                   raw logits; the copy contract REQUIRES verbatim context
 *                   reuse, which the anticycle self-copy ban would forbid.
 * Anticycle bans scan only [generation start, end). Mark the boundary with
 * ds4_session_mark_generation_start (pins at the current checkpoint length;
 * call after prefill, before the first sampled token of a response) or set it
 * explicitly after a rebuild whose checkpoint already contains generated
 * tokens. Unmarked sessions fall back to 0 = whole context (legacy). The env
 * freq-penalty window intentionally IGNORES the boundary (2026-07-06 mono
 * verdict: the early-generation window must include the prompt tail or the
 * 2-bit penalty is too weak). */
enum {
    DS4_LANE_FREE = 0,
    DS4_LANE_TOOL_SYNTAX = 1,
    DS4_LANE_COPY_EMISSION = 2,
};
void ds4_session_set_lane(ds4_session *s, int lane);
int  ds4_session_lane(const ds4_session *s);
void ds4_session_mark_generation_start(ds4_session *s);
void ds4_session_set_generation_start(ds4_session *s, int pos);
/* Per-request penalties (OpenAI frequency_penalty / presence_penalty semantics,
 * counted over the generated region only), FREE lane only. Sessions are reused across requests: call on
 * EVERY request; (0,0) = none/clear. */
void ds4_session_set_request_penalties(ds4_session *s, float freq, float presence);
/* Whether greedy speculative acceptance (copy-spec / MTP argmax gating) is
 * distribution-preserving for the current request: true only at temperature 0.
 * Default true (legacy); frontends must set false for sampled requests so the
 * dist accept gate falls back to plain decode instead of silently going
 * greedy on n-gram hits. */
void ds4_session_set_spec_greedy(ds4_session *s, int greedy_ok);
void ds4_session_set_argmax_exclude(ds4_session *s, int excluded_id);   /* 贪心 argmax 排除的 id(-1 无; bench 排 EOS), 与设备 argmax 同排除 */
int  ds4_session_spec_greedy_ok(const ds4_session *s);
/* Built-in reference-corpus (language-idiom) drafter lookup: longest suffix of
 * tail[0..len) (>= min_g tokens) occurring in the engine's idiom corpus; copies
 * up to cap continuation tokens into out[]. Returns the anchor length, 0 = no
 * match (a miss costs nothing -- callers just decode normally). Used by both
 * the single-machine and distributed copy-spec drafters. */
uint32_t ds4_engine_ref_match(ds4_engine *e, const int *tail, uint32_t len,
                              uint32_t min_g, uint32_t cap,
                              int *out, uint32_t *out_n);
const char *ds4_engine_model_name(ds4_engine *e);
int ds4_engine_layer_count(ds4_engine *e);
uint32_t ds4_engine_layer_compress_ratio(ds4_engine *e, uint32_t layer);
uint64_t ds4_engine_hidden_f32_values(ds4_engine *e);
/* Stable id for cache compatibility.  0 is the original Flash shape, so old
 * KV files with the previously-zero reserved byte remain Flash-compatible;
 * Pro and later shapes must use nonzero ids. */
int ds4_engine_model_id(ds4_engine *e);
int ds4_engine_model_kv_id(ds4_engine *e);   /* KV 兼容键模型半: u8 文件指纹(model_id 只分 Flash/PRO 不够当键) */
const char *ds4_backend_name(ds4_backend backend);
bool ds4_think_mode_enabled(ds4_think_mode mode);
const char *ds4_think_mode_name(ds4_think_mode mode);
const char *ds4_think_max_prefix(void);
const char *ds4_think_effort_prefix(ds4_think_mode mode);   /* V4.1 官方 "Reasoning Effort: N (…)\n\n": HIGH 75 / MAX 100 / 关 = "" */
const char *ds4_chat_system_token(void);                    /* 装载的 tokenizer 有 <｜System｜> ⇒ 该文本, 否则 ""(V4) */
void ds4_chat_set_system_token(bool present);               /* 只给离线单测用: 没有引擎时模拟 V4.1 tokenizer */
bool ds4_chat_is_qwen4(void); void ds4_chat_set_qwen4(bool present);
uint32_t ds4_think_max_min_context(void);
ds4_think_mode ds4_think_mode_for_context(ds4_think_mode mode, int ctx_size);
/* Uses the active model shape selected by ds4_engine_open(); call after opening
 * the GGUF so Flash/Pro dimensions are known. */
ds4_context_memory ds4_context_memory_estimate(ds4_backend backend, int ctx_size);
bool ds4_log_is_tty(FILE *fp);
void ds4_log(FILE *fp, ds4_log_type type, const char *fmt, ...);
int ds4_engine_generate_argmax(ds4_engine *e, const ds4_tokens *prompt,
                               int n_predict, int ctx_size,
                               ds4_token_emit_fn emit,
                               ds4_generation_done_fn done,
                               void *emit_ud,
                               ds4_session_progress_fn progress,
                               void *progress_ud);
int ds4_engine_collect_imatrix(ds4_engine *e,
                               const char *dataset_path,
                               const char *output_path,
                               int ctx_size,
                               int max_prompts,
                               int max_tokens);
void ds4_engine_dump_tokens(ds4_engine *e, const ds4_tokens *tokens);
int ds4_dump_text_tokenization(const char *model_path, const char *text, FILE *fp);
int ds4_engine_head_test(ds4_engine *e, const ds4_tokens *prompt);
#include "young_v41_api.h"   /* V4.1 出口(2026-09-12): --score-ids 分块前向 + 贪心生成 */
int ds4_engine_first_token_test(ds4_engine *e, const ds4_tokens *prompt);
int ds4_engine_metal_graph_test(ds4_engine *e, const ds4_tokens *prompt);
int ds4_engine_metal_graph_full_test(ds4_engine *e, const ds4_tokens *prompt);
int ds4_engine_metal_graph_prompt_test(ds4_engine *e, const ds4_tokens *prompt, int ctx_size);

void ds4_tokens_push(ds4_tokens *tv, int token);
void ds4_tokens_free(ds4_tokens *tv);
void ds4_tokens_copy(ds4_tokens *dst, const ds4_tokens *src);
bool ds4_tokens_starts_with(const ds4_tokens *tokens, const ds4_tokens *prefix);

void ds4_tokenize_text(ds4_engine *e, const char *text, ds4_tokens *out);
void ds4_tokenize_rendered_chat(ds4_engine *e, const char *text, ds4_tokens *out);
void ds4_chat_begin(ds4_engine *e, ds4_tokens *tokens);
void ds4_chat_open_system(ds4_engine *e, ds4_tokens *tokens);   /* 开 system 块(<｜System｜>, 只在没开着时写; V4 无此 token = 不写) */
void ds4_encode_chat_prompt(ds4_engine *e, const char *system, const char *prompt, ds4_think_mode think_mode, ds4_tokens *out);
void ds4_encode_chat_prompt_images(ds4_engine *e, const char *system, const char *prompt, int n_images, ds4_think_mode think_mode, ds4_tokens *out);   /* 用户轮开头放 n 个图片占位(2026-10-13) */
void ds4_chat_append_max_effort_prefix(ds4_engine *e, ds4_tokens *tokens);
void ds4_chat_append_message(ds4_engine *e, ds4_tokens *tokens, const char *role, const char *content);
void ds4_chat_append_assistant_prefix(ds4_engine *e, ds4_tokens *tokens, ds4_think_mode think_mode);

char *ds4_token_text(ds4_engine *e, int token, size_t *len);
int ds4_token_eos(ds4_engine *e); int ds4_token_think_end(ds4_engine *e);   /* 后者 = </think>: 服务端死环检测器强制收口用(server_think_loop.c) */
int ds4_token_user(ds4_engine *e);
int ds4_token_assistant(ds4_engine *e);

int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx_size);
void ds4_session_free(ds4_session *s);
int ds4_session_power(ds4_session *s);
int ds4_session_set_power(ds4_session *s, int power_percent);
bool ds4_session_is_distributed(ds4_session *s);
void ds4_session_set_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud);
/* UI-only progress. It may report fine-grained progress inside a prefill chunk;
 * callers must not treat it as a durable KV checkpoint boundary. */
void ds4_session_set_display_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud);
void ds4_session_report_progress(ds4_session *s, const char *event, int current, int total);
/* Distributed coordinator sessions return 1 when the full layer route is
 * available, 0 when it is still incomplete, and -1 for a local API error. */
int ds4_session_distributed_route_ready(ds4_session *s, char *err, size_t errlen);

typedef enum {
    DS4_SESSION_REWRITE_ERROR = -1,
    DS4_SESSION_REWRITE_OK = 0,
    /* The live backend state cannot be rewritten safely in place.  The caller should
     * restore an older checkpoint if it has one, then sync to the prompt. */
    DS4_SESSION_REWRITE_REBUILD_NEEDED = 1,
} ds4_session_rewrite_result;

/* Synchronize the live session to a full prompt token prefix.  If the current
 * checkpoint is a prefix, only the suffix is evaluated; otherwise the backend
 * state is refilled from scratch. */
int ds4_session_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
bool ds4_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common);
ds4_session_rewrite_result ds4_session_rewrite_from_common(
        ds4_session *s, const ds4_tokens *prompt, int common,
        char *err, size_t errlen);
int ds4_session_common_prefix(ds4_session *s, const ds4_tokens *prompt);
int ds4_session_argmax(ds4_session *s);
int ds4_session_argmax_excluding(ds4_session *s, int excluded_id);
int ds4_sample_logits(const float *logits, int n_vocab, float temperature,
                      int top_k, float top_p, float min_p, uint64_t *rng);
int ds4_session_sample(ds4_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng);
int ds4_session_top_logprobs(ds4_session *s, ds4_token_score *out, int k);
int ds4_session_token_logprob(ds4_session *s, int token, ds4_token_score *out);
int ds4_session_copy_logits(ds4_session *s, float *out, int cap);
int ds4_session_set_logits(ds4_session *s, const float *logits, int n);
int ds4_session_eval(ds4_session *s, int token, char *err, size_t errlen);

/* 请求批处理: N 个会话各推进一个 token, 共享一次前向的行无关部分(骨干 FFN/MoE/输出头
 * 权重只读一遍)。注意力半层各回自己的图算, KV 结构不变。实测每行成本 1 行 35.9ms /
 * 4 行 18.9 / 8 行 14.9 ⇒ 8 路聚合约 1.96×。要求同引擎、GPU 后端、非分布式。 */
int ds4_session_eval_multi(ds4_session **sessions, const int *tokens, uint32_t n,
                           char *err, size_t errlen);

/* Append N KNOWN tokens in ONE layer-major batch (guided-primer structure
 * injection: the server knows the tokens, no sampling). See ds4.c. */
int ds4_session_eval_span(ds4_session *s, const int *tokens, int n,
                          char *err, size_t errlen);
int ds4_session_eval_speculative_argmax(ds4_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
void ds4_spec_stats_print(void);   /* --spec 投机账(轮数/接受/逐位接受率/draft·verify·恢复 ms), 生成结束时打 stderr */
void ds4_session_invalidate(ds4_session *s);
void ds4_session_rewind(ds4_session *s, int pos);
int ds4_session_pos(ds4_session *s);
int ds4_session_ctx(ds4_session *s);
int ds4_session_prefill_cap(ds4_session *s);
int ds4_engine_routed_quant_bits(ds4_engine *e);
/* 磁盘 KV 兼容键(routed 类型码; 0=不可存)。bits 口径塌格式=跨模型互认, 兼容判定一律用这个。 */
int ds4_engine_routed_kv_key(ds4_engine *e);
const ds4_tokens *ds4_session_tokens(ds4_session *s);
/* Low-level graph slice entry points used by distributed inference.  The
 * transport/session routing logic lives in ds4_distributed.c. */
int ds4_session_layer_slice_reset(ds4_session *s, char *err, size_t errlen);
int ds4_session_eval_layer_slice(ds4_session *s,
                                 const int *tokens,
                                 uint32_t n_tokens,
                                 uint32_t pos0,
                                 uint32_t layer_start,
                                 uint32_t layer_end,
                                 const float *input_hc,
                                 float *output_hc,
                                 bool output_logits,
                                 float *logits,
                                 char *err,
                                 size_t errlen);
int ds4_session_eval_output_head_from_hc(ds4_session *s,
                                         const float *hidden_hc,
                                         uint32_t n_tokens,
                                         float *logits,
                                         char *err,
                                         size_t errlen);
/* docs/archive/mtp.md Phase 1 cross-machine verifier: run a K-token candidate batch through
 * the final-layer worker slice and emit per-row greedy argmax into
 * row_tops[0..n_tokens-1]. Writes layer KV for pos0..pos0+n_tokens-1 without
 * committing the timeline (caller commits accepted prefix + rolls back the rest). */
int ds4_session_verify_batch_argmax(ds4_session *s,
                                    const int *tokens,
                                    uint32_t n_tokens,
                                    uint32_t pos0,
                                    uint32_t layer_start,
                                    uint32_t layer_end,
                                    const float *input_hc,
                                    float *row_logits,
                                    char *err,
                                    size_t errlen);
/* Truncate the layer-slice timeline to new_len after a speculative batch; query
 * the current committed length. */
int ds4_session_layer_slice_rollback(ds4_session *s, uint32_t new_len,
                                     char *err, size_t errlen);
uint32_t ds4_session_layer_slice_len(const ds4_session *s);

/* Disk KV payload helpers.  HTTP/agent code owns the outer file header and
 * persistence policy; the engine owns the DS4-specific serialized graph state. */
/* DSV4 载荷头字段下标(字节序=枚举序; 写读共 6 处曾各用裸下标, 加字段漏改=读侧错位取数
 * 而版本校验照过)。层分片头 DSVL 前 11 字段同布局尾部分叉。改布局: 枚举+_COUNT+VERSION 同改。 */
enum {
    DS4_SPH_MAGIC = 0, DS4_SPH_VERSION, DS4_SPH_CTX, DS4_SPH_PREFILL_CAP,
    DS4_SPH_RAW_CAP, DS4_SPH_RAW_WINDOW, DS4_SPH_COMP_CAP, DS4_SPH_TOKENS,
    DS4_SPH_LAYERS, DS4_SPH_HEAD_DIM, DS4_SPH_IDX_HEAD_DIM,
    DS4_SPH_VOCAB = 11, DS4_SPH_RAW_LIVE = 12, DS4_SPH_COUNT = 13,
    DS4_SLH_LAYER_START = 11, DS4_SLH_LAYER_END = 12, DS4_SLH_RAW_LIVE = 13, DS4_SLH_COUNT = 14
};
#define DS4_SESSION_PAYLOAD_MAGIC UINT32_C(0x34565344) /* "DSV4" */
#define DS4_SESSION_PAYLOAD_VERSION UINT32_C(2)
#define DS4_SESSION_PAYLOAD_U32_FIELDS ((uint32_t)DS4_SPH_COUNT)
#define DS4_SESSION_LAYER_PAYLOAD_MAGIC UINT32_C(0x4c565344) /* "DSVL" */
#define DS4_SESSION_LAYER_PAYLOAD_VERSION UINT32_C(1)
#define DS4_SESSION_LAYER_PAYLOAD_U32_FIELDS ((uint32_t)DS4_SLH_COUNT)

uint64_t ds4_session_payload_bytes(ds4_session *s);
int ds4_session_stage_payload(ds4_session *s, ds4_session_payload_file *out,
                              char *err, size_t errlen);
int ds4_session_write_staged_payload(const ds4_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen);
void ds4_session_payload_file_free(ds4_session_payload_file *payload);
int ds4_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
int ds4_session_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen);
int ds4_session_save_snapshot(ds4_session *s, ds4_session_snapshot *snap, char *err, size_t errlen);
int ds4_session_load_snapshot(ds4_session *s, const ds4_session_snapshot *snap, char *err, size_t errlen);
int ds4_session_fill_synthetic(ds4_session *s, const ds4_tokens *tokens, char *err, size_t errlen);   /* 合成上下文测速仪器(行数就位内容零), 见 core_session_fill.c */
void ds4_session_snapshot_free(ds4_session_snapshot *snap);

uint64_t ds4_session_layer_payload_bytes(ds4_session *s,
                                         uint32_t layer_start,
                                         uint32_t layer_end);
int ds4_session_save_layer_payload(ds4_session *s, FILE *fp,
                                   uint32_t layer_start, uint32_t layer_end,
                                   char *err, size_t errlen);
int ds4_session_load_layer_payload(ds4_session *s, FILE *fp,
                                   uint64_t payload_bytes,
                                   const int *tokens, uint32_t n_tokens,
                                   uint32_t layer_start, uint32_t layer_end,
                                   char *err, size_t errlen);

/* Live Mach phys_footprint (bytes) and the configured --mem-budget-mb budget
 * (bytes, 0 if unset).  Exposed for backends that size caches dynamically
 * against the headroom rather than a fixed cap. */
uint64_t ds4_runtime_phys_footprint_bytes(void); uint64_t ds4_runtime_mem_budget_bytes(void);
uint64_t ds4_runtime_mem_headroom_bytes(void); int ds4_runtime_mem_pressure_level(void);   /* 看门狗红线余量与 macOS 内存压力级别 */

/* ---- 取料入口(2026-08-22: 从 env 迁到 CLI) --------------------------------
 * 捕获/评估的入口过去是 DS4_CAP_DIR / DS4_EVAL_IDS / DS4_EVAL_HDUMP /
 * DS4_EVAL_LOGITS 四个环境变量。env 让"这次跑到底做了什么"不可见, 且漏设即静默换行为
 * (本项目已因此废掉一整轮反修)。改成命令行参数: 发车命令里一眼可见, 进程内全局存取。 */
void ds4_tool_set_cap_dir(const char *p); const char *ds4_tool_cap_dir(void);
void ds4_tool_set_cap_layers(const char *p); const char *ds4_tool_cap_layers(void); /* --cap-layers "lo-hi" */
void ds4_tool_set_eval_ids(const char *p);   const char *ds4_tool_eval_ids(void);
void ds4_tool_set_eval_hdump(const char *p); const char *ds4_tool_eval_hdump(void);
void ds4_tool_set_eval_logits(const char *p); const char *ds4_tool_eval_logits(void);
void ds4_tool_set_eval_no_bos(int v); int ds4_tool_eval_no_bos(void);
void ds4_tool_set_eval_nll(const char *p); const char *ds4_tool_eval_nll(void);
void ds4_tool_set_eval_topk(int k, const char *p); int ds4_tool_eval_topk(void); const char *ds4_tool_eval_topk_out(void);  /* --eval-topk: 后训练靶, 见 core_eval_ids.c */  /* --eval-nll: 逐位 NLL f32[S] 替代全词表 logits, 为什么见 core_eval_ids.c */
void ds4_tool_set_amp_anchor(const char *p, int route_on); const char *ds4_tool_amp_anchor(void); int ds4_tool_amp_anchor_route(void); /* --amp-anchor FILE [--amp-anchor-route] */
void ds4_tool_set_multi_bench(int n); int ds4_tool_multi_bench(void); /* --multi-bench N: N 会话并发批基准仪器(跑完 exit) */
void ds4_tool_set_prefill_chunk(int chunk); int ds4_tool_prefill_chunk(void); /* --prefill-chunk N: prefill 分块上限(0=整段) */
/* --mem-budget-mb N: 进程内存红线; 看门狗 90% abort + L1 装载闸 85% 拒载(不设=护栏不武装)。 */
void        ds4_set_mem_budget_mb(int mb);

#endif
