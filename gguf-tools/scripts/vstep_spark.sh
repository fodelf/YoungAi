#!/bin/bash
# vstep_spark.sh — V 步(端到端重选专家权重的离散码字, core_ptrain_vstep.c, 2026-11-02)的整条链: 料 → 一小时轮 → 四把尺。
#
# 目标(用户 11-02 定): 编程指标不掉或提升 + 细节(知识)还原。两个目标都写进选码门: 每轮的批 = 一份编程流(fit.ids 整条 15,360 位, 教师 = 原件 FP 全 logits 锚)
#   + 若干份实体知识短行(官方 API top-20); 一组码字要全部份都说"该换"才换; 轮末编程判决份(judge.ids, 泛化留出)与知识留出任一不降就整轮回退。
# 用法(spark 仓库根, 模型停着跑: with_model_stopped_spark.sh 包):
#   vstep_spark.sh prep [域…] [agent=目录]                  料: ids 行(各域 fit 流) + 实体短行(按实体切: 训练进 rows.jsonl, 留出实体进 know_hold.jsonl) [+ agent 头行按任务切], 教师表 = 各锚转表(anchor2ptf K=20) + 各短表 cat 起来
#   vstep_spark.sh run <标签> [层=10-19] [轮=12] [预算=2400] [热门=4] [份额=0.0005] [短题数=24] [组=5] [batch=8] [eval_n=64] [留出=ent|agent|row] [尾权τ=0] [前缀篇/轮=4] [起点③目录=空]
#     第 14 参(11-02 深夜) = 起点补丁目录(cfg vq_init): 续训(同层接着选)或跨层叠(起点动 L10-19, 这趟选 L20-29), 落盘的 ckpt 自包含, 直接挂
#   vstep_spark.sh pick <ckpt 根目录> [须≤第0步=0]         选轮: 训练日志里判决份最低的那个 ckpt(第 2 参 1 = 还得不比第 0 步高, 否则空)
#   vstep_spark.sh judge <标签> <ckpt 目录>                 四把尺: 实体长流 / 短流 / 编程 judge 15360 + wt2 512 / 规划位探针
#   vstep_spark.sh agentapi <题单> <抓包目录> <出目录>       (11-03, 不要模型, 只打官方 API) 题单套 dsh 首请求体模板 → 官方第一步重采 → step2 → 第二步重采 → <出目录>/api_ok.jsonl + API_DONE
#   vstep_spark.sh agentrows <出目录>                        (11-03, 停模型窗口里) api_ok → rows --head 2048(部署同款渲染) → 禁词剔 → 配教师表 → rows.jsonl + teacher.ptf(prep agent= 吃的就是这两份)
#   prep 的 agent= 可给逗号分开的多个目录(11-03): 行 / 教师表 cat 起来, 留出仍按任务每 5 个留 1 个
#   vstep_spark.sh apirows <题单 jsonl> <出目录>              (11-03 循环, 不要模型) 官方一问一答(关思考, top-20) → rows.jsonl(训练) + hold.jsonl(留出) + teacher.ptf; prep 用 rows=<出目录> 吃
#   prep 的 ent=0 = 不带固定的实体短行 / 实体留出(循环里知识留出 = 每轮新题的 hold)
# 判读: 训练日志 /tmp/bugmd/vstep_<标签>.log 里 "★V 步轮 N 末" 的本批 / 留出 / 判决份三列, "回退" 行 = 信赖域起作用; 产物 gguf/v41/posttrain/vstep-<标签>/ckpt_vNN(vqpatch_Lnn.bin + base.fnv)。
# 出错会怎样: 锚行数与 ids 不等 anchor2ptf 直接停; 训练器配不上教师表停车(★有题没对上★); 补丁回读不同停车。
set -uo pipefail
ROOT="$HOME/ds4-main"; cd "$ROOT" || exit 1
PY="$HOME/v41env/bin/python"; HF=hf/DeepSeek-V4.1-Flash-1017; TOOLS=speed-bench/bugmd_ids_tools.py
WORK=gguf/go-onebit/evo/vstep; ENT=gguf/go-onebit/evo/entity; JD=gguf/v41judge
mapfile -t PKS < gguf/serve_pick.txt; GG="${PKS[0]#"$ROOT"/}"; ARM="${PKS[1]#"$ROOT"/}"
M(){ echo "[vstep $(date '+%m-%d %H:%M:%S')] $*"; }
CMD="${1:?prep|run|judge}"; shift
case "$CMD" in
prep)
    # prep [流域…=code graphics restore]: 训练流 = 各域 gguf/go-onebit/<域>/fit.ids(各 15,360 位, 教师 = v41judge/teacher_<域>_fit_n15360 锚), 轮流当每轮的第 0 份;
    #   泛化留出 = code/judge.ids(编程判决份, 训练从没见过)。v06 实撞: 只有一条编程流, 每轮同一条, 第 3 轮起全同意的组从 37 万掉到 11 万(容易拿的拿完了) ⇒ 多条轮换。
    #   每条表先过 ptfhit(教师 top-1 命中下一 token ≥ 50%, FP 锚约 70%): 锚与 ids 配错了训练器照样能配上表、教的却是别处的分布, 只有这一关能抓。
    # prep [域…] [agent=目录](11-02 晚): agent=<evo/v002 这种目录> 把官方 API 对齐的 agent 头行(rows.jsonl: 10k 前缀 + 官方思考头 2k 靶, teacher.ptf)并进料,
    #   按任务(首个 <｜User｜> 后的任务句)每 5 个任务留 1 个(第 3 个起)整任务进 agent_hold.jsonl(训练器 eval_kl=, run 第 11 参 agent), 其余进训练 —— 留出任务整条没见过, 量的是决策位的跨任务泛化
    # prep 的 rows=目录,…(11-03 循环): apirows 出的官方一问一答短行(rows.jsonl + hold.jsonl + teacher.ptf), 行进训练、hold 进知识留出;
    #   ent=0 = 不带实体短行与实体留出(循环里每轮料都是新的, 固定的实体留出几轮后就不再降, v16 第 7 轮 / v18 第 2~6 轮全因它回退)
    # hold=<文件>(11-03 晚): 知识留出整份从它来(思考留出 think_hold/rows.jsonl 这种), 给了就不再从 rows= 各目录的 hold.jsonl 拼
    mkdir -p "$WORK"; : > "$WORK/rows.jsonl"; : > "$WORK/streams.ptf"; AGENT=""; DOMS=""; ROWS=""; ENT1=1; HOLDF=""
    for a in "$@"; do case "$a" in agent=*) AGENT="${a#agent=}";; rows=*) ROWS="${a#rows=}";; ent=0) ENT1=0;; hold=*) HOLDF="${a#hold=}";; *) DOMS="$DOMS $a";; esac; done
    DOMS="${DOMS:-code graphics restore}"; ns=0
    for dm in $DOMS; do
        IDS=gguf/go-onebit/$dm/fit.ids; TB=$JD/teacher_${dm}_fit_n15360_$(basename "$HF").bin
        [ -s "$IDS" ] && [ -s "$TB" ] || { echo "★$dm: 流 $IDS 或 FP 锚 $TB 缺★"; exit 1; }
        "$PY" -c "import sys,json; ids=[int(x) for x in open(sys.argv[1]).read().split()]; print(json.dumps({'ids': ids}))" "$IDS" >> "$WORK/rows.jsonl"   # ids 行: 流原样, 不加 BOS(core_ptrain_ids.c)
        "$PY" "$TOOLS" anchor2ptf "$TB" "$IDS" "$WORK/fit_$dm.ptf" 20 || exit 1
        "$PY" "$TOOLS" ptfhit "$WORK/fit_$dm.ptf" || exit 1
        cat "$WORK/fit_$dm.ptf" >> "$WORK/streams.ptf"; ns=$((ns + 1))
    done
    # 知识短行按实体整只切(11-02 v06/v09 实撞: 按行五取一的留出 −5% 一点没迁到没练过的鸟, 降的是背同实体的别种问法): 每类实体按题单序每 5 只留 1 只(第 3 只起),
    #   那只的三种问法全进 know_hold.jsonl(训练器 eval_kl=), 其余进 rows.jsonl 当训练。实体从题单 train_q.jsonl 的 id(类|实体|语言|题号)来, 训练行按题文对回题单, 对不上停。
    : > "$WORK/know_hold.jsonl"
    [ "$ENT1" = 0 ] || "$PY" - "$ENT/train_q.jsonl" "$ENT/train_rows.jsonl" "$WORK/rows.jsonl" "$WORK/know_hold.jsonl" <<'EOF' || exit 1
import sys, json, collections
q = [json.loads(l) for l in open(sys.argv[1])]; rows = [json.loads(l) for l in open(sys.argv[2])]
cls = collections.OrderedDict()
for a in q:
    c, e, _, _ = a["id"].split("|"); cls.setdefault(c, [])
    if e not in cls[c]: cls[c].append(e)
hold = set(e for es in cls.values() for i, e in enumerate(es) if i % 5 == 2)
tr = open(sys.argv[3], "a"); ho = open(sys.argv[4], "w"); nt = nh = 0
for r in rows:
    m = [a for a in q if a["q"] in r["prefix"]]
    if len(m) != 1: sys.exit("★实体行对不上题单(%d 条命中): %s★" % (len(m), r["prefix"][:60]))
    if m[0]["id"].split("|")[1] in hold: ho.write(json.dumps(r, ensure_ascii=False) + "\n"); nh += 1
    else: tr.write(json.dumps(r, ensure_ascii=False) + "\n"); nt += 1
print("知识行: 训练 %d(实体 %d) / 按实体留出 %d(实体 %d: %s)" % (nt, sum(len(v) for v in cls.values()) - len(hold), nh, len(hold), " ".join(sorted(hold))))
EOF
    for rd in ${ROWS//,/ }; do
        [ -s "$rd/rows.jsonl" ] && [ -s "$rd/teacher.ptf" ] || { echo "★短行料 $rd 缺 rows.jsonl / teacher.ptf★"; exit 1; }
        cat "$rd/rows.jsonl" >> "$WORK/rows.jsonl"; [ -n "$HOLDF" ] || cat "$rd/hold.jsonl" >> "$WORK/know_hold.jsonl" 2>/dev/null; cat "$rd/teacher.ptf" >> "$WORK/streams.ptf"
        M "短行料 $rd: 训练 $(wc -l < "$rd/rows.jsonl") 行 / 留出 $(wc -l < "$rd/hold.jsonl" 2>/dev/null || echo 0) 行"
    done
    if [ -n "$HOLDF" ]; then [ -s "$HOLDF" ] && [ -s "$(dirname "$HOLDF")/teacher.ptf" ] || { echo "★hold= $HOLDF 或其同目录 teacher.ptf 缺★"; exit 1; }; cp "$HOLDF" "$WORK/know_hold.jsonl"; cat "$(dirname "$HOLDF")/teacher.ptf" >> "$WORK/streams.ptf"; M "知识留出整份 = $HOLDF($(wc -l < "$HOLDF") 行)"; fi
    [ -s "$WORK/know_hold.jsonl" ] || { echo "★知识留出是空的(ent=0 又没给带 hold 的 rows=)★"; exit 1; }
    if [ -n "$AGENT" ]; then
        : > "$WORK/agent_rows.jsonl"; : > "$WORK/agent_teacher.ptf"
        for ad in ${AGENT//,/ }; do
            [ -s "$ad/rows.jsonl" ] && [ -s "$ad/teacher.ptf" ] || { echo "★agent 料 $ad 缺 rows.jsonl / teacher.ptf★"; exit 1; }
            cat "$ad/rows.jsonl" >> "$WORK/agent_rows.jsonl"; cat "$ad/teacher.ptf" >> "$WORK/agent_teacher.ptf"
        done
        "$PY" - "$WORK/agent_rows.jsonl" "$WORK/rows.jsonl" "$WORK/agent_hold.jsonl" <<'EOF' || exit 1
import sys, json
rows = [json.loads(l) for l in open(sys.argv[1])]
def task(r):
    p = r["prefix"]; i = p.find("<｜User｜>"); t = p[i + 9:] if i >= 0 else p
    j = t.find("Current runtime"); return (t[:j] if j > 0 else t[:80]).strip()
tasks = []
for r in rows:
    if task(r) not in tasks: tasks.append(task(r))
hold = set(t for i, t in enumerate(tasks) if i % 5 == 2)
tr = open(sys.argv[2], "a"); ho = open(sys.argv[3], "w"); nt = nh = 0
for r in rows:
    if task(r) in hold: ho.write(json.dumps(r, ensure_ascii=False) + "\n"); nh += 1
    else: tr.write(json.dumps(r, ensure_ascii=False) + "\n"); nt += 1
print("agent 头行: 训练 %d 行(任务 %d) / 按任务留出 %d 行(任务 %d: %s)" % (nt, len(tasks) - len(hold), nh, len(hold), " | ".join(sorted(hold))[:300]))
EOF
        cat "$WORK/agent_teacher.ptf" >> "$WORK/streams.ptf"
    else : > "$WORK/agent_hold.jsonl"; fi
    JUDGE=gguf/go-onebit/code/judge.ids; TJ=$JD/teacher_code_judge_n15360_$(basename "$HF").bin
    "$PY" -c "import sys,json; ids=[int(x) for x in open(sys.argv[1]).read().split()]; print(json.dumps({'ids': ids}))" "$JUDGE" > "$WORK/eval.jsonl"
    "$PY" "$TOOLS" anchor2ptf "$TJ" "$JUDGE" "$WORK/judge.ptf" 20 || exit 1
    "$PY" "$TOOLS" ptfhit "$WORK/judge.ptf" || exit 1
    if [ "$ENT1" = 0 ]; then cat "$WORK/streams.ptf" "$WORK/judge.ptf" > "$WORK/teacher.ptf"; else cat "$WORK/streams.ptf" "$WORK/judge.ptf" "$ENT/train.ptf" > "$WORK/teacher.ptf"; fi
    M "料 $(wc -l < "$WORK/rows.jsonl") 行(流 $ns: $DOMS + 实体短行 $([ "$ENT1" = 0 ] && echo 0 || wc -l < "$ENT/train_rows.jsonl") + 短行料 ${ROWS:-无}), 知识留出 $(wc -l < "$WORK/know_hold.jsonl") 行, 泛化留出 = judge 流; 教师表 $(du -m "$WORK/teacher.ptf" | cut -f1) MB"
    echo "VSTEP_PREP_DONE";;
agentapi)
    # 题单 → 官方 API 对齐的 agent 头两步(11-03; v002 那批 11-01 是手敲 python 做的模板替换, 这里固化): 模板 = agentvis_1101 的首请求体(dsh 10-26 真发出的:
    #   系统提示 + 25 工具 + 运行时快照), 第一步官方只看目录(思考 200 字 + bash), 规划全在第二步 ⇒ step2 把第一步接上、工具在空 git 目录真跑, 再重采第二步。
    #   resample 对已 ok 的 id 只补缺, 所以两次重采写同一份 api_raw.jsonl; step2 只在还没有 req_003 时做(重跑时第二步记录也在 raw 里, 再 step2 会拿它当第一步)。
    QF="${1:?题单}"; CAP="${2:?抓包目录}"; OUTD="${3:?出目录}"; KEY=gguf-tools/data/posttrain/deepseek_api.key; AA=gguf-tools/scripts/api_agent.py
    TPL=gguf/go-onebit/restore/agent_capture/agentvis_1101/task_001/req_002.json
    [ -s "$KEY" ] && [ -s "$TPL" ] || { echo "★缺 API key $KEY 或模板 $TPL★"; exit 1; }
    mkdir -p "$OUTD"; rm -f "$OUTD/API_DONE"
    [ -s "$CAP/tasks.txt" ] || "$PY" "$AA" tasks --template "$TPL" --tasks "$QF" --out "$CAP" || exit 1
    M "① 官方第一步重采($(wc -l < "$CAP/tasks.txt") 道, 4 路) → $OUTD/api_raw.jsonl"
    "$PY" "$AA" resample --key "$KEY" --captures "$CAP" --out "$OUTD/api_raw.jsonl" --hf "$HF" --jobs 4 --timeout 1800 | tail -2 || exit 1
    if ! ls "$CAP"/task_*/req_003.json >/dev/null 2>&1; then
        M "② step2: 第一步接上 + 工具真跑 → req_003.json"; "$PY" "$AA" step2 --raw "$OUTD/api_raw.jsonl" --captures "$CAP" --out "$CAP" | tail -3 || exit 1
    fi
    M "③ 官方第二步重采(只补 req_003) → $OUTD/api_raw.jsonl"
    "$PY" "$AA" resample --key "$KEY" --captures "$CAP" --out "$OUTD/api_raw.jsonl" --hf "$HF" --jobs 4 --timeout 1800 | tail -2 || exit 1
    "$PY" -c "import json,sys; [print(l, end='') for l in open(sys.argv[1]) if json.loads(l).get('ok')]" "$OUTD/api_raw.jsonl" > "$OUTD/api_ok.jsonl"
    M "ok $(wc -l < "$OUTD/api_ok.jsonl") 轮 → $OUTD/api_ok.jsonl"; date > "$OUTD/API_DONE"
    echo "VSTEP_AGENTAPI_DONE";;
apirows)
    # 题单 → 官方一问一答短行(11-03 循环; 照 entity_probe_spark.sh prep 的四步, 不要模型): collect(关思考 = 部署默认态, 带 top-20, ≤1024 位) → ok →
    #   chunks --head-prefix(题头只当上下文) → 禁词剔 → 按题每 5 行留 1 行进 hold.jsonl(知识留出, 没见过的题) → simids / ptf(训练行 + 留出行都要教师表)
    QJ="${1:?题单 jsonl}"; OUTD="${2:?出目录}"; KEY=gguf-tools/data/posttrain/deepseek_api.key; PD=gguf-tools/data/posttrain; APT=gguf-tools/scripts/api_teacher.py; TTC=gguf-tools/scripts/think_trace_collect.py
    [ -s "$QJ" ] && [ -s "$KEY" ] || { echo "★题单 $QJ 或 key 缺★"; exit 1; }; mkdir -p "$OUTD"; rm -f "$OUTD/ROWS_DONE"
    # 答案要整条装进训练器一窗(maxlen 1024, 题头 + 答案; 装不下的在 V 步里会被当"流"抢编程守门份的位置): 上限 1536 让它写完, 再只留 ≤ 900 位的答案;
    #   第 1 轮实撞: 上限 1024 时 55 题 23 条撞上限作废(代码 / 数据题答案 2~4k 字), 出题时另加"解答 600 字内"的方向(vstep_loop_spark.sh --brief)
    "$PY" "$APT" collect --key "$KEY" --questions "$QJ" --out "$OUTD/raw.jsonl" --hf "$HF" --no-think --max-tokens 1536 --jobs 8 --timeout 600 | tail -1 || exit 1
    "$PY" - "$OUTD/raw.jsonl" "$OUTD/ok.jsonl" <<'EOF'
import json, sys
n = long = bad = 0
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for l in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(l)
        if not r.get("ok"): bad += 1; continue
        if len((r.get("lp") or {}).get("content") or []) > 900: long += 1; continue
        f.write(l); n += 1
print(f"答案筛: ok {n} / 撞上限或出错 {bad} / 太长(>900 位)丢 {long}")
EOF
    "$PY" "$TTC" chunks --hf "$HF" --raw "$OUTD/ok.jsonl" --out "$OUTD/rows.all" --max-tok 1024 --max-chunks 1 --head-prefix | tail -1 || exit 1
    BANRE=$(grep -v '^#' "$PD/evo_ban.txt" | grep -v '^[[:space:]]*$' | paste -sd'|' -); [ -n "$BANRE" ] || { echo "★禁词表空★"; exit 1; }
    grep -v -i -E "$BANRE" "$OUTD/rows.all" > "$OUTD/rows.ban"
    "$PY" "$APT" simids --hf "$HF" --rows "$OUTD/rows.ban" --out "$OUTD/rows.ban.seqs" >/dev/null || exit 1
    "$PY" "$APT" ptf --ids "$OUTD/rows.ban.seqs" --raw "$OUTD/ok.jsonl" --hf "$HF" --out "$OUTD/teacher.ptf" --covered "$OUTD/rows.ban.covered" --topk 20 | tail -1 || exit 1
    awk 'NR==FNR{c[$0]=1; next} ($0 in c){print FNR}' "$OUTD/rows.ban.covered" "$OUTD/rows.ban.seqs" > "$OUTD/keep.txt"
    awk 'NR==FNR{k[$1]=1; next} (FNR in k)' "$OUTD/keep.txt" "$OUTD/rows.ban" > "$OUTD/rows.kept"
    awk 'NR % 5 == 3' "$OUTD/rows.kept" > "$OUTD/hold.jsonl"; awk 'NR % 5 != 3' "$OUTD/rows.kept" > "$OUTD/rows.jsonl"
    M "短行: 题 $(wc -l < "$QJ") / ok $(wc -l < "$OUTD/ok.jsonl") / 禁词剔 $(( $(wc -l < "$OUTD/rows.all") - $(wc -l < "$OUTD/rows.ban") )) / 配不上表剔 $(( $(wc -l < "$OUTD/rows.ban") - $(wc -l < "$OUTD/rows.kept") )) → 训练 $(wc -l < "$OUTD/rows.jsonl") 行 + 留出 $(wc -l < "$OUTD/hold.jsonl") 行, 教师表 $(du -m "$OUTD/teacher.ptf" | cut -f1) MB"
    [ -s "$OUTD/rows.jsonl" ] && [ -s "$OUTD/hold.jsonl" ] || { echo "★短行或留出是空的★"; exit 1; }
    date > "$OUTD/ROWS_DONE"; echo "VSTEP_APIROWS_DONE";;
rawrows)
    # 种子 → 官方裸续写代码文档(11-03 循环第 2 轮起): 守门的编程流(三条 FP 锚的 fit 流)在 v11/v16 两小时里"容易拿的"已拿完, 之后四趟四尺 KLD 全在 ±0.2% 噪声带;
    #   要再有斜率, 流本身得换新 ⇒ 每轮官方按语言出几个源文件开头(api_round.py seeds), beta/completions 裸续写 ≤ 6144 位带 top-20(写到上限停也是完整料, 不补 EOS),
    #   行 = {prefix: 开头, text: 续写, eos: false}, 长过一窗 ⇒ 训练器当前缀文档份(每步 vq_docs 篇), 与 FP 流份一起当编程守门份。
    SJ="${1:?种子 jsonl}"; OUTD="${2:?出目录}"; KEY=gguf-tools/data/posttrain/deepseek_api.key; PD=gguf-tools/data/posttrain; APT=gguf-tools/scripts/api_teacher.py
    [ -s "$SJ" ] && [ -s "$KEY" ] || { echo "★种子 $SJ 或 key 缺★"; exit 1; }; mkdir -p "$OUTD"; rm -f "$OUTD/ROWS_DONE"
    "$PY" "$APT" collect --key "$KEY" --questions "$SJ" --out "$OUTD/raw.jsonl" --hf "$HF" --max-tokens 6144 --jobs 4 --timeout 900 --raw | tail -1 || exit 1
    "$PY" -c "import json,sys
n=0
with open(sys.argv[2],'w') as f:
    for l in open(sys.argv[1]):
        r=json.loads(l)
        if r.get('ok') and r.get('lp') and len((r['lp'].get('content') or []))>=600: f.write(json.dumps({'prefix': r['q'], 'text': r['content'], 'eos': False}, ensure_ascii=False)+'\n'); n+=1
print('裸续写 ≥600 位的文档', n)" "$OUTD/raw.jsonl" "$OUTD/rows.all" || exit 1   # 门槛 1500→600(11-03 夜): 四轮实测续写长度 34~6144, 半数不到 1500 ⇒ 每轮只剩 0~1 篇; 固定的三条 FP 流第二遍起就背(思考留出 +2.2%), 新鲜的官方 top-20 代码才是能一直吃的料
    BANRE=$(grep -v '^#' "$PD/evo_ban.txt" | grep -v '^[[:space:]]*$' | paste -sd'|' -); [ -n "$BANRE" ] || { echo "★禁词表空★"; exit 1; }
    grep -v -i -E "$BANRE" "$OUTD/rows.all" > "$OUTD/rows.ban"
    "$PY" "$APT" simids --hf "$HF" --rows "$OUTD/rows.ban" --out "$OUTD/rows.ban.seqs" >/dev/null || exit 1
    "$PY" "$APT" ptf --ids "$OUTD/rows.ban.seqs" --raw "$OUTD/raw.jsonl" --hf "$HF" --out "$OUTD/teacher.ptf" --covered "$OUTD/rows.ban.covered" --topk 20 | tail -1 || exit 1
    awk 'NR==FNR{c[$0]=1; next} ($0 in c){print FNR}' "$OUTD/rows.ban.covered" "$OUTD/rows.ban.seqs" > "$OUTD/keep.txt"
    awk 'NR==FNR{k[$1]=1; next} (FNR in k)' "$OUTD/keep.txt" "$OUTD/rows.ban" > "$OUTD/rows.jsonl"; : > "$OUTD/hold.jsonl"
    M "裸续写流: 种子 $(wc -l < "$SJ") / 文档 $(wc -l < "$OUTD/rows.all") / 禁词剔 $(( $(wc -l < "$OUTD/rows.all") - $(wc -l < "$OUTD/rows.ban") )) / 配不上表剔 $(( $(wc -l < "$OUTD/rows.ban") - $(wc -l < "$OUTD/rows.jsonl") )) → $(wc -l < "$OUTD/rows.jsonl") 篇, 教师表 $(du -m "$OUTD/teacher.ptf" | cut -f1) MB"
    [ -s "$OUTD/rows.jsonl" ] || { echo "★裸续写流是空的★"; exit 1; }
    date > "$OUTD/ROWS_DONE"; echo "VSTEP_RAWROWS_DONE";;
thinkhold)
    # 思考模式留出尺的料(11-03 晚, 用户: 目标 = unsloth 九项, 编程门锁不住思考): 官方现出 6 族 × N 道题(与历史题集去重 + 禁词 + 泄题关; 永不进训练料)
    #   → 官方【开思考】整条轨迹带 top-20(≤ 16384 位) → 一条轨迹一行(题头只当上下文, 靶 = 思考</think>正文 + EOS) → 教师表。
    #   拿它当训练器 eval_kl= 的留出: 第 0 步就报 全位 KL + 决策位(靶是 EOS / </think> 的位) KL —— 九项跑的就是这个 regime(思考模式, 万位长轨迹)。
    # 第 3 参 = 题 id 前缀(缺省 thold = 留出; 训练料用别的前缀如 ttrain, 产物形态一样: rows.jsonl + teacher.ptf, prep 用 rows= 吃)
    OUTD="${1:?出目录}"; NQ="${2:-4}"; QP="${3:-thold}"; KEY=gguf-tools/data/posttrain/deepseek_api.key; PD=gguf-tools/data/posttrain; APT=gguf-tools/scripts/api_teacher.py; TTC=gguf-tools/scripts/think_trace_collect.py
    mkdir -p "$OUTD"; rm -f "$OUTD/ROWS_DONE"
    if [ ! -s "$OUTD/q.jsonl" ]; then
        # 去重集要带 think_hold 与历轮 r*/think 的题(11-05): 训练轨迹题撞上留出题 = 留出泄露, 第 0 步就看不出真水平
        SEEN=("$PD"/mix_q_*.txt "$PD"/hold_q_*.txt); for f in gguf/go-onebit/evo/[rfadovt][0-9]*/q.jsonl gguf/go-onebit/evo/think_hold/q.jsonl gguf/go-onebit/evo/vloop/r*/q.jsonl gguf/go-onebit/evo/vloop/r*/agent_q.jsonl gguf/go-onebit/evo/vloop/r*/think*/q.jsonl; do [ -s "$f" ] && [ "$f" != "$OUTD/q.jsonl" ] && SEEN+=("$f"); done
        mapfile -t BAN < <(grep -v '^#' "$PD/evo_ban.txt" | grep -v '^[[:space:]]*$')
        QT="${4:-}"   # 第 4 参(11-05 夜, 缺口探索器 gap_scan.py next): 各族题数 "code=20,math=4,…", 族名同 api_round FAMILIES; 空 = 6 族各 NQ(老口径)
        if [ -n "$QT" ]; then
            : > "$OUTD/q.raw.jsonl"
            for kv in ${QT//,/ }; do f="${kv%%=*}"; k="${kv#*=}"; [ "${k:-0}" -gt 0 ] 2>/dev/null || continue
                # svgchar 的轨迹 16384 位内几乎不收口(60 轮: 9 道全剔, 曝光恒 0) ⇒ 出题时钉住体量, 让它收得了口
                BR=""; [ "$f" = svgchar ] && BR="成品要小而简单: 单个 SVG 不超过 60 个元素, 不要动画和交互脚本, 整段回答(含思考)控制在 5000 字以内"
                "$PY" gguf-tools/scripts/api_round.py questions --key "$KEY" --round 0 --prefix "$QP" --families "$f" --n "$k" --out "$OUTD/q.$f.jsonl" --seen "${SEEN[@]}" --ban "${BAN[@]}" ${BR:+--brief "$BR"} | tail -1 || exit 1
                cat "$OUTD/q.$f.jsonl" >> "$OUTD/q.raw.jsonl"
            done
        else
            "$PY" gguf-tools/scripts/api_round.py questions --key "$KEY" --round 0 --prefix "$QP" --families code,math,data,writing,svgchar,general --n "$NQ" --out "$OUTD/q.raw.jsonl" --seen "${SEEN[@]}" --ban "${BAN[@]}" | tail -1 || exit 1
        fi
        "$PY" gguf-tools/scripts/api_round.py leakcheck --q "$OUTD/q.raw.jsonl" --out "$OUTD/q.jsonl" --log "$OUTD/leak.jsonl" | tail -1 || exit 1
    fi
    M "官方开思考作答 $(wc -l < "$OUTD/q.jsonl") 道(≤ 16384 位, 8 路) → $OUTD/raw.jsonl"
    "$PY" "$APT" collect --key "$KEY" --questions "$OUTD/q.jsonl" --out "$OUTD/raw.jsonl" --hf "$HF" --max-tokens 16384 --jobs 8 --timeout 2400 | tail -1 || exit 1
    "$PY" -c "import json,sys; [sys.stdout.write(l) for l in open(sys.argv[1]) if json.loads(l).get('ok')]" "$OUTD/raw.jsonl" > "$OUTD/ok.jsonl"
    "$PY" "$TTC" chunks --hf "$HF" --raw "$OUTD/ok.jsonl" --out "$OUTD/rows.all" --max-tok 1000000 --max-chunks 1 --head-prefix | tail -1 || exit 1
    BANRE=$(grep -v '^#' "$PD/evo_ban.txt" | grep -v '^[[:space:]]*$' | paste -sd'|' -); grep -v -i -E "$BANRE" "$OUTD/rows.all" > "$OUTD/rows.ban"
    "$PY" "$APT" simids --hf "$HF" --rows "$OUTD/rows.ban" --out "$OUTD/rows.ban.seqs" >/dev/null || exit 1
    "$PY" "$APT" ptf --ids "$OUTD/rows.ban.seqs" --raw "$OUTD/ok.jsonl" --hf "$HF" --out "$OUTD/teacher.ptf" --covered "$OUTD/rows.ban.covered" --topk 20 | tail -1 || exit 1
    awk 'NR==FNR{c[$0]=1; next} ($0 in c){print FNR}' "$OUTD/rows.ban.covered" "$OUTD/rows.ban.seqs" > "$OUTD/keep.txt"
    awk 'NR==FNR{k[$1]=1; next} (FNR in k)' "$OUTD/keep.txt" "$OUTD/rows.ban" > "$OUTD/rows.jsonl"
    M "思考留出: 题 $(wc -l < "$OUTD/q.jsonl") / 收口 ok $(wc -l < "$OUTD/ok.jsonl") / 行 $(wc -l < "$OUTD/rows.jsonl")(禁词剔 $(( $(wc -l < "$OUTD/rows.all") - $(wc -l < "$OUTD/rows.ban") )), 配不上剔 $(( $(wc -l < "$OUTD/rows.ban") - $(wc -l < "$OUTD/rows.jsonl") ))), 教师表 $(du -m "$OUTD/teacher.ptf" | cut -f1) MB"
    [ -s "$OUTD/rows.jsonl" ] || { echo "★思考留出是空的★"; exit 1; }
    date > "$OUTD/ROWS_DONE"; echo "VSTEP_THINKHOLD_DONE";;
thinkeval)
    # 思考模式留出尺(停模型窗口里): 训练器 epochs=0 只做第 0 步评估 —— 报 留出全位 KL / 决策位(EOS, </think>) KL / 编程判决份; ③ 给了就按 vq_init 起点态量(候选 ckpt 的读数)
    HD="${1:?思考留出目录}"; TAG="${2:?标签}"; PT="${3:-}"
    # data= 随便给上次 prep 的训练料(训练器拒绝 data 与 eval 同一份; epochs=0 一步不训, 它只是占位), 教师表 = 思考留出 + 上次 prep 的整份(含 judge)
    [ -s "$HD/rows.jsonl" ] && [ -s "$HD/teacher.ptf" ] && [ -s "$WORK/rows.jsonl" ] && [ -s "$WORK/eval.jsonl" ] && [ -s "$WORK/teacher.ptf" ] || { echo "★要先 thinkhold 和 prep(rows / eval.jsonl / teacher.ptf)★"; exit 1; }
    cat "$HD/teacher.ptf" "$WORK/teacher.ptf" > "$WORK/thinkeval_$TAG.ptf"
    {   echo "# vstep_spark.sh thinkeval $TAG: 只评估不训(epochs=0); 留出 = 思考轨迹 $HD, 判决份 = judge 流"
        echo "data=$WORK/rows.jsonl"; echo "eval=$WORK/eval.jsonl"; echo "eval_kl=$HD/rows.jsonl"; echo "out=gguf/v41/posttrain/thinkeval-$TAG"; echo "teacher=fp:$WORK/thinkeval_$TAG.ptf"; echo "lr=0"
        printf '%s\n' layers=10-39 rank=64 epochs=0 batch=8 topk=20 maxlen=1024 expand=0 ctxlen=65536 doc_tail=0 eval_n=64 budget_s=60
        printf '%s\n' vq_layers=10-19 vq_hot=4 vq_knn=16 vq_group=5 vq_bs=24 vq_check=0 vq_frac=0.0005 vq_tail=0 vq_docs=4
        # ③ 两种形态: V 步索引补丁(vqpatch_L*.bin → vq_init 起点态) / 低秩 ③(amp_L*.bin → init= 当可训秩的起点, lr=0 不动; 10-22 的 FP 蒸馏 ③ 是这种)
        #   一个目录两种都有(11-03 晚 pt01 的放大器 + v17 的补丁拼成一个目录量叠加态)就两行都给 —— 引擎 --posttrain 装载本来就是同一目录两种都读(core_v41_amp.c pc_load)
        if [ -n "$PT" ]; then both=0
            ls "$PT"/vqpatch_L*.bin >/dev/null 2>&1 && { echo "vq_init=$PT"; both=1; }
            ls "$PT"/amp_L*.bin >/dev/null 2>&1 && { echo "init=$PT"; both=1; }
            [ "$both" = 1 ] || { echo "★③ $PT 既没有 vqpatch 也没有 amp★" >&2; exit 1; }; fi
    } > "$WORK/thinkeval_$TAG.cfg"
    ./ds4 --cuda -m "$GG" --zchain "$ARM" --mem-budget-mb 110000 --no-dspark --ptrain "$WORK/thinkeval_$TAG.cfg" > "/tmp/bugmd/thinkeval_$TAG.log" 2>&1; rc=$?
    grep -aE "第 0 步|起点 = |★" "/tmp/bugmd/thinkeval_$TAG.log" | cut -c1-220 | tail -8
    echo "VSTEP_THINKEVAL_DONE rc=$rc";;
genprobe)
    # 真生成探针(11-03 晚): 把候选 ③ 挂到线上(serve_pick --posttrain 两行换成候选, 原件备份 serve_pick.genbak), 对着服务让学生开思考自由生成, 跑完【一定】按备份装回。
    #   为什么: 决策位 KL 是 teacher-forced 的尺, −12% 要在真生成里兑现(上限内收口的题数)才值得挂; 上限 16384 与 thinkhold 的 freegen_v17 同口径。
    #   genprobe <③目录> <题文件 q.jsonl> <标签> [上限=16384] [路数=3] [只跑这些 id, 逗号分隔]   → $HD 同目录 freegen_<标签>.jsonl
    PT="${1:?③ 目录}"; QF="${2:?题文件}"; TAG="${3:?标签}"; MAXT="${4:-16384}"; JOBS="${5:-3}"; ONLY="${6:-}"
    [ -d "$PT" ] && [ -s "$QF" ] || { echo "★③ $PT 或题文件 $QF 缺★"; exit 1; }
    OUTF="$(dirname "$QF")/freegen_$TAG.jsonl"; Q="$QF"
    if [ -n "$ONLY" ]; then Q="$WORK/genprobe_$TAG.q.jsonl"; "$PY" -c "
import sys, json; ids=set(sys.argv[2].split(','))
with open(sys.argv[3],'w') as o:
    for l in open(sys.argv[1]):
        if json.loads(l).get('id') in ids: o.write(l)" "$QF" "$ONLY" "$Q"; fi
    M "genprobe $TAG: 题 $(grep -c . "$Q") 道, 上限 $MAXT, $JOBS 路, ③ $PT"
    unmount_gen(){ cd "$HOME/ds4-main"; if [ -s gguf/serve_pick.genbak ]; then mv gguf/serve_pick.genbak gguf/serve_pick.txt; fi; M "卸 ③ 装回 $(wc -l < gguf/serve_pick.txt) 行 serve_pick"; bash gguf-tools/scripts/with_model_stopped_spark.sh true 2>&1 | tail -1; }
    trap 'unmount_gen; M "GENPROBE_EXIT"' EXIT
    cp gguf/serve_pick.txt gguf/serve_pick.genbak
    awk 'skip{skip=0;next} $0=="--posttrain"{skip=1;next} {print}' gguf/serve_pick.genbak > gguf/serve_pick.txt; printf -- '--posttrain\n%s\n' "$HOME/ds4-main/$PT" >> gguf/serve_pick.txt
    bash gguf-tools/scripts/with_model_stopped_spark.sh true 2>&1 | tail -1
    for i in $(seq 40); do s=$(curl -s --noproxy '*' -m 5 http://127.0.0.1:8001/metrics | grep -o '"state":"idle"'); [ -n "$s" ] && break; sleep 15; done
    [ -n "${s:-}" ] || { M "★模型没就绪★"; exit 1; }
    tr '\0' ' ' < /proc/$(pgrep -f 'ds4-serve[r]' | head -1)/cmdline | grep -o -- '--posttrain [^ ]*'
    "$PY" gguf-tools/scripts/think_freegen_probe.py --questions "$Q" --n 0 --jobs "$JOBS" --max-tokens "$MAXT" --timeout 1500 --out "$OUTF" 2>&1 | tail -3
    "$PY" -c "
import sys, json
for l in open(sys.argv[1]):
    d=json.loads(l); print('  %-18s %-6s 完成 %5d 位  %6.0f s  思考 %6d 字 正文 %5d 字' % (d['id'], '收口' if d.get('closed') else '到上限', d['usage']['completion_tokens'], d['secs'], len(d.get('reasoning') or ''), len(d.get('content') or '')))" "$OUTF"
    echo "VSTEP_GENPROBE_DONE";;
pttrain)
    # 低秩 ③ 一轮(11-03 晚, 用户"跑"): 叠在 ② 上向官方开思考整条轨迹蒸馏(训练器接力整条, 不截 1024 窗 —— 10-22 FP 蒸馏 ③ 决策位真动过, 长轨迹没修好是因为只训 ≤1024 位窗),
    #   留出整份 = 思考留出(eval_kl), 判决份 = judge 流; 产物 gguf/v41/posttrain/pt-<标签>/ckpt_eNN(amp_L*.bin, 独立文件, 挂 = serve_pick --posttrain)。
    #   pttrain <标签> <料目录,…(rows.jsonl + teacher.ptf)> <留出目录> [预算秒=1500] [lr=2e-5] [层=0-39] [起点 ③(amp ckpt, 续训; 11-03 夜循环接力用)]
    TAG="${1:?标签}"; DIRS="${2:?料目录}"; HD="${3:?留出目录}"; BUDGET="${4:-1500}"; LR="${5:-2e-5}"; LAY="${6:-0-39}"; INIT="${7:-}"; EPOCHS="${8:-3}"; RANK="${9:-64}"; MARGIN="${10:-0}"; MGAP="${11:-1.0}"; OUT=gguf/v41/posttrain/pt-$TAG   # 第 8 参 遍数(续训轮 1 遍, 见 vstep_loop pt 分支); 第 10/11 参 边际项 λ / δ 上限 nat(11-05, cfg margin / margin_gap; λ 0 关)
    [ -z "$INIT" ] || ls "$INIT"/amp_L*.bin >/dev/null 2>&1 || { echo "★起点 ③ $INIT 没有 amp_L*.bin★"; exit 1; }
    [ -s "$HD/rows.jsonl" ] && [ -s "$HD/teacher.ptf" ] && [ -s "$WORK/eval.jsonl" ] && [ -s "$WORK/judge.ptf" ] || { echo "★留出 $HD 或 prep 的 eval.jsonl / judge.ptf 缺★"; exit 1; }
    : > "$WORK/pt_$TAG.jsonl"; cat "$HD/teacher.ptf" "$WORK/judge.ptf" > "$WORK/pt_$TAG.ptf"
    for dd in ${DIRS//,/ }; do [ -s "$dd/rows.jsonl" ] && [ -s "$dd/teacher.ptf" ] || { echo "★料 $dd 缺 rows.jsonl / teacher.ptf★"; exit 1; }; cat "$dd/rows.jsonl" >> "$WORK/pt_$TAG.jsonl"; cat "$dd/teacher.ptf" >> "$WORK/pt_$TAG.ptf"; done
    mkdir -p "$OUT"
    {   echo "# vstep_spark.sh pttrain $TAG: 低秩 ③ 叠在 ② $(basename "$ARM") 上, 料 = $DIRS(整条接力), 留出 = $HD, 判决份 = judge 流; 预算 $BUDGET s"
        echo "data=$WORK/pt_$TAG.jsonl"; echo "eval=$WORK/eval.jsonl"; echo "eval_kl=$HD/rows.jsonl"; echo "out=$OUT"; echo "teacher=fp:$WORK/pt_$TAG.ptf"; echo "lr=$LR"
        printf '%s\n' "layers=$LAY" "rank=$RANK" "epochs=$EPOCHS" batch=4 topk=20 maxlen=1024 expand=0 ctxlen=65536 doc_tail=0 eval_n=64 "budget_s=$BUDGET" "margin=$MARGIN" "margin_gap=$MGAP"
        [ -z "$INIT" ] || echo "init=$INIT"
    } > "$WORK/pt_$TAG.cfg"
    M "低秩 ③ $TAG: 料 $(wc -l < "$WORK/pt_$TAG.jsonl") 行, 教师表 $(du -m "$WORK/pt_$TAG.ptf" | cut -f1) MB, 留出 $(wc -l < "$HD/rows.jsonl") 行, lr $LR, 秩 $RANK, 边际 $MARGIN/δ$MGAP, 层 $LAY, 预算 $BUDGET s, 起点 ${INIT:-裸 ②} → $OUT"
    ./ds4 --cuda -m "$GG" --zchain "$ARM" --mem-budget-mb 110000 --no-dspark --ptrain "$WORK/pt_$TAG.cfg" > "/tmp/bugmd/pt_$TAG.log" 2>&1; rc=$?
    grep -aE "第 0 步|轮 [0-9]+ 末|留出|决策位|budget|★" "/tmp/bugmd/pt_$TAG.log" | grep -av "^\[v41\]" | cut -c1-230 | tail -12
    CK=$(ls -d "$OUT"/ckpt_e?? 2>/dev/null | tail -1); echo "PTTRAIN_DONE rc=$rc ckpt=${CK:-无}";;
agentrows)
    # api_ok → 训练行 + 教师表(11-03; 照 restore_B_api_round_spark.sh ② 的 --agent 分支 + ④ 剔禁词 / match_api): 渲染要开引擎读 GGUF ⇒ 停模型窗口里跑;
    #   靶 = 官方思考前 2048 位(不接 </think> 不补 EOS), 禁词整行剔, 教师表按截过的原料(api_head.jsonl)配, 配不上的行剔。
    OUTD="${1:?出目录}"; PD=gguf-tools/data/posttrain; APT=gguf-tools/scripts/api_teacher.py
    [ -s "$OUTD/api_ok.jsonl" ] || { echo "★$OUTD 没有 api_ok.jsonl(先 agentapi)★"; exit 1; }
    "$PY" gguf-tools/scripts/api_agent.py rows --raw "$OUTD/api_ok.jsonl" --out "$OUTD/rows.all" --gguf "$GG" --head 2048 --hf "$HF" --head-raw "$OUTD/api_head.jsonl" | grep -E "^head:|^rows:|★" || exit 1
    BANRE=$(grep -v '^#' "$PD/evo_ban.txt" | grep -v '^$' | paste -sd'|'); [ -n "$BANRE" ] || { echo "★禁词表空★"; exit 1; }
    grep -v -i -E "$BANRE" "$OUTD/rows.all" > "$OUTD/rows.ban"
    "$PY" "$APT" simids --hf "$HF" --rows "$OUTD/rows.ban" --out "$OUTD/rows.ban.seqs" >/dev/null || exit 1
    "$PY" "$APT" ptf --ids "$OUTD/rows.ban.seqs" --raw "$OUTD/api_head.jsonl" --hf "$HF" --out "$OUTD/rows.ban.ptf" --covered "$OUTD/rows.ban.covered" --topk 20 | tail -2 || exit 1
    awk 'NR==FNR{c[$0]=1; next} ($0 in c){print FNR}' "$OUTD/rows.ban.covered" "$OUTD/rows.ban.seqs" > "$OUTD/keep.txt"
    awk 'NR==FNR{k[$1]=1; next} (FNR in k)' "$OUTD/keep.txt" "$OUTD/rows.ban" > "$OUTD/rows.jsonl"
    mv "$OUTD/rows.ban.ptf" "$OUTD/teacher.ptf" || exit 1
    M "agent 行 $(wc -l < "$OUTD/rows.jsonl")(渲染 $(wc -l < "$OUTD/rows.all"), 禁词剔 $(( $(wc -l < "$OUTD/rows.all") - $(wc -l < "$OUTD/rows.ban") )), 配不上表剔 $(( $(wc -l < "$OUTD/rows.ban") - $(wc -l < "$OUTD/rows.jsonl") ))) → $OUTD/rows.jsonl + teacher.ptf $(du -m "$OUTD/teacher.ptf" | cut -f1) MB"
    [ -s "$OUTD/rows.jsonl" ] || { echo "★agent 行是空的★"; exit 1; }
    echo "VSTEP_AGENTROWS_DONE";;
run)
    # 第 10 参 = eval_n(留出按篇等间隔抽几段; 知识短行一行一段 ⇒ 就是留出题数上限, v06 16 题的抖动 ±0.005 误触过两次回退 ⇒ 缺省 64 = 短行留出全评)
    # 第 11 参 = 知识留出怎么切: ent(缺省, 11-02 起) = prep 切好的按实体留出 know_hold.jsonl(eval_kl=); row = 老路按行五取一(data_eval=1, v06~v10 的口径, 只作对照)
    # 第 12 参 = 尾权 τ(11-02 晚, cfg vq_tail): 选码趟按行 w = min(16, max(1, KL/τ)), 0 = 关(v06~v11 口径)。天花板诊断: c5f2 177 个尾位里 L10-19 换原件只修 12 个, L20-29 修 39 个 ⇒ 层也换 20-29
    # 第 13 参 = 每轮前缀文档几篇(cfg vq_docs, 11-02 晚): agent 头行一篇只 1~3 段, 单篇一份选不出码字
    TAG="${1:?标签}"; VL="${2:-10-19}"; EP="${3:-12}"; BUDGET="${4:-2400}"; HOT="${5:-4}"; FRAC="${6:-0.0005}"; BS="${7:-24}"; GRP="${8:-5}"; BATCH="${9:-8}"; EVN="${10:-64}"; KH="${11:-ent}"; TAIL="${12:-0}"; NDOC="${13:-4}"; INIT="${14:-}"
    OUT=gguf/v41/posttrain/vstep-$TAG; mkdir -p "$OUT"; LO="${VL%%-*}"
    [ -s "$WORK/teacher.ptf" ] || { echo "★先 prep★"; exit 1; }
    [ -z "$INIT" ] || [ -s "$INIT/base.fnv" ] || { echo "★起点 $INIT 不是 V 步 ckpt(没有 base.fnv)★"; exit 1; }
    case "$KH" in ent) [ -s "$WORK/know_hold.jsonl" ] || { echo "★按实体留出要先 prep(know_hold.jsonl)★"; exit 1; }; HOLDL="eval_kl=$WORK/know_hold.jsonl";;
                 agent) [ -s "$WORK/agent_hold.jsonl" ] || { echo "★agent 留出要先 prep agent=目录★"; exit 1; }; HOLDL="eval_kl=$WORK/agent_hold.jsonl";;   # 留出 = 没见过的 agent 任务的官方思考头
                 row) HOLDL="data_eval=1";; *) echo "留出方式只认 ent|agent|row"; exit 2;; esac
    # 起点带低秩 ③(11-05 夜, 在 vl047 的 ③ 之上选码): 放大器 init= 装进前向但 lr=0 不动, 层段开满 0-39 才与部署态同(只开 $LO-39 会少装 L0-9 的放大器, 选出来的码对的是另一个态);
    #   产物仍只有补丁(ckpt_vNN 没有 amp_L*.bin), 挂 / 判要与起点的放大器拼一个目录 —— 循环脚本 think 分支拼
    AMPI=""; LRV=2e-5; LAYS="$LO-39"
    if [ -n "$INIT" ] && ls "$INIT"/amp_L*.bin >/dev/null 2>&1; then AMPI="init=$INIT"; LRV=0; LAYS=0-39; fi
    {   echo "# vstep_spark.sh run $TAG: V 步 vq_layers=$VL, 料 = 编程流(fit, FP 锚, 轮换) + 实体短行(API top-20), 泛化留出 = judge 流, 知识留出 = $KH; ② $(basename "$ARM") 挂着不动, 产物 = 索引补丁"
        echo "data=$WORK/rows.jsonl"; echo "eval=$WORK/eval.jsonl"; echo "out=$OUT"; echo "teacher=fp:$WORK/teacher.ptf"; echo "lr=$LRV"
        printf '%s\n' "layers=$LAYS" rank=64 "epochs=$EP" "batch=$BATCH" topk=20 maxlen=1024 expand=0 ctxlen=65536 doc_tail=0 "eval_n=$EVN" "$HOLDL" "budget_s=$BUDGET"
        printf '%s\n' "vq_layers=$VL" "vq_hot=$HOT" vq_knn=16 "vq_group=$GRP" "vq_bs=$BS" vq_check=1 "vq_frac=$FRAC" "vq_tail=$TAIL" "vq_docs=$NDOC"
        [ -z "$INIT" ] || echo "vq_init=$INIT"
        [ -z "$AMPI" ] || echo "$AMPI"
    } > "$WORK/run_$TAG.cfg"
    M "V 步: $WORK/run_$TAG.cfg(层 $VL, ≤$EP 轮, 预算 $BUDGET s, 热门 $HOT, 份额 $FRAC, 短题 $BS/轮 分 $((BS / BATCH)) 份 + 流 1 份, 知识留出 $KH, 尾权 τ=$TAIL, 起点 ${INIT:-裸 ①+②}${AMPI:+ + 它的低秩 ③ 装着不动}) → $OUT"
    ./ds4 --cuda -m "$GG" --zchain "$ARM" --mem-budget-mb 110000 --no-dspark --ptrain "$WORK/run_$TAG.cfg" > "/tmp/bugmd/vstep_$TAG.log" 2>&1; rc=$?
    grep -aE "V 步轮|回退|审计|★|第 0 步" "/tmp/bugmd/vstep_$TAG.log" | tail -16 | cut -c1-240
    echo "VSTEP_RUN_DONE rc=$rc";;
judge)
    TAG="${1:?标签}"; CK="${2:?ckpt 目录}"
    gguf-tools/scripts/entity_probe_spark.sh score "$TAG" "$CK" 2>&1 | grep -aE "V步补丁|★"; grep -a "^# hold\|^# ptrain" gguf/go-onebit/evo/probe/ent_$TAG.tsv
    gguf-tools/scripts/entity_probe_spark.sh scoreshort "$TAG" "$CK" 2>&1 | grep -aE "^# hold|★"
    for ids in "gguf/go-onebit/code/judge.ids 15360" "gguf/go-onebit/g7/wt2.ids 512"; do
        set -- $ids; lg=/tmp/bugmd/judge_${TAG}_$(basename "$1" .ids).log
        bash gguf-tools/scripts/v41_judge.sh "$1" "$2" --hf "$HF" "engine:$GG:$ARM::$CK" > "$lg" 2>&1 && grep -aE "Same top|Mean KLD|Σmin" "$lg" | sed "s|^ *|  $(basename "$1" .ids): |" || echo "★判决 $1 失败(看 $lg)★"
        # 尾位数(11-02 晚定的尺): 均值四趟都动、尾巴一位不动, 鹈鹕的决策全在尾巴上 ⇒ 尾位数与均值并排报; c5f2 判决份 = 123 / 177 / 634
        RW=$(grep -a "逐位行 →" "$lg" | tail -1 | sed 's/.*→ //'); [ -s "$RW" ] && "$PY" -c "
import sys; r=[l.split() for l in open(sys.argv[1])]; kl=[float(x[1]) for x in r]; sm=[float(x[2]) for x in r]
print('  %s 尾位: Σmin<0.2 %d / KLD>2 %d / KLD>1 %d (共 %d 位)' % (sys.argv[2], sum(s<0.2 for s in sm), sum(k>2 for k in kl), sum(k>1 for k in kl), len(r)))" "$RW" "$(basename "$1" .ids)"
    done
    bash gguf-tools/scripts/plan_adjective_probe_spark.sh "$TAG" "$CK" 2>&1 | tail -1
    grep -av "^#" gguf/go-onebit/evo/probe/adj_$TAG.tsv | head -6
    echo "VSTEP_JUDGE_DONE";;
pick)
    # 选轮: 每个落盘的 ckpt_vNN 对应训练日志里 "V 步轮 NN 泛化留出(判决份) X"(回退的轮没有 ckpt, 自然不选); 取 X 最低的; 第 2 参 1 = X 还得 ≤ 第 0 步, 否则输出空
    ROOTD="${1:?ckpt 根目录}"; STRICT="${2:-0}"; LG="/tmp/bugmd/vstep_$(basename "$ROOTD" | sed 's/^vstep-//').log"   # 判决份那行只在 stderr 日志里, train.log 是 lf 的精简账
    [ -s "$LG" ] || { echo "★没有训练日志 $LG★" >&2; exit 1; }
    K0=$(grep -a "第 0 步泛化留出(判决份)" "$LG" | tail -1 | sed -E 's/.*判决份\) ([0-9.]+).*/\1/')
    best=""; bv=""
    for ck in "$ROOTD"/ckpt_v??; do
        n=$(basename "$ck" | sed 's/ckpt_v0*//'); x=$(grep -a "V 步轮 $n 泛化留出(判决份)" "$LG" | tail -1 | sed -E 's/.*判决份\) ([0-9.]+).*/\1/')
        [ -n "$x" ] || continue
        if [ "$STRICT" = 1 ] && [ -n "$K0" ] && awk "BEGIN{exit !($x > $K0)}"; then continue; fi
        if [ -z "$bv" ] || awk "BEGIN{exit !($x < $bv)}"; then bv=$x; best=$ck; fi
    done
    echo "$best";;
textgenres)
    # 通用文档体裁表(11-05 晚, 用户"知识泛化领域有没有矿"): 56 轮编程 ③ 链 wt2 Same 一步没动(81.6~82.4), 料里没有一行通用文本; 09-27 域侧车证明同配方在一个域能 +3.3~3.7 pp。
    #   体裁名给 api_round.py seeds(text_ 前缀走通用文档提示), 循环 gen 模式与 genstock 都从这里取, 只写一处。
    echo text_百科条目 text_新闻报道 text_科普文章 text_历史叙述 text_产品说明书与操作指南 text_商业与行业分析报告 text_小说片段 text_学术论文引言 text_法规与政策文本 text_人物访谈与演讲稿;;
fpanchor)
    # 裸续写文档 → 出厂权重参考前向 FP 锚 → top-20 表(11-05 晚从 vstep_loop pt 轮抽出来, 通用库存流也用它; 要停模型跑, GPU 装出厂权重):
    #   fpanchor <rawrows 出目录(有 rows.ban.seqs)> <出目录> [位数=8192] → <出目录>/rows.jsonl + teacher.ptf; 锚 bin(2 GB)转完表就删。
    #   位数按篇等额交错(每篇 ≥ 256 位, 余下顺序补满): 顺序拼只吃到前几篇 = 种子里前两三种体裁, 后面的白续写。
    RAWD="${1:?rawrows 目录}"; FPD="${2:?出目录}"; NA="${3:-8192}"
    [ -s "$RAWD/rows.ban.seqs" ] || { echo "★$RAWD/rows.ban.seqs 缺★"; exit 1; }; mkdir -p "$FPD"; rm -f "$FPD/teacher.ptf" "$FPD/rows.jsonl"
    NF=$("$PY" -c "
import sys; NA=int(sys.argv[3]); docs=[[int(x) for x in l.split()] for l in open(sys.argv[1]) if l.strip()]
q = max(256, NA // max(1, len(docs))); ids=[]; rest=[]
for d in docs: ids += d[:q]; rest += d[q:]
ids = (ids + rest)[:NA]; open(sys.argv[2], 'w').write('\n'.join(map(str, ids)) + '\n'); print(len(ids))" "$RAWD/rows.ban.seqs" "$FPD/fresh.ids" "$NA")
    [ "${NF:-0}" -ge 1024 ] || { echo "★裸续写只 ${NF:-0} 位, 不出锚★"; exit 1; }
    t0=$(date +%s)
    "$PY" gguf-tools/scripts/v41_teacher.py "$ROOT/$HF" --ids "$FPD/fresh.ids" --ntok "$NF" --out "$FPD/teacher_fresh.bin" > "$FPD/anchor.log" 2>&1 \
      && "$PY" "$TOOLS" anchor2ptf "$FPD/teacher_fresh.bin" "$FPD/fresh.ids" "$FPD/teacher.ptf" 20 >> "$FPD/anchor.log" 2>&1 \
      && "$PY" "$TOOLS" ptfhit "$FPD/teacher.ptf" >> "$FPD/anchor.log" 2>&1 \
      && "$PY" -c "import sys,json; print(json.dumps({'ids':[int(x) for x in open(sys.argv[1]).read().split()]}))" "$FPD/fresh.ids" > "$FPD/rows.jsonl" \
      || { rm -f "$FPD/teacher_fresh.bin" "$FPD/teacher.ptf" "$FPD/rows.jsonl"; echo "★FP 锚失败(看 $FPD/anchor.log 尾)★"; tail -3 "$FPD/anchor.log" | cut -c1-160; exit 1; }
    rm -f "$FPD/teacher_fresh.bin"
    M "FP 锚流 $NF 位, $(( $(date +%s) - t0 )) s: $(grep -a 'PPL' "$FPD/anchor.log" | tail -1 | cut -c1-60)"; echo "VSTEP_FPANCHOR_DONE";;
genstock)
    # 通用文档库存 FP 流(11-05 晚): 编程链从零起时靠三条 FP 编程流(46k 位)拿到了最大的一步(vl002 +0.43), 通用域也要一份同量级的库存, 每轮再加新鲜的。
    #   genstock <出目录> [组数=4] [每组位数=12288]: 每组 = 10 种体裁 × 3 篇开头(官方出, 泄题关) → 裸续写 ≤ 6144 位 → FP 锚; 各组 rows.jsonl / teacher.ptf 拼到 <出目录>(prep / pttrain 直接吃)。
    #   先把所有组的 API 段(出头 + 续写, 不要模型)跑完, 再停模型跑 FP 段 —— 整个命令包在 with_model_stopped 里时 API 段 GPU 空转十来分钟, 可接受。
    #   第 4 参 api | fp | all(缺省): api 段模型装着就能跑(只打 API), fp 段要包 with_model_stopped(出厂权重参考前向占 GPU, 与服务同时装会把 121 GB 撑爆); 分两次调, 第二次跳过已 ROWS_DONE 的组。
    OUTD="${1:?出目录}"; NG="${2:-4}"; NA="${3:-12288}"; PH="${4:-all}"; KEY=gguf-tools/data/posttrain/deepseek_api.key; PD=gguf-tools/data/posttrain
    mkdir -p "$OUTD"; mapfile -t BAN < <(grep -v '^#' "$PD/evo_ban.txt" | grep -v '^[[:space:]]*$'); read -r -a GENRES < <("$0" textgenres)
    [ "$PH" = fp ] || for g in $(seq "$NG"); do d="$OUTD/g$g"; mkdir -p "$d"
        [ -s "$d/raw/ROWS_DONE" ] && continue
        "$PY" gguf-tools/scripts/api_round.py seeds --key "$KEY" --langs "${GENRES[@]}" --n 3 --prefix "gs$g" --out "$d/seeds.raw.jsonl" --ban "${BAN[@]}" > "$d/seeds.log" 2>&1 || { tail -2 "$d/seeds.log"; echo "★组 $g 出头失败★"; exit 1; }
        "$PY" gguf-tools/scripts/api_round.py leakcheck --q "$d/seeds.raw.jsonl" --out "$d/seeds.jsonl" --log "$d/leak.jsonl" | tail -1
        "$0" rawrows "$d/seeds.jsonl" "$d/raw" > "$d/raw.log" 2>&1 || { tail -2 "$d/raw.log"; echo "★组 $g 裸续写空★"; exit 1; }; grep -a "裸续写流:" "$d/raw.log" | tail -1
    done
    [ "$PH" != api ] || { echo "VSTEP_GENSTOCK_API_DONE"; exit 0; }
    : > "$OUTD/rows.jsonl"; : > "$OUTD/teacher.ptf"
    for g in $(seq "$NG"); do d="$OUTD/g$g"
        [ -s "$d/fp/teacher.ptf" ] || "$0" fpanchor "$d/raw" "$d/fp" "$NA" | grep -a "FP 锚流\|★"
        [ -s "$d/fp/teacher.ptf" ] && [ -s "$d/fp/rows.jsonl" ] || { echo "★组 $g FP 锚缺★"; exit 1; }
        cat "$d/fp/rows.jsonl" >> "$OUTD/rows.jsonl"; cat "$d/fp/teacher.ptf" >> "$OUTD/teacher.ptf"
    done
    M "通用库存 FP 流 $OUTD: $(wc -l < "$OUTD/rows.jsonl") 条 × $NA 位, 教师表 $(du -m "$OUTD/teacher.ptf" | cut -f1) MB"; echo "VSTEP_GENSTOCK_DONE";;
*) echo "用法: $0 prep | run <标签> … | judge <标签> <ckpt> | pick <ckpt 根目录> [1] | agentapi <题单> <抓包目录> <出目录> | agentrows <出目录> | fpanchor <raw 目录> <出目录> [位数] | genstock <出目录> [组数] [位数]"; exit 2;;
esac
