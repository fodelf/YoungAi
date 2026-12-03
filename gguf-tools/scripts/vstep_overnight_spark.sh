#!/bin/bash
# vstep_overnight_spark.sh — V 步两段链(2026-11-02 深夜起, 11-03 参数化):
#   段 A = 从起点补丁续训"层 A", 料 = 三条编程流 + 实体短行(知识留出按实体), 预算 2400 s —— 编程指标往下走;
#   段 B = 从段 A 选中的 ckpt 起, 叠"层 B", 料加官方 API 对齐的 agent 头行(留出按任务), 预算 2400 s —— 规划段的风格 / 细节决策位往官方靠,
#          编程由训练器的配对门守(每轮判决份不显著比起点差才留), 选轮再要求判决份 ≤ 起点。
#   每段完过四把尺(vstep_spark.sh judge, ~10 分钟); 末了按编程尺选一个给 Mac 画鹈鹕(PICK 行):
#          B 过门(judge KLD ≤ A + 0.0002 且 Same ≥ A − 0.2 pp)用 B; 否则用 A(A 的 KLD 还得 < 起点的 KLD, 否则退回起点)。
# 为什么拆两段不合一段: v15 实撞, agent 头行与编程流在 L10-19 的码字上对着拉(四份全同意砍到 1/4), 合一段编程退 1.7σ; 天花板诊断 c5f2 的 177 个尾位
#   L20-29 换原件能修 39 个、L10-19 只 12 个 ⇒ 风格 / 细节的决策位放 L20-29, 编程均值留在编程层; 两段各自 ≤ 1 小时, 不堆料。
# 用法(spark 仓库根): nohup bash gguf-tools/scripts/vstep_overnight_spark.sh <A 标签|-> <B 标签> [起点③=v11/ckpt_v07] [层A=10-19] [层B=20-29] [agent 料目录(逗号分开)=evo/v002] [起点 KLD=0.22712] [起点 Same=85.07] > /tmp/bugmd/vstep_overnight.log 2>&1 &
#   11-02 夜: v16 v17(缺省 = 从 v11 起, L10-19 → L20-29, v002)。11-03: v18 v19 gguf/v41/posttrain/vstep-v17/ckpt_v04 0-9 20-29 evo/v002,evo/v003 0.22382 85.16
#   A 标签给 "-" = 不跑段 A, 段 B 直接从起点起; B 标签给 "-" = 只跑段 A(纯编程轮), PICK = A 与起点里更好的。段 B 的起点 = A 与起点里编程尺(judge KLD)更好的那个; PICK = B 对自己的起点过门才是 B, 否则就是 B 的起点。
#   agent 料目录里只有 api_ok.jsonl + API_DONE(vstep_spark.sh agentapi 的产物, 与段 A 并行打 API)还没有 rows.jsonl 的, 段 B 之前在停模型窗口里 agentrows 补出来; 没等到 API_DONE(≤60 分钟)就不用那份。
#   Mac 侧: nohup bash tests/asst/pel_overnight_mac.sh <B 标签> > /tmp/bugmd/pel_overnight_<B>.log 2>&1 &   (等 /tmp/bugmd/ent_overnight.done, 挂选中的 ckpt 画两趟, 画完装回原 serve_pick)
# 判读: 本日志 "== 段 A 判决" / "== 段 B 判决" 两段四把尺 + "PICK" 行; 鹈鹕 gguf/dsh/runs/local-pel-<B>{a,b}/ws/index.html。
# 出错会怎样: 段 A 起点补丁挂不上 / 第 0 步判决份不比裸态低(续训没接上) ⇒ 整链停, done 文件第一行空, Mac 不画; 段 B 失败只是不用 B。
#   线上自始至终是 serve_pick 里那套(训练 / 判决都在停模型包装里, 包装退出按 serve_pick 装回)。
set -uo pipefail
ROOT="$HOME/ds4-main"; cd "$ROOT" || exit 1
S=gguf-tools/scripts/vstep_spark.sh
DONE=/tmp/bugmd/ent_overnight.done; PICKF=/tmp/bugmd/vstep_overnight.pick
M(){ echo "[vnight $(date '+%m-%d %H:%M:%S')] $*"; }
num(){ grep -a "$2" "$1" | tail -1 | sed -E 's/.*= *([0-9.]+).*/\1/'; }   # 判决日志里 "judge: Mean KLD = X" / "judge: Same top token = X%" 的数

if [ "${1:-}" = inner ]; then   # 停模型包装里的那段
    A="$2"; B="$3"; START="$4"; LA="$5"; LB="$6"; AG="$7"; KSTART="$8"; SSTART="$9"; : > "$PICKF"
    CKA=""; KA=""; SA=""
    if [ "$A" != - ]; then
    M "== 段 A: prep(三条编程流 + 实体短行, 无 agent)"; $S prep | tail -2
    M "== 段 A: run $A L$LA 起点 $START"; $S run "$A" "$LA" 12 2400 4 0.0005 24 5 8 64 ent 0 4 "$START" | tail -14
    K0=$(grep -a "第 0 步泛化留出(判决份)" "/tmp/bugmd/vstep_$A.log" | tail -1 | sed -E 's/.*判决份\) ([0-9.]+).*/\1/')
    grep -a "起点 = " "/tmp/bugmd/vstep_$A.log" | tail -1
    if [ -z "$K0" ] || awk "BEGIN{exit !($K0 > 0.1825)}"; then echo "★段 A 第 0 步判决份 '${K0:-空}' 不比裸态 0.1831 低: 起点补丁没接上, 整链停★"; exit 1; fi
    CKA=$($S pick "gguf/v41/posttrain/vstep-$A" 0); [ -n "$CKA" ] || { echo "★段 A 没有可用 ckpt★"; exit 1; }
    M "== 段 A 判决 $CKA(对照 起点 KLD $KSTART / Same $SSTART; c5f2 0.8340 / 0.22712 / 85.07, 尾 123/177/634)"
    $S judge "$A" "$CKA" 2>&1 | tee "/tmp/bugmd/vstep_judge_$A.log" | grep -aE "judge|wt2|尾位|hold|★|DONE"
    KA=$(num "/tmp/bugmd/vstep_judge_$A.log" "judge: Mean KLD"); SA=$(num "/tmp/bugmd/vstep_judge_$A.log" "judge: Same top")
    fi
    # 段 B 的起点 = A 与起点里编程尺更好的(11-03 v18 实撞: L0-9 一轮判决份 +0.74% 被"不显著退"放行, A 比起点差, 之前的链会让 B 从更差的 A 起、末了又因 A 不过门退回起点把 B 扔掉)
    BST="$START"; KBST="$KSTART"; SBST="$SSTART"
    if [ -n "$KA" ] && awk "BEGIN{exit !($KA < $KSTART)}"; then BST="$CKA"; KBST="$KA"; SBST="$SA"; else [ -z "$CKA" ] || M "段 A $CKA KLD ${KA:-?} 不比起点 $KSTART 好, 段 B 从起点 $START 起"; fi
    if [ "$B" = - ]; then M "B 标签 -: 不跑段 B"; M "PICK $BST  (A ${CKA:-无}: KLD ${KA:-?} Same ${SA:-?}; 起点 $START KLD $KSTART)"; echo "$BST" > "$PICKF"; exit 0; fi
    AGU=""   # 段 B 实际用的 agent 料目录: 已有 rows 的直接用; 只有 API 产物的等 API_DONE 再 agentrows; 都没有的丢
    for ad in ${AG//,/ }; do
        if [ -s "$ad/rows.jsonl" ] && [ -s "$ad/teacher.ptf" ]; then AGU="$AGU,$ad"; continue; fi
        for _ in $(seq 120); do [ -f "$ad/API_DONE" ] && break; sleep 30; done
        if [ -f "$ad/API_DONE" ]; then M "== agentrows $ad"; $S agentrows "$ad" | tail -3 && AGU="$AGU,$ad" || M "★$ad agentrows 失败, 段 B 不用它★"
        else M "★$ad 等 60 分钟没有 API_DONE, 段 B 不用它★"; fi
    done
    AGU="${AGU#,}"; [ -n "$AGU" ] || { M "★没有任何 agent 料, 段 B 不跑★"; echo "$BST" > "$PICKF"; exit 0; }
    M "== 段 B: prep agent=$AGU"; $S prep agent="$AGU" | tail -3
    M "== 段 B: run $B L$LB 起点 $BST(agent 留出按任务, 短题 16/轮)"; $S run "$B" "$LB" 12 2400 4 0.0005 16 5 8 64 agent 0 4 "$BST" | tail -14
    CKB=$($S pick "gguf/v41/posttrain/vstep-$B" 1); KB=""; SB=""
    if [ -n "$CKB" ]; then
        M "== 段 B 判决 $CKB(判决份 ≤ 起点的轮里最低; 过门 = KLD ≤ 起点 $KBST + 0.0002 且 Same ≥ 起点 $SBST − 0.2)"
        $S judge "$B" "$CKB" 2>&1 | tee "/tmp/bugmd/vstep_judge_$B.log" | grep -aE "judge|wt2|尾位|hold|★|DONE"
        KB=$(num "/tmp/bugmd/vstep_judge_$B.log" "judge: Mean KLD"); SB=$(num "/tmp/bugmd/vstep_judge_$B.log" "judge: Same top")
    else M "段 B 没有判决份 ≤ 起点的 ckpt, 不判"; fi
    PICK="$BST"   # B 对自己的起点过门才用 B; 否则就是 B 的起点(= A 与起点里更好的那个)
    if [ -n "$KB" ] && awk "BEGIN{exit !($KB <= $KBST + 0.0002 && $SB >= $SBST - 0.2)}"; then PICK=$CKB; fi
    M "PICK $PICK  (A ${CKA:-无}: KLD ${KA:-?} Same ${SA:-?};  B ${CKB:-无}: KLD ${KB:-?} Same ${SB:-?}; B 起点 $BST KLD $KBST Same $SBST)"
    echo "$PICK" > "$PICKF"
    exit 0
fi

A="${1:-v16}"; B="${2:-v17}"; START="${3:-gguf/v41/posttrain/vstep-v11/ckpt_v07}"; LA="${4:-10-19}"; LB="${5:-20-29}"; AG="${6:-gguf/go-onebit/evo/v002}"; KSTART="${7:-0.22712}"; SSTART="${8:-85.07}"
rm -f "$DONE" "$PICKF"
[ -s "$START/base.fnv" ] || { echo "★起点 $START 不是 V 步 ckpt★"; echo "" > "$DONE"; exit 1; }
for ad in ${AG//,/ }; do [ -d "$ad" ] || { echo "★agent 料目录 $ad 不在★"; echo "" > "$DONE"; exit 1; }; done
bash gguf-tools/scripts/with_model_stopped_spark.sh bash "$0" inner "$A" "$B" "$START" "$LA" "$LB" "$AG" "$KSTART" "$SSTART"
PICK=$(cat "$PICKF" 2>/dev/null); echo "${PICK:-}" > "$DONE"
M "OVERNIGHT_DONE '${PICK:-空}'(线上已按 serve_pick 装回; Mac 侧看到 done 后挂它画鹈鹕)"
