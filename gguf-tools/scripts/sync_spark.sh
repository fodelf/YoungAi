#!/bin/bash
# sync_spark.sh — 把 Mac 上的源码同步到 spark 并重编(2026-09-13)。
#
# 为什么要这个脚本: Mac 是唯一编辑源, spark 是唯一跑真模型的机器, 每轮改动都要"传过去再编"。
# 手敲 rsync 排除列表迟早漏一项 —— 漏了 gguf/ 就是几百 GB 白传, 漏了 *.o 就是拿 Mac 的
# Mach-O 目标文件去污染 Linux 编译(实撞过: bench 下一串工具变成 Mach-O, 在 spark 上跑不了)。
#
# 用法: sync_spark.sh [engine|tools|all|dry]   默认 all
#   engine = make cuda-spark(引擎二进制 ds4 等)
#   tools  = make -C gguf-tools anchor_metrics v41_amp_run
#   dry    = 只空跑 rsync, 逐行列出会传/会删的文件(*deleting 行 = 对面会被删的), 不传不编
#   files  = 只同步不编(只改了脚本/料时用)
# 不传目标就两样都编。★只同步源码与脚本, 不碰对方的 gguf/ 与产物目录★。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WHAT="${1:-all}"
REMOTE="spark"
RDIR="ds4-main"
# 空跑旗用字符串不用数组: Mac 的 bash 3.2 在 set -u 下展开空数组直接报 unbound variable
DRYF=""; [ "$WHAT" = dry ] && DRYF="-n --itemize-changes"

cd "$ROOT" || exit 1
# ★不覆盖正在跑的脚本★(2026-09-13 实撞): rsync 把 spark 上正在执行的 z_nightly_spark.sh 换掉了 ——
# bash 是按文件偏移边读边执行的, 换掉 = 从某一行起执行的是新文件的内容, 而且不会报错。
# 所以同步前先看对面有没有在跑本仓的长任务, 有就拒绝。
if ssh "$REMOTE" 'pgrep -f "z_nightly_spar[k]|v41_amp_ru[n]|ds[4] --cuda|speed-benc[h]/" >/dev/null'; then
    echo "★对面有本仓的任务在跑, 拒绝同步(先停它, 或等它跑完)★"
    ssh "$REMOTE" 'pgrep -a -f "z_nightly_spar[k]|v41_amp_ru[n]|ds[4] --cuda|speed-benc[h]/" | head -3'
    exit 1
fi
echo "[sync] $ROOT → $REMOTE:$RDIR"
rsync -az --delete $DRYF \
    --exclude '.git' --exclude 'gguf' --exclude 'hf' --exclude '*.o' --exclude '*.dSYM' \
    `# 发布包只在 spark 上打(release_pack.sh), Mac 没有 dist/ ⇒ --delete 会把刚打的包删掉(10-10 实撞)` \
    --exclude 'dist' \
    --exclude 'ds4' --exclude 'ds4-server' --exclude 'ds4-bench' --exclude 'ds4-eval' \
    `# ★护住基线二进制★(2026-09-16 实撞): 判决前会 cp ds4 ds4.base 留一份改造前的, 而它只在 spark 上、` \
    `# Mac 这边没有 ⇒ --delete 一来就把它删了, 门跑起来只报"无基线", 白跑一趟六次装模型。` \
    --exclude '*.base' --exclude 'ds4.base*' \
    --exclude 'ds4-agent' --exclude 'ds4-train' --exclude 'young' --exclude 'young.exe' --exclude 'ds4-client' --exclude 'ds4-client.exe' --exclude 'ds4_client_test' --exclude 'ds4_test' --exclude 'ds4_unit' --exclude 'zsolve' \
    `# 10-12 实撞: 助理单测与假模型二进制没排除, Mac 的 Mach-O 传过去把 spark 刚编的盖掉, 跑出"可执行文件格式错误"` \
    --exclude 'ds4_asst_test' --exclude 'ds4_office_test' --exclude 'tests/asst/fake' \
    `# 视频单测与 AVFoundation 判官(vidcheck 只有 Mac 能编)同理, 各机器自己 make` \
    --exclude 'ds4_video_test' --exclude 'tests/video/vidcheck' \
    `# 推送密码学金标(10-14, src/push)与旁白单测同理` \
    --exclude 'ds4_push_test' --exclude 'ds4_tts_test' \
    --exclude 'ds4-seg' --exclude 'ds4_seg_test' --exclude 'ds4_image_test' \
    `# ★云手机的 Linux 产物只在 spark 上有★(10-14 空跑查出): ds4-phone、adb/ashmem 探针、ashmem 内核模块(make -C 内核树编的 .ko 与 kbuild 中间文件,` \
    `# 签名要 MOK, 重编一次不便宜) —— Mac 没有 ⇒ --delete 一同步就删光; 探针反过来会被 Mac 的 Mach-O 盖掉` \
    --exclude 'ds4-phone' --exclude 'tests/phone/adbprobe' --exclude 'tests/phone/ashmemprobe' \
    --exclude 'src/sandbox/phone/ashmem/*.ko' --exclude 'src/sandbox/phone/ashmem/*.mod' --exclude 'src/sandbox/phone/ashmem/*.mod.c' --exclude 'src/sandbox/phone/ashmem/.*.cmd' \
    --exclude 'src/sandbox/phone/ashmem/modules.order' --exclude 'src/sandbox/phone/ashmem/Module.symvers' \
    `# 浏览器自动化的日志与截图(.playwright-mcp/)是 Mac 本机的临时产物, 不必带过去` \
    --exclude '.playwright-mcp' \
    `# ★工具二进制一律不同步★(2026-09-17 实撞): Mac 上编过一次的 gguf-tools 产物会被推到 Linux,` \
    `# 覆盖那边的原生版本。症状是跑起来报 "Syntax error: ( unexpected"(内核认不出 Mach-O,` \
    `# 退给 /bin/sh 当脚本读) —— 一眼看不出是二进制串了台。ELF/Mach-O 只按扩展名认不出来,` \
    `# 所以按"无扩展名的可执行文件"整类排除, 各机器自己 make。` \
    --exclude 'gguf-tools/bench/anchor_metrics' --exclude 'gguf-tools/bench/pubbench' \
    --exclude 'gguf-tools/bench/dspark_agree' --exclude 'gguf-tools/bench/kl_forensic' --exclude 'gguf-tools/bench/dspark_sim' \
    `# 核形态微基准(v41_*_bench.cu 在 spark 上 nvcc 编, Mac 没有)同样护住(2026-09-29 实撞: 一次同步就把刚编好的删了, 下一条命令报"没有那个文件")` \
    --exclude 'gguf-tools/bench/v41_*_bench' \
    `# ★v41_quantize 也要护住★(2026-09-21 实撞): 它是 Linux+CUDA 专属, Mac 这边根本产不出来 ⇒ --delete 每同步一次就把` \
    `# 远端刚编好的删掉, 下一条手敲命令报"没有那个文件或目录"。走脚本的链不受影响(第①步会重编), 手跑探针会中招。` \
    --exclude 'gguf-tools/quantize/v41_to_gguf' --exclude 'gguf-tools/quantize/dump_gguf_meta' --exclude 'gguf-tools/quantize/v41_nc_alloc' --exclude 'gguf-tools/quantize/v41_quantize' \
    --exclude 'gguf-tools/quantize/qwen4_quantize' --exclude 'gguf-tools/quantize/qwen4_ple_pack' --exclude 'gguf-tools/quantize/qwen4_to_gguf' \
    `# ★libv41vq.so 同样护住★(2026-09-21 实撞): 教师端(v41_teacher.py)用 ctypes 加载它解 VQ 产物, 也是 Linux+CUDA 专属。` \
    `# 上午只给 v41_quantize 加了 exclude, 漏了这个 .so(它有扩展名, 不在"无扩展名可执行文件"那一类里) ——` \
    `# 一次同步就把判决链的 wt2 那一趟弄挂了(已加载的进程不受影响, 所以只有后起的那一趟失败, 更难看出来)。` \
    --exclude 'gguf-tools/quantize/libv41vq.so' --exclude 'gguf-tools/quantize/*.so' \
    --exclude 'gguf-tools/quantize/deepseek4-quantize' --exclude 'gguf-tools/dspark_align' \
    --exclude 'gguf-tools/amp/v41_amp_run' --exclude 'gguf-tools/amp/finetune_solve' --exclude 'gguf-tools/bench/posttrain_reward' \
    --exclude 'gguf-tools/quantize/v41_codebook' --exclude 'gguf-tools/go-onebit' \
    `# ★后训练料目录不走 --delete★(2026-10-02 空跑查出): kdgen 在 spark 上把模型自出的问答写进 data/posttrain/<料>/gen、qa` \
    `# 和空块 chunks/hold_general.txt, Mac 这边没有 ⇒ 带 --delete 一同步就把训练料删光(空跑: review_v2 的 432 个、onefact_kd 的 60 个)。` \
    `# 这个目录在下面单独推一遍, 只增改不删。` \
    --exclude 'gguf-tools/data/posttrain' \
    --exclude 'speed-bench' --exclude 'reports' --exclude 'notes' \
    --itemize-changes ./ "$REMOTE:$RDIR/" | tee /tmp/sync_spark_items.txt; [ "${PIPESTATUS[0]}" = 0 ] || { echo "★rsync 失败★"; exit 1; }
# ★传过去的源文件在对面 touch 一下★(2026-10-03 实撞): rsync -a 保留 Mac 的修改时间; 对面刚编完一趟, .o 比这边"编译期间改的 .c"还新,
# make 就认为不用重编 —— 第二次 sync 报"完成", 二进制里却没有这次的改动(core_ptrain_teacher.c 那条分支就这样漏了一版)。
# 两台机器时钟有偏差时同样会撞。只 touch 这次真传了的文件(">f" 行), 没传的不动。
if [ -z "$DRYF" ]; then
    # 发出去的文件 itemize 首字符是 "<"(">" 是收进来的); 10-13 实查这里原来只认 ">f", 一个文件都没 touch 过
    TOUCHED=$(awk '$1 ~ /^[<>]f/ {print $2}' /tmp/sync_spark_items.txt | grep -E '\.(c|h|cu|cuh|inc|m|metal|mk)$|Makefile' | tr '\n' ' ')
    [ -z "$TOUCHED" ] || ssh "$REMOTE" "cd $RDIR && touch $TOUCHED" || { echo "★对面 touch 失败★"; exit 1; }
fi
# 后训练料: Mac 写的块/出题提示/探针题推过去, spark 生成的 gen/qa 不动(不带 --delete)
rsync -az $DRYF gguf-tools/data/posttrain/ "$REMOTE:$RDIR/gguf-tools/data/posttrain/" || { echo "★后训练料同步失败★"; exit 1; }
# ★speed-bench 的脚本要单独推一遍★(2026-09-16): 上面整目录排除了 speed-bench —— 因为那边放着几份
# 大语料, 而且 spark 上还有本机生成的长提示文件, 带 --delete 的整目录同步会把它们删掉。
# 但尺子脚本(*.sh)必须跟着代码走, 不然改了门这边看不见, 判决还是按旧尺出的。只推 .sh, 不删任何东西。
rsync -az $DRYF speed-bench/*.sh "$REMOTE:$RDIR/speed-bench/" || { echo "★speed-bench 脚本同步失败★"; exit 1; }
[ "$WHAT" = dry ] && { echo "[sync] 空跑完成: 上面 *deleting 行 = 真同步时对面会被删的文件, 一个都不该有"; exit 0; }

if [ "$WHAT" = engine ] || [ "$WHAT" = all ]; then
    echo "[sync] make cuda-spark"
    # ★远端必须 set -o pipefail★(2026-09-20 实撞): `make | tail` 的退出码是 tail 的, 链接失败照样打"[sync] 完成" ——
    # v41_amp_run 缺 -lcublasLt 链不上, 这里连报了两次"完成", 到发车前才发现二进制是旧的。
    ssh "$REMOTE" "cd $RDIR && set -o pipefail && make cuda-spark 2>&1 | tail -5" || { echo "★引擎编译失败★"; exit 1; }
fi
if [ "$WHAT" = tools ] || [ "$WHAT" = all ]; then
    # ★两个都要编★(2026-09-13 实撞): 只编了判决器, 解算器还是旧二进制 —— 新加的 "@行号文件"
    # 写法它不认识, 报的却是"行段不合法", 查了半天才发现是二进制没换。
    echo "[sync] make -C gguf-tools anchor_metrics v41_amp_run posttrain_reward"
    ssh "$REMOTE" "cd $RDIR && set -o pipefail && make -C gguf-tools anchor_metrics 2>&1 | tail -3 && make -C gguf-tools v41_amp_run 2>&1 | tail -3 && make -C gguf-tools posttrain_reward 2>&1 | tail -2" \
        || { echo "★工具编译失败★"; exit 1; }
fi
echo "[sync] 完成"
