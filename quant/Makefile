# gguf-tools/Makefile — 离线量化/反修/校准/评测工具全家的唯一构建入口(2026-08-25 重组批1)。
#
# 用法速查:
#   make all          # deepseek4-quantize + anchor_metrics + compare_scores
#   make amp          # 反修链(young_quant_run/zlayer/dql_to_zchain/teacher_routed/zloss_solve)
#   make legacy       # (2026-08-26 清仓后为空; solvers 源仅作 calib_run 链接件)
#   make calib        # 校准/前向验证/npy 工具
#   make bench        # 评测/取证工具(pubbench/kl_forensic/...)
#   make tools-test   # 11 项纯 C 自测(原 go-onebit-test, 旧名保留一版别名)
#   make quality-score# 续写评分器(要先能构建父仓引擎)
#   make <工具名>     # 单个工具(如 make zlayer), 产物落在源文件旁(见各规则 -o)
#
# 目录(2026-08-25 批4 重组, go-onebit 目录消亡): quantize/=量化器族 amp/=反修链
# calib/=校准/验证 bench/=评测 legacy/=上一代口径 scripts/=战役脚本 data/=数据 docs/=文档
#
# 平台: Darwin 走 Accelerate; Linux 走 scipy_openblas32 用户态前缀(spark 无 root,
# 照 migrate/build_ctools.sh 历史特判), 装不到 BLAS 时降级为无 BLAS 标量构建(慢但能跑)。
# Linux 且 /usr/local/cuda/bin/nvcc 存在时自动叠 CUDA(zlayer/young_quant_run/deepseek4-quantize)。
# make CUDA=0 强制关 CUDA(对拍参照)。

CC ?= cc
UNAME_S := $(shell uname -s)

QZ  := quantize
AMP := amp
CAL := calib
BEN := bench
LEG := legacy
SLV := legacy/solvers
MIG := migrate
QT  := bench/quality-testing
OUT   := ../build/quant
BUILD := $(OUT)/tests

# 三档编译旗标 —— 别合并, 数值契约不同:
#   CFLAGS   老 Makefile 目标(量化器/自测): -std=c11 ISO 模式 ⇒ 隐含 -ffp-contract=off,
#            deepseek4-quantize 的 CPU↔GPU 逐字节对拍就建立在这上(见 build_dsq_gpu_spark 注)。
#   BARE     build_ctools.sh 移植目标: 无 -std(gnu 默认, fp-contract=fast), 金标(migrate/golden.txt)
#            是这个口径跑出来的, 换旗标=换数字。
CFLAGS ?= -O3 -Wall -Wextra -std=c11
CPPFLAGS ?= -D_GNU_SOURCE
SHARED_INC := -I.. -I../engine/include -I../common -I../common/third_party
BARE := -O3 $(SHARED_INC)
INC := -I$(QZ) -I$(AMP) -I$(CAL) -I$(SLV) $(SHARED_INC)

# 聚合根分片依赖(2026-08-25 批6 拆分): 超 500 行源文件拆成 <名>_pK.inc.c, 由原路径
# 聚合根按序 #include(单 TU, 符号零变化)。分片只进【依赖列表】触发重建, 绝不进编译
# 命令行(它们不是独立 TU)。
QUANTS_INC := $(wildcard $(QZ)/quants_p*.inc.c)
DSQMAIN_INC := $(wildcard $(QZ)/deepseek4-quantize_p*.inc.c)
PUBBENCH_INC := $(wildcard $(BEN)/pubbench_p*.inc.c)
CALIBDIAG_INC := $(wildcard $(CAL)/calib_diag_p*.inc.c)
HVSOLVE_INC := $(wildcard $(AMP)/hiddenvar_solve_p*.inc.c)
RRR_INC := $(wildcard $(AMP)/solve_rrr_p*.inc.c)
CALIBRUN_INC := $(wildcard $(CAL)/calib_run_p*.inc.c)
VFWD_INC := $(wildcard $(CAL)/validate_fwd_p*.inc.c)
DSQFWD_INC := $(wildcard $(AMP)/young_quant_fwd_p*.inc.c)
TRAJ_INC := $(wildcard $(CAL)/traj_analyze_p*.inc.c)
HFREAD_INC := $(wildcard $(CAL)/hf_read_p*.inc.c)
VQMERGE_INC := $(wildcard $(QZ)/vq_merge_v4_p*.inc.c)
ZLAYER_INC := $(wildcard $(AMP)/zlayer_p*.inc.c)
DSQRUN_INC := $(wildcard $(AMP)/young_quant_run_p*.inc.c) $(AMP)/young_quant_anchor.inc.c \
              $(AMP)/young_quant_moe_gpu.inc.c $(AMP)/young_quant_zreplay.inc.c $(AMP)/young_quant_bfkernel.inc.c $(AMP)/young_quant_sweep_arms.inc.c \
              $(AMP)/young_quant_elm.inc.c $(AMP)/young_quant_cli.inc.c $(AMP)/young_quant_zsolve.inc.c \
              $(AMP)/young_quant_xcap.inc.c $(AMP)/dsq_lfile.inc.c $(AMP)/row_layout.inc.c $(AMP)/young_quant_rotprobe.inc.c
# 仓库根同源实现+116 契约头: wildcard 罩不到 gguf-tools 外, 漏列=改完静默不重编
# (2026-08-31 实撞: ds4_amp_fmt.h 收 tr 单一定义源后 Linux 侧 make 说"无需做任何事")
AMP_ROOT_SRC := ../common/young_z.c ../common/young_z.h ../common/young_loss.c ../common/young_loss.h ../common/young_amp_fmt.h
# 引擎对象用 shell find 收(见下面三个 *_OBJS_CMD), find 只看盘上有什么 .o —— 源文件删了、.o 还在, 就会被捡进链接。
# 2026-09-26 实撞: 已删的 core_v41_dvocab.c 留下 09-24 的 .o, 引用早没了的 ds4_gpu_v41_rows_copy_tensor,
# v41_amp_run 链接报 undefined reference, 编程侧车那趟解算直接跳过。只留有同名 .c/.m 源文件的对象;
# 顺带滤掉 *_cpu.o(源是 x.c 不是 x_cpu.c), 它们和 GPU 版同名符号, 本来就不该一起链。
LIVE_OBJS = while read o; do rel="$$(printf '%s' "$$o" | sed 's|^../build/obj/||')"; s="../$${rel%.o}"; if [ -f "$$s.c" ] || [ -f "$$s.m" ]; then echo "$$o"; fi; done

ifeq ($(UNAME_S),Darwin)
NATIVE ?= -mcpu=native
HAVE_BLAS := 1
BLAS_CFLAGS :=
BLAS_LIBS := -framework Accelerate
CUDA := 0
QUALITY_LDLIBS := -lm -pthread -framework Foundation -framework Metal -framework Accelerate
# 父仓 Darwin 引擎对象集合(重构后 ds4.o/ds4_metal.o 已裂成对象群): 解析期不 wildcard
# (对象可能还没生成), quality-score 配方里先 make -C .. 再 shell find。
QUALITY_OBJS_CMD = find ../build/obj/engine/core ../build/obj/engine/dist ../build/obj/engine/metal -name '*.o' 2>/dev/null | $(LIVE_OBJS); \
                   echo ../build/obj/common/young_quantfmt.o ../build/obj/engine/sidecar/young_corr.o ../build/obj/engine/sidecar/young_zchain.o \
                        ../build/obj/engine/sidecar/young_zfinetune.o ../build/obj/common/young_z.o ../build/obj/common/young_loss.o \
                        ../build/obj/engine/multimodal/young_multimodal.o ../build/obj/engine/multimodal/young_spatial.o ../build/obj/engine/multimodal/young_css.o
QUALITY_LINK = $(CC) -O3 $(NATIVE) $(SHARED_INC)
else
NATIVE ?= -march=native
# scipy_openblas32 用户态前缀(spark 无 root): 符号带 scipy_ 前缀, -D 改名接上。
# 缺失时降级无 BLAS(BLAS_CFLAGS/BLAS_LIBS 全空, DQ_BLAS 不开, 走标量参考路)。
SO_DIR := $(HOME)/.local/lib/python3.12/site-packages/scipy_openblas32/lib
ifneq ($(wildcard $(SO_DIR)/libscipy_openblas.so),)
HAVE_BLAS := 1
BLAS_RENAMES := -Dcblas_sgemm=scipy_cblas_sgemm -Dcblas_dgemm=scipy_cblas_dgemm \
                -Dcblas_sgemv=scipy_cblas_sgemv -Dcblas_dsdot=scipy_cblas_dsdot \
                -Dcblas_dtrsm=scipy_cblas_dtrsm
BLAS_CFLAGS := $(BLAS_RENAMES) -I$(SO_DIR)/../include
BLAS_LIBS := $(SO_DIR)/libscipy_openblas.so -Wl,-rpath,$(SO_DIR)
else
HAVE_BLAS := 0
BLAS_CFLAGS :=
BLAS_LIBS :=
endif
# CUDA 能力探测(nvcc 在才启; make CUDA=0 强制关)
CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
CUDA ?= $(if $(wildcard $(NVCC)),1,0)
CUDA_LIBS := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/targets/sbsa-linux/lib -lcudart -lstdc++
# -lcublasLt: 引擎对象 ds4_cuda.o 自 2026-09-15 起走 cuBLASLt(NVFP4 预填 GEMM), 凡链引擎对象的工具(quality-score /
# v41_amp_run)都要带上, 少了报 "undefined reference to cublasLtMatmulPreferenceCreate … DSO missing from command line"
QUALITY_LDLIBS := -lm -Xcompiler -pthread -L$(CUDA_HOME)/targets/sbsa-linux/lib -L$(CUDA_HOME)/lib64 -lcudart -lcublas -lcublasLt
QUALITY_OBJS_CMD = find ../build/obj/engine/core ../build/obj/engine/dist -name '*.o' 2>/dev/null | $(LIVE_OBJS); \
                   echo ../build/obj/common/young_quantfmt.o ../build/obj/engine/sidecar/young_corr.o ../build/obj/engine/sidecar/young_zchain.o \
                        ../build/obj/engine/sidecar/young_zfinetune.o ../build/obj/common/young_z.o ../build/obj/common/young_loss.o \
                        ../build/obj/engine/multimodal/young_multimodal.o ../build/obj/engine/multimodal/young_spatial.o ../build/obj/engine/multimodal/young_css.o ../build/obj/engine/cuda/young_cuda.o
QUALITY_LINK = $(NVCC) -O3 $(SHARED_INC)
endif

# curl 特判(pubbench; spark 无 root): 系统缺 curl 头时用 apt-get download+dpkg -x 的
# 用户态头(~/.local/curl-dev), 链接直指系统运行时 libcurl.so.4(ABI 稳定)。
CURL_FLAGS := -lcurl
ifneq ($(UNAME_S),Darwin)
ifeq ($(wildcard /usr/include/curl/curl.h),)
ifeq ($(wildcard /usr/include/$(shell uname -m)-linux-gnu/curl/curl.h),)
CDEV := $(HOME)/.local/curl-dev/extract
CURL_FLAGS := -I$(CDEV)/usr/include/$(shell uname -m)-linux-gnu -I$(CDEV)/usr/include \
              /usr/lib/$(shell uname -m)-linux-gnu/libcurl.so.4
endif
endif
endif

# ---------------------------------------------------------------- 目标分组
.PHONY: all amp legacy calib bench tools-test go-onebit-test quality-score clean everything dsq_units_gpu
.PHONY: dspark_agree dspark_sim
.PHONY: deepseek4-quantize-alias anchor_metrics compare_scores young_quant_run zlayer \
        dql_to_zchain teacher_routed zloss_solve finetune_solve \
        calib_run calib_diag validate_fwd traj_analyze cap_raw2npy vq_blob_truesize dump_gguf_meta \
        kl_forensic trace_ladder rec_fidelity pubbench pubbench_extract_test vq_merge_v4 \
        go2b_parity vq2q2k_probe vq_em deepseek4-quantize-cpu gemm_fp4_ceiling

all: deepseek4-quantize anchor_metrics compare_scores rplan_solve route_alpha_set
deepseek4-quantize: $(OUT)/deepseek4-quantize
deepseek4-quantize-cpu: $(OUT)/deepseek4-quantize-cpu
amp: young_quant_run zlayer dql_to_zchain teacher_routed zloss_solve finetune_solve amp_avg
# amp_avg: 几份同起点 ③ 逐坐标平均(2026-11-05, 同起点续训轮互为随机游走时取中心); 纯 C 无依赖
amp_avg: $(OUT)/amp/amp_avg
$(OUT)/amp/amp_avg: $(AMP)/amp_avg.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm
# legacy 二进制已随 2026-08-26 清仓删除(用户令); solvers 源仅作 calib_run 链接件存续。
legacy:
	@echo "legacy 目标已清空(2026-08-26 清仓)"
calib: calib_run calib_diag validate_fwd traj_analyze cap_raw2npy vq_blob_truesize dump_gguf_meta
bench: kl_forensic trace_ladder rec_fidelity pubbench pubbench_extract_test vq_merge_v4 \
       go2b_parity vq2q2k_probe vq_em
everything: all amp legacy calib bench

# ---------------------------------------------------------------- all
# deepseek4-quantize: Linux+CUDA 时 IQ2_XXS 编码器上 GPU。数值契约: CPU 侧 -std=c11 是
# ISO 模式(-ffp-contract=off), 所以 nvcc 必须 -fmad=false 且【禁 --use_fast_math】——
# 否则 GPU 与 CPU 差最后一个 ulp, 逐字节对拍必挂(见原 build_dsq_gpu_spark.sh)。
DSQ_SRC := $(QZ)/deepseek4-quantize.c $(QZ)/quants.c $(QZ)/onebit_quant.c
ifeq ($(UNAME_S)-$(CUDA),Linux-1)
$(OUT)/deepseek4-quantize: $(DSQ_SRC) $(QUANTS_INC) $(DSQMAIN_INC) $(QZ)/quants.h $(QZ)/onebit_quant.h $(QZ)/quantize_gpu.cu
	@mkdir -p $(dir $@) $(OUT)
	$(NVCC) -O3 -arch=native -fmad=false -c $(QZ)/quantize_gpu.cu -o $(OUT)/quantize/quantize_gpu.o
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(CFLAGS) $(NATIVE) $(CPPFLAGS) $(INC) -DDS4Q_CUDA -o $@ $(DSQ_SRC) $(OUT)/quantize/quantize_gpu.o \
	    $(CUDA_LIBS) -lm -pthread
else
$(OUT)/deepseek4-quantize: $(DSQ_SRC) $(QUANTS_INC) $(DSQMAIN_INC) $(QZ)/quants.h $(QZ)/onebit_quant.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(NATIVE) $(CPPFLAGS) $(INC) -o $@ $(DSQ_SRC) -lm -pthread
endif

# 纯 CPU 参照(对拍用, Linux; Mac 上本来就是 CPU 版)
$(OUT)/deepseek4-quantize-cpu: $(DSQ_SRC) $(QUANTS_INC) $(DSQMAIN_INC)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(NATIVE) $(CPPFLAGS) $(INC) -o $@ $(DSQ_SRC) -lm -pthread

# posttrain_reward: 后训练 ③ 的奖励器(2026-09-29, back.md §14.5): 报告尾 JSON + 次日 OHLC → 奖励; 大盘方向对错。纯 C, 无依赖。
posttrain_reward: $(OUT)/bench/posttrain_reward
$(OUT)/bench/posttrain_reward: $(BEN)/posttrain_reward.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm

anchor_metrics: $(OUT)/bench/anchor_metrics
# 逐位置指标的唯一实现(2026-10-21): 判决器与 v41_amp_run 的端到端择优共链这一个对象, 式子不许在两边各抄一份
$(OUT)/bench/anchor_row.o: $(BEN)/anchor_row.c $(BEN)/anchor_row.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -c $< -o $@
# 依赖里必须列上 .inc.c 与共用头: 少列一项就会"编译成功但跑的是旧二进制", 而自检照样 PASS
# (2026-09-13 实撞: 改了 --ref-topk 的读取, make 说"无需做任何事", 自检过的是上一版)
$(OUT)/bench/anchor_metrics: $(BEN)/anchor_metrics.c $(BEN)/anchor_metrics_topk.inc.c $(BEN)/anchor_metrics_rows.inc.c $(BEN)/anchor_metrics_pair.inc.c ../common/young_etgd.h $(OUT)/bench/anchor_row.o
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -o $@ $< $(OUT)/bench/anchor_row.o -lm -lpthread

compare_scores: $(OUT)/bench/quality-testing/compare_scores
$(OUT)/bench/quality-testing/compare_scores: $(QT)/compare_scores.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm

# ---------------------------------------------------------------- amp(反修链)
# young_quant_run: $(SHARED_INC) 供 #include "ds4_z.c"/"ds4_loss.c"(仓库根, 与引擎同一份实现)。
# Darwin 由 young_quant_fwd.c 的 __APPLE__ 分支自动接 Accelerate; Linux 用 scipy_openblas
# 改名, CUDA 在则 vq_gpu.o+cuBLAS 直传(原 build_quant_spark.sh)。
DSQR_FLAGS := $(BARE) $(NATIVE) -Wall -Wno-unused-parameter -Wno-unused-function $(SHARED_INC)
ifeq ($(UNAME_S),Darwin)
young_quant_run: $(OUT)/amp/young_quant_run
$(OUT)/amp/young_quant_run: $(AMP)/young_quant_run.c $(DSQRUN_INC) $(AMP)/young_quant_fwd.c $(DSQFWD_INC) $(QZ)/onebit_quant.c \
                     $(AMP)/young_quant_qhelp.h $(QZ)/go2b_qc.h $(QZ)/vq_qc.h $(AMP_ROOT_SRC)
	$(CC) $(DSQR_FLAGS) -o $@ $(AMP)/young_quant_run.c $(BLAS_LIBS) -lm -lpthread
else
ifeq ($(CUDA),1)
$(OUT)/quantize/vq_gpu.o: $(QZ)/vq_gpu.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -c $< -o $@
young_quant_run: $(OUT)/amp/young_quant_run
# 头文件依赖必须列全: 2026-08-27 改 vq_qc.h 后 Linux 侧静默不重编(Darwin 分支列了, 这里漏了),
# 表现是"改完照跑, 行为没变", 极难察觉。改这条规则时同步 Darwin 分支。
$(OUT)/amp/young_quant_run: $(AMP)/young_quant_run.c $(DSQRUN_INC) $(OUT)/quantize/vq_gpu.o $(AMP)/young_quant_fwd.c \
                     $(DSQFWD_INC) $(QZ)/onebit_quant.c $(AMP)/young_quant_qhelp.h $(QZ)/go2b_qc.h $(QZ)/vq_qc.h $(AMP_ROOT_SRC)
	$(CC) $(DSQR_FLAGS) $(if $(filter 1,$(HAVE_BLAS)),-DDQ_BLAS -DDS4QUANT_OPENBLAS $(BLAS_CFLAGS)) \
	@mkdir -p $(dir $@) $(OUT)
	    -DDS4QUANT_CUDA -I$(CUDA_HOME)/include -o $@ $(AMP)/young_quant_run.c $(OUT)/quantize/vq_gpu.o \
	    $(CUDA_LIBS) -lcublas $(BLAS_LIBS) -lm -lpthread
else
young_quant_run: $(OUT)/amp/young_quant_run
$(OUT)/amp/young_quant_run: $(AMP)/young_quant_run.c $(DSQRUN_INC) $(AMP_ROOT_SRC)
	@mkdir -p $(dir $@)
	$(CC) $(DSQR_FLAGS) $(if $(filter 1,$(HAVE_BLAS)),-DDQ_BLAS -DDS4QUANT_OPENBLAS $(BLAS_CFLAGS)) \
	    -o $@ $(AMP)/young_quant_run.c $(BLAS_LIBS) -lm -lpthread
endif
endif

# zlayer: 反修解算器。Darwin=Accelerate; Linux=scipy_openblas(缺则无法链—— zlayer 的
# LAPACK potrf/potrs 在非 APPLE 分支写死 scipy_ 前缀, 无 BLAS 不可降级); CUDA 在则叠
# zlayer_gpu.o(cuBLAS 薄封装, GPU 缺时运行时自动回落 CPU 路)。
zlayer: $(OUT)/amp/zlayer
ifeq ($(UNAME_S),Darwin)
$(OUT)/amp/zlayer: $(AMP)/zlayer.c $(ZLAYER_INC) ../common/young_quantfmt.c ../common/young_gguf.c ../common/young_amp_fmt.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -DDQ_BLAS -o $@ $(AMP)/zlayer.c $(BLAS_LIBS) -lm -lpthread
else
ifeq ($(HAVE_BLAS),0)
$(OUT)/amp/zlayer:
	@mkdir -p $(dir $@)
	@echo "zlayer: Linux 上需要 scipy_openblas32($(SO_DIR)), 缺失 — 跳过(装上再 make zlayer)"; exit 1
else
ifeq ($(CUDA),1)
$(OUT)/amp/zlayer_gpu.o: $(AMP)/zlayer_gpu.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -c $< -o $@
$(OUT)/amp/zlayer: $(AMP)/zlayer.c $(ZLAYER_INC) $(OUT)/amp/zlayer_gpu.o ../common/young_quantfmt.c ../common/young_gguf.c ../common/young_amp_fmt.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -DDQ_BLAS $(BLAS_CFLAGS) -DZL_CUDA -o $@ $(AMP)/zlayer.c \
	@mkdir -p $(dir $@) $(OUT)
	    $(OUT)/amp/zlayer_gpu.o $(BLAS_LIBS) -lcublas -lcusolver $(CUDA_LIBS) -lm -lpthread
else
$(OUT)/amp/zlayer: $(AMP)/zlayer.c $(ZLAYER_INC) ../common/young_quantfmt.c ../common/young_gguf.c ../common/young_amp_fmt.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -DDQ_BLAS $(BLAS_CFLAGS) -o $@ $(AMP)/zlayer.c $(BLAS_LIBS) -lm -lpthread
endif
endif
endif

dql_to_zchain: $(OUT)/amp/dql_to_zchain
$(OUT)/amp/dql_to_zchain: $(AMP)/dql_to_zchain.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm -lpthread
# finetune_solve: 微调侧车解算器(2026-09-08 用户三文件定案)。取料=引擎 --cap-dir 的
# 逐层 raw_ffn_in/raw_ffn_out(部署同路), 解算复用仓库根 ds4_z.c(与引擎/反修同一份实现)。
# BLAS 在则开 DQ_BLAS 快路 —— d=4096 的正规方程没有 BLAS 会慢一个量级。
finetune_solve: $(OUT)/amp/finetune_solve
$(OUT)/amp/finetune_solve: $(AMP)/finetune_solve.c $(AMP)/finetune_sft_target.inc.c ../common/young_z.c ../common/young_z.h ../common/young_float.h ../common/young_amp_fmt.h ../common/young_gguf.c ../common/young_quantfmt.c
ifeq ($(HAVE_BLAS),1)
	$(CC) $(BARE) $(NATIVE) $(SHARED_INC) -DDQ_BLAS $(BLAS_CFLAGS) -o $@ $(AMP)/finetune_solve.c ../common/young_z.c ../common/young_gguf.c ../common/young_quantfmt.c $(BLAS_LIBS) -lm -lpthread
else
	$(CC) $(BARE) $(NATIVE) $(SHARED_INC) -o $@ $(AMP)/finetune_solve.c ../common/young_z.c ../common/young_gguf.c ../common/young_quantfmt.c -lm -lpthread
endif
# v41_amp_run: V4.1 反修驱动(2026-09-13) —— 在 ds4 引擎真前向上序贯解放大器(Linux+CUDA; 要先在仓库根
# make cuda-spark 出引擎对象)。链引擎对象与 quality-score 同法(解析期不 wildcard, 配方里 shell find)。解算器
# v41_amp_solve.cu 以 -DV41_AMP_NOMAIN 当对象链进来 —— 与 libv41amp.so(Python 路)同一份源, 不许再抄; -fmad=false
# 与 .so 同旗标, 否则同输入两路出不同数。v41_fp_moe.cu 用 --use_fast_math: 它抄的是引擎核, 引擎就是这么编的。
ifeq ($(CUDA),1)
V41AMP_ENGINE_OBJS_CMD = find ../build/obj/engine/core ../build/obj/engine/dist -name '*.o' ! -name '*_cpu.o' ! -name '*_test.o' 2>/dev/null | $(LIVE_OBJS); \
    echo ../build/obj/common/young_quantfmt.o ../build/obj/common/young_json.o ../build/obj/common/young_pretok.o ../build/obj/common/young_pretok_qwen4.o ../build/obj/common/young_sha256.o \
         ../build/obj/engine/sidecar/young_corr.o ../build/obj/engine/sidecar/young_zchain.o ../build/obj/engine/sidecar/young_zfinetune.o ../build/obj/common/young_z.o ../build/obj/common/young_loss.o \
         ../build/obj/engine/multimodal/young_multimodal.o ../build/obj/engine/multimodal/young_spatial.o ../build/obj/engine/multimodal/young_css.o ../build/obj/engine/cuda/young_cuda.o
# ds4_json.o(2026-10-17 实撞): core_ptrain_data/expand(10-10 后训练 jsonl 料)引用 json_ws/json_string/ds4_buf_*/ds4_json_escape, 都住
# src/common/ds4_json.c; find 只扫 core/dist, 漏了它 ⇒ 1017 编程侧车两趟教师(1 h)跑完到解算才报 undefined reference。common 下
# 不整目录 find: ds4_gguf.o 这里有自己编的一份(上面 $(OUT)/amp/young_gguf.o), 两份同名符号会撞。
# ds4_pretok.o(2026-10-21 同病): 10-20 分词器预切分修复把 ds4_pretok_next 放进 src/common/ds4_pretok.c, core_bpe.o 引用它;
# 漏了它 HEAD 上解算器链接报 undefined reference to `ds4_pretok_next`(10-22 回退后重编实撞, 失败的链接还会把旧的解算器删掉)。
v41_amp_run: $(OUT)/amp/v41_amp_run
$(OUT)/amp/v41_amp_solve.o: $(AMP)/v41_amp_solve.cu $(AMP)/v41_amp_diag.inc.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -fmad=false -arch=native -DV41_AMP_NOMAIN -c $< -o $@
$(OUT)/amp/v41_fp_moe.o: $(AMP)/v41_fp_moe.cu $(AMP)/v41_fp_moe.h ../common/young_fp8.h ../common/young_float.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 --use_fast_math -arch=native $(SHARED_INC) -c $< -o $@
$(OUT)/amp/v41_gr_solve.o: $(AMP)/v41_gr_solve.cu $(AMP)/v41_gr_margin.inc.cu ../common/young_fp8.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -fmad=false -arch=native $(SHARED_INC) -c $< -o $@
# 路由偏置侧车的数值件(2026-09-20): 路由重算(与引擎同式); 没有 Python 孪生路, 不需要 -fmad=false
$(OUT)/amp/v41_route_solve.o: $(AMP)/v41_route_solve.cu $(AMP)/v41_route_solve.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -c $< -o $@
# ★依赖必须列全所有 .inc.c 与共用头★(2026-09-13 两次实撞): 漏一项 make 就说"无需做任何事",
# 跑的是旧二进制, 而且不会报错 —— 第一次是判决器(自检照样 PASS), 第二次是这里(新加的 @行号文件
# 写法旧二进制不认识, 报的却是"行段不合法", 查了半天才发现是二进制没换)。
$(OUT)/amp/v41_amp_run.o: $(AMP)/v41_amp_run.c $(AMP)/v41_calib_dump.inc.c $(QZ)/v41_calib.h $(AMP)/v41_gr_run.inc.c $(AMP)/v41_amp_lowrank.inc.c $(AMP)/v41_sft_run.inc.c $(AMP)/v41_margin_solve.inc.c $(AMP)/v41_adv_run.inc.c \
                      $(AMP)/v41_margin_gen.inc.c $(AMP)/v41_fp_bind.inc.c $(AMP)/v41_rb_run.inc.c $(AMP)/v41_route_solve.h \
                      $(AMP)/v41_amp_hook.inc.c $(AMP)/v41_e2e_select.inc.c $(BEN)/anchor_row.h \
                      $(AMP)/v41_fp_moe.h $(AMP)/v41_kl_target.h ../common/young_st41.h ../common/young_quantfmt.h \
                      ../common/young_etgd.h ../common/young_gr_fnv.h ../common/young_gguf.h ../engine/include/young.h ../engine/include/young_v41_api.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -std=c99 -Wall $(SHARED_INC) -I$(CUDA_HOME)/include -c $< -o $@
$(OUT)/amp/v41_q4_ptf1.o: $(AMP)/v41_q4_ptf1.c ../engine/core/core_ptrain.h ../engine/core/core_q4rs.h ../engine/include/young_gpu_bwd.h ../engine/include/young.h ../engine/include/young_v41_api.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -std=c99 -Wall $(SHARED_INC) -c $< -o $@
# 蒸馏靶: -fmad=false 与解算器同旗标(同输入两路必须出同一个数); 链 cublas 与 src/common 的 GGUF 读器/type43 解码
$(OUT)/amp/v41_kl_target.o: $(AMP)/v41_kl_target.cu $(AMP)/v41_kl_target.h ../common/young_gguf.h ../common/young_quantfmt.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -fmad=false -arch=native $(SHARED_INC) -c $< -o $@
# GGUF 读器: 父仓只在 ds4_unit 里直接编它, 没有现成 .o —— 这里自己编一份(同一份源, 不是抄第二份实现)
$(OUT)/amp/young_gguf.o: ../common/young_gguf.c ../common/young_gguf.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -std=c99 -Wall $(SHARED_INC) -c $< -o $@
# bench/anchor_row.o(2026-10-21): 端到端择优的逐位指标与判决器同一份对象
$(OUT)/amp/v41_amp_run: $(OUT)/amp/v41_amp_run.o $(OUT)/amp/v41_q4_ptf1.o $(OUT)/amp/v41_amp_solve.o $(OUT)/amp/v41_fp_moe.o $(OUT)/amp/v41_kl_target.o $(OUT)/amp/v41_gr_solve.o $(OUT)/amp/v41_route_solve.o $(OUT)/amp/young_gguf.o $(OUT)/bench/anchor_row.o
	@mkdir -p $(dir $@)
	@test -f ../build/obj/engine/cuda/young_cuda.o || { echo "★引擎对象缺: 先在仓库根 make cuda-spark★"; exit 1; }
	$(NVCC) -O3 -o $@ $^ $$( $(V41AMP_ENGINE_OBJS_CMD) ) $(QUALITY_LDLIBS) -lcusolver
else
v41_amp_run:
	@echo "v41_amp_run: Linux+CUDA 专属, 本平台跳过"
endif
# zloss_solve: 单层贪心四损失解算器(2026-08-26 用户设计)。$(SHARED_INC) 吃仓库根 ds4_z.c/
# ds4_loss.c(与引擎同一份实现); BLAS 在则开 DQ_BLAS 快路(ds4_z.c 内守卫)。
zloss_solve: $(OUT)/amp/zloss_solve
# ★amp_solve(用户方案B 动态 z 乘性放大器, 四损失口径; 2026-08-26 误删 08-27 还原)★
#   语义 routed ⊙ (1 + U·[tanh(Aᵀφ(x)/s) ⊙ tanh(Vᵀφ(x)/s)]) → zrec "zl.AMPD"(引擎 type9)
AMPSOLVE_INC := $(wildcard $(AMP)/amp_solve_p*.inc.c)
amp_solve: amp_solve.bin
.PHONY: amp_solve.bin
amp_solve.bin: $(AMP)/amp_solve.c $(AMPSOLVE_INC) $(CAL)/npy.c
	@mkdir -p $(OUT)
	$(CC) $(BARE) $(NATIVE) -I$(CAL) -o $(OUT)/amp_solve $(AMP)/amp_solve.c $(CAL)/npy.c -lm -lpthread

# 体积预算 → 逐层档位配置(动态层)。字节账与量化器共用 vq_qc_bytes.h, 不许各抄一份。
rplan_solve: rplan_solve.bin
.PHONY: rplan_solve.bin
rplan_solve.bin: $(QZ)/rplan_solve.c $(QZ)/vq_qc_bytes.h
	@mkdir -p $(OUT)
	$(CC) $(BARE) $(NATIVE) -I$(QZ) -o $(OUT)/rplan_solve $(QZ)/rplan_solve.c -lm

# 路由偏置烘焙: 幂等把 exp_probs_b 设成 [裸态 + α·Δb](首次存 .bias0.bin 快照)。
route_alpha_set: route_alpha_set.bin
.PHONY: route_alpha_set.bin
route_alpha_set.bin: $(AMP)/route_alpha_set.c
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -o $(OUT)/route_alpha_set $< -lm

# DSpark 草稿器对齐(mtp.md M6): 闭式岭 + 秩截断, 吃引擎 --dspark-capture 的取料
dspark_align: dspark_align.bin
.PHONY: dspark_align.bin
dspark_align.bin: $(AMP)/dspark_align.c $(AMP)/linalg_small.c
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -o $(OUT)/dspark_align $(AMP)/dspark_align.c $(AMP)/linalg_small.c -lm -lpthread

# 投机接受率的三个一致率(mtp-1.md M0′(c)): 草稿器↔底座 / 底座↔FP 锚 / 草稿器↔FP 锚。
# 只量到一个数分不清该怪草稿器还是怪量化 —— 09-16 就是拿一个数当依据, 判负两次。
dspark_agree: $(OUT)/bench/dspark_agree
$(OUT)/bench/dspark_agree: $(BEN)/dspark_agree.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm

# 投机调度器的离线陪审团(2026-09-19): 取料(每位置 5 位草稿 + conf) + 真 id 序列 ⇒ 任何策略 × 成本假设的整段 ms/token。
# 调度器常量/冷却步数改一版在 spark 上要跑 3 分钟一趟, 而且歇着的步在线量不到; 这里几毫秒出全表。
dspark_sim: $(OUT)/bench/dspark_sim
$(OUT)/bench/dspark_sim: $(BEN)/dspark_sim.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm

zrec_to_zchain: zrec_to_zchain.bin
.PHONY: zrec_to_zchain.bin
zrec_to_zchain.bin: $(AMP)/zrec_to_zchain.c
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -o $(OUT)/zrec_to_zchain $< -lm -lpthread

ZLOSS_DEPS := $(AMP)/zloss_solve.c $(AMP)/zloss_arms.inc.c $(AMP)/zloss_gate.inc.c $(AMP)/zloss_emit.inc.c $(AMP)/zloss_dynz.inc.c $(AMP)/linalg_small.c $(CAL)/npy.c ../common/young_z.c ../common/young_z.h ../common/young_loss.c ../common/young_loss.h ../common/young_amp_fmt.h
ifeq ($(HAVE_BLAS)-$(CUDA),1-1)
# GPU 路(2026-08-26 提速令"必须用GPU"): gemm/potrf/potrs/QR 走 zlayer_gpu.o(cuBLAS+cuSOLVER)
$(OUT)/amp/zloss_solve: $(ZLOSS_DEPS) $(OUT)/amp/zlayer_gpu.o
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) $(SHARED_INC) -I$(CAL) -DDQ_BLAS -DDQ_CUDA $(BLAS_CFLAGS) -o $@ $(AMP)/zloss_solve.c $(AMP)/linalg_small.c $(CAL)/npy.c $(OUT)/amp/zlayer_gpu.o $(BLAS_LIBS) -lcublas -lcusolver $(CUDA_LIBS) -lm -lpthread
else ifeq ($(HAVE_BLAS),1)
$(OUT)/amp/zloss_solve: $(ZLOSS_DEPS)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) $(SHARED_INC) -I$(CAL) -DDQ_BLAS $(BLAS_CFLAGS) -o $@ $(AMP)/zloss_solve.c $(AMP)/linalg_small.c $(CAL)/npy.c $(BLAS_LIBS) -lm -lpthread
else
$(OUT)/amp/zloss_solve: $(ZLOSS_DEPS)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) $(SHARED_INC) -I$(CAL) -o $@ $(AMP)/zloss_solve.c $(AMP)/linalg_small.c $(CAL)/npy.c -lm -lpthread
endif

teacher_routed: teacher_routed.bin
.PHONY: teacher_routed.bin
teacher_routed.bin: $(AMP)/teacher_routed.c $(CAL)/npy.c $(CAL)/layer_probe.c
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -I$(CAL) -I$(QZ) -o $(OUT)/teacher_routed $(AMP)/teacher_routed.c \
	    $(CAL)/npy.c $(CAL)/layer_probe.c -lm -lpthread

# ---------------------------------------------------------------- calib(校准/验证)
calib_run: calib_run.bin
.PHONY: calib_run.bin
CALIB_RUN_SRC := $(CAL)/calib_run.c $(CAL)/npy.c $(CAL)/hf_read.c $(QZ)/onebit_quant.c \
    $(CAL)/layer_probe.c $(AMP)/hiddenvar_solve.c $(SLV)/solve_perexpert.c $(SLV)/solve_denoise.c \
    $(SLV)/solve_genrf.c $(AMP)/solve_rrr.c $(AMP)/linalg_small.c
calib_run.bin: $(CALIB_RUN_SRC) $(CALIBRUN_INC) $(HVSOLVE_INC) $(RRR_INC) $(HFREAD_INC)
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(CFLAGS) $(NATIVE) $(CPPFLAGS) $(INC) -o $(OUT)/calib_run $(CALIB_RUN_SRC) -lm -pthread

calib_diag: calib_diag.bin
.PHONY: calib_diag.bin
CALIB_DIAG_SRC := $(CAL)/calib_diag.c $(CAL)/npy.c $(CAL)/hf_read.c $(QZ)/onebit_quant.c \
    $(CAL)/layer_probe.c $(AMP)/hiddenvar_solve.c $(AMP)/linalg_small.c
calib_diag.bin: $(CALIB_DIAG_SRC) $(CALIBDIAG_INC) $(HVSOLVE_INC) $(HFREAD_INC)
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(CFLAGS) $(NATIVE) $(CPPFLAGS) $(INC) -o $(OUT)/calib_diag $(CALIB_DIAG_SRC) -lm -pthread

validate_fwd: $(OUT)/calib/validate_fwd
VFWD_SRC := $(CAL)/validate_fwd.c $(CAL)/npy.c $(CAL)/hf_read.c $(CAL)/layer_probe.c \
    $(QZ)/onebit_quant.c $(SLV)/solve_denoise.c $(SLV)/solve_genrf.c $(AMP)/linalg_small.c
$(OUT)/calib/validate_fwd: $(VFWD_SRC) $(VFWD_INC) $(HFREAD_INC)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(NATIVE) $(CPPFLAGS) $(INC) -o $@ $(VFWD_SRC) -lm -pthread

traj_analyze: $(OUT)/calib/traj_analyze
# 源列表显式化: 原配方用 $^ 当源, 加 *.inc.c 依赖后 $^ 会把分片当独立 TU 编译, 必须分开。
TRAJ_SRC := $(CAL)/traj_analyze.c $(CAL)/npy.c $(AMP)/linalg_small.c
$(OUT)/calib/traj_analyze: $(TRAJ_SRC) $(TRAJ_INC)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -I$(CAL) -I$(AMP) -o $@ $(TRAJ_SRC) -lm -lpthread

cap_raw2npy: cap_raw2npy.bin
.PHONY: cap_raw2npy.bin
cap_raw2npy.bin: $(CAL)/cap_raw2npy.c
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -o $(OUT)/cap_raw2npy $< -lm -lpthread

vq_blob_truesize: $(OUT)/calib/vq_blob_truesize
$(OUT)/calib/vq_blob_truesize: $(CAL)/vq_blob_truesize.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm -lpthread

# 旁白小模型转换: Piper VITS 的 .onnx(+ .onnx.json 音素表/默认档) → 自家 GGUF(引擎 src/tts 只认这个); 自带最小 protobuf 读取, 零依赖
.PHONY: onnx_to_gguf
onnx_to_gguf: $(OUT)/tts/onnx_to_gguf
$(OUT)/tts/onnx_to_gguf: tts/onnx_to_gguf.c tts/onnx_pb.h ../common/young_gguf_write.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -D_POSIX_C_SOURCE=200809L -o $@ tts/onnx_to_gguf.c -lm

dump_gguf_meta: dump_gguf_meta.bin
.PHONY: dump_gguf_meta.bin
dump_gguf_meta.bin: $(QZ)/dump_gguf_meta.c
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -o $(OUT)/dump_gguf_meta $< -lm

# ---------------------------------------------------------------- bench(评测/取证)
kl_forensic: $(OUT)/bench/kl_forensic
$(OUT)/bench/kl_forensic: $(BEN)/kl_forensic.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm -lpthread
trace_ladder: $(OUT)/bench/trace_ladder
$(OUT)/bench/trace_ladder: $(BEN)/trace_ladder.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm -lpthread
rec_fidelity: $(OUT)/bench/rec_fidelity
$(OUT)/bench/rec_fidelity: $(BEN)/rec_fidelity.c $(CAL)/npy.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -I$(CAL) -o $@ $(BEN)/rec_fidelity.c $(CAL)/npy.c -lm -lpthread

pubbench: $(OUT)/bench/pubbench
$(OUT)/bench/pubbench: $(BEN)/pubbench.c $(PUBBENCH_INC)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< $(CURL_FLAGS) -lz -lm -lpthread

pubbench_extract_test: $(OUT)/bench/gates/pubbench_extract_test
$(OUT)/bench/gates/pubbench_extract_test: $(BEN)/gates/pubbench_extract_test.c $(BEN)/pubbench.c $(PUBBENCH_INC)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -o $@ $(BEN)/gates/pubbench_extract_test.c $(CURL_FLAGS) -lz -lm -lpthread

vq_merge_v4: $(OUT)/quantize/vq_merge_v4
$(OUT)/quantize/vq_merge_v4: $(QZ)/vq_merge_v4.c $(VQMERGE_INC)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $< -lm

go2b_parity: $(OUT)/quantize/go2b_parity
$(OUT)/quantize/go2b_parity: $(QZ)/go2b_parity.c $(QZ)/onebit_quant.h $(QZ)/go2b_qc.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -ffast-math -I$(QZ) $(BLAS_CFLAGS) -o $@ $(QZ)/go2b_parity.c $(BLAS_LIBS) -lm -lpthread

vq2q2k_probe: $(OUT)/quantize/vq2q2k_probe
$(OUT)/quantize/vq2q2k_probe: $(QZ)/vq2q2k_probe.c $(QZ)/quants.c $(QUANTS_INC) $(QZ)/onebit_quant.c
	@mkdir -p $(dir $@)
	$(CC) $(BARE) $(NATIVE) -o $@ $(QZ)/vq2q2k_probe.c $(QZ)/quants.c $(QZ)/onebit_quant.c -lm -lpthread

# vq_em: GPU-EM 码本精修, Linux+CUDA 专属(st_bridge.c 桥接 st_read)。
# gemm_fp4_ceiling: speed.md S0 探针(窄精度 GEMM 天花板)。不进 bench 全目标 —— 它要 GB10 实机,
# 且只在速度战役起跑时跑一次; Mac 上没有 cuBLASLt 的 FP4 路。
ifeq ($(UNAME_S)-$(CUDA),Linux-1)
$(OUT)/gemm_fp4_ceiling: $(BEN)/gemm_fp4_ceiling.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -o $@ $< -lcublasLt -lcublas
else
gemm_fp4_ceiling:
	@echo "gemm_fp4_ceiling: Linux+CUDA 专属(cuBLASLt FP4), 本平台跳过"
endif

ifeq ($(UNAME_S)-$(CUDA),Linux-1)
vq_em: vq_em.bin
.PHONY: vq_em.bin
vq_em.bin: $(QZ)/vq_em.cu $(QZ)/st_bridge.c
	@mkdir -p $(dir $@) $(OUT)
	$(NVCC) -O3 -arch=native -c $(QZ)/vq_em.cu -o $(OUT)/quantize/vq_em.o
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) $(NATIVE) -c $(QZ)/st_bridge.c -o $(OUT)/quantize/st_bridge.o
	@mkdir -p $(dir $@) $(OUT)
	$(CC) $(BARE) -o $(OUT)/vq_em $(OUT)/quantize/vq_em.o $(OUT)/quantize/st_bridge.o $(CUDA_LIBS) -lcublas -lm -lpthread
else
vq_em:
	@echo "vq_em: Linux+CUDA 专属(GPU-EM), 本平台跳过"
endif

# v41_quantize: V4.1 量化器(routed 专家 VQ + 骨架 FP4 + safetensors 落盘), Linux+CUDA 专属。
# libv41vq.so 是教师端(v41_teacher.py)解码 VQ 产物用的 —— 与量化器链的是【同一个 v41_vq.o】,
# 解码核只有一份, 量化器报的残差就是教师端读到的残差。-fmad=false 与 09-11 起的 judge 路同旗标。
V41_DQH := $(QZ)/v41_dq.cuh ../common/young_fp8.h ../common/young_float.h
ifeq ($(UNAME_S)-$(CUDA),Linux-1)
v41_quantize: $(OUT)/quantize/v41_quantize $(OUT)/quantize/libv41vq.so
$(OUT)/quantize/v41_vq.o: $(QZ)/v41_vq.cu $(V41_DQH) $(QZ)/v41_vq_rate.h $(QZ)/v41_vq_rate.inc.cu $(QZ)/v41_vq_pool.inc.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -fmad=false $(SHARED_INC) -Xcompiler -fPIC -c $< -o $@
$(OUT)/quantize/v41_fp4.o: $(QZ)/v41_fp4.cu $(V41_DQH)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -fmad=false $(SHARED_INC) -Xcompiler -fPIC -c $< -o $@
# 骨架 q4_K(2026-09-19): 编码复用 quants.c 的唯一生产实现(零语料, imatrix=NULL), 解码是本文件的 GPU 核。
# quants 要 -fPIC 单独编一份: libv41vq.so 里带着 v41_q4k.o, 它引用 ds4q_quantize_chunk。
$(OUT)/quantize/v41_q4k.o: $(QZ)/v41_q4k.cu $(V41_DQH) $(QZ)/quants.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -fmad=false $(SHARED_INC) -Xcompiler -fPIC -c $< -o $@
$(OUT)/quantize/quants_pic.o: $(QZ)/quants.c $(QUANTS_INC) $(QZ)/quants.h $(QZ)/onebit_quant.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -fPIC -c $< -o $@
# quants.c 的 ds4q_row_size/quantize_chunk 会调 go1b_*(TQ1_0 那一族), 缺它链不上
$(OUT)/quantize/onebit_pic.o: $(QZ)/onebit_quant.c $(QZ)/onebit_quant.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -fPIC -c $< -o $@
# 校准列权(2026-09-20 深夜): 只进量化器, 不进 libv41vq.so —— 它引用 cuBLAS, 塞进 .so 会让教师端 ctypes 加载多一个依赖。
$(OUT)/quantize/v41_calib.o: $(QZ)/v41_calib.cu $(V41_DQH) $(QZ)/v41_calib.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -fmad=false $(SHARED_INC) -c $< -o $@
# 级 2 误差反馈(2026-09-21): cuSOLVER 的 potrf/potri, 同样只进量化器
$(OUT)/quantize/v41_ef.o: $(QZ)/v41_ef.cu $(V41_DQH) $(QZ)/v41_ef.h $(QZ)/v41_calib.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -arch=native -fmad=false $(SHARED_INC) -c $< -o $@
V41Q_OBJS := $(OUT)/quantize/v41_vq.o $(OUT)/quantize/v41_fp4.o $(OUT)/quantize/v41_q4k.o $(OUT)/quantize/quants_pic.o $(OUT)/quantize/onebit_pic.o $(OUT)/quantize/v41_calib.o $(OUT)/quantize/v41_ef.o
$(OUT)/quantize/libv41vq.so: $(OUT)/quantize/v41_vq.o $(OUT)/quantize/v41_q4k.o $(OUT)/quantize/quants_pic.o $(OUT)/quantize/onebit_pic.o
	@mkdir -p $(dir $@)
	$(NVCC) -shared -o $@ $^
$(OUT)/quantize/v41_quantize: $(QZ)/v41_quantize.c $(QZ)/v41_quantize_cli.inc.c $(QZ)/v41_shcb.inc.c ../common/young_st41.h $(QZ)/v41_st_write.h $(QZ)/v41_calib.h $(QZ)/v41_ef.h $(QZ)/v41_vq_rate.h $(V41Q_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -o $@ $(QZ)/v41_quantize.c $(V41Q_OBJS) $(CUDA_LIBS) -lcublas -lcusolver -lm -lpthread
else
v41_quantize:
	@echo "v41_quantize: Linux+CUDA 专属, 本平台跳过"
endif
# 逐专家位宽分配表(2026-09-21): 纯 C 读 HF 原始权重算 Σw² 反注水分配, 零语料。任何平台都能编(Mac 编的二进制不同步, 见 sync_spark.sh)
v41_nc_alloc: $(OUT)/quantize/v41_nc_alloc
$(OUT)/quantize/v41_nc_alloc: $(QZ)/v41_nc_alloc.c ../common/young_st41.h ../common/young_fp8.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -O2 -o $@ $< -lm -lpthread

# V4.1 量化目录(safetensors) → 单 GGUF 转换器(纯 C, 无 CUDA; 格式基元全走 ../src/common)
.PHONY: v41_to_gguf qwen4_ple_pack qwen4_to_gguf qwen4_quantize
v41_to_gguf: $(OUT)/quantize/v41_to_gguf
$(OUT)/quantize/v41_to_gguf: $(QZ)/v41_to_gguf.c $(QZ)/v41_to_gguf_vq3.inc.c $(QZ)/v41_to_gguf_mtp.inc.c $(QZ)/v41_to_gguf_tok.inc.c $(QZ)/v41_to_gguf_vision.inc.c $(QZ)/v41_cfg.h $(QZ)/v41_vq3_bits.c ../common/young_st41.h ../common/young_gguf_write.h ../common/young_quantfmt.c ../common/young_fp8.h ../common/young_float.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -D_POSIX_C_SOURCE=200809L $(SHARED_INC) -o $@ $(QZ)/v41_to_gguf.c ../common/young_quantfmt.c -lm

qwen4_ple_pack: $(OUT)/quantize/qwen4_ple_pack
$(OUT)/quantize/qwen4_ple_pack: $(QZ)/qwen4_ple_pack.c ../common/young_engram4.h ../common/young_st41.h ../common/young_float.h ../common/young_fp8.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -D_POSIX_C_SOURCE=200809L $(SHARED_INC) -o $@ $(QZ)/qwen4_ple_pack.c -lm -lpthread

qwen4_to_gguf: $(OUT)/quantize/qwen4_to_gguf
$(OUT)/quantize/qwen4_to_gguf: $(QZ)/qwen4_to_gguf.c $(QZ)/qwen4_to_gguf_meta.inc.c $(QZ)/qwen4_to_gguf_vision.inc.c $(QZ)/qwen4_cfg.h $(QZ)/v41_to_gguf_vq3.inc.c $(QZ)/qwen4_to_gguf_vq4.inc.c $(QZ)/v41_vq3_bits.c ../common/young_st41.h ../common/young_gguf_write.h ../common/young_quantfmt.c ../common/young_fp8.h ../common/young_float.h
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -D_POSIX_C_SOURCE=200809L $(SHARED_INC) -o $@ $(QZ)/qwen4_to_gguf.c ../common/young_quantfmt.c -lm

ifeq ($(UNAME_S)-$(CUDA),Linux-1)
qwen4_quantize: $(OUT)/quantize/qwen4_quantize
$(OUT)/quantize/qwen4_quantize: $(QZ)/qwen4_quantize.c ../common/young_st41.h $(QZ)/v41_st_write.h $(QZ)/v41_vq_rate.h $(V41Q_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(BARE) -std=c99 -Wall -o $@ $(QZ)/qwen4_quantize.c $(V41Q_OBJS) $(CUDA_LIBS) -lcublas -lcusolver -lm -lpthread
else
qwen4_quantize:
	@echo "qwen4_quantize: Linux+CUDA only"
endif

# ---------------------------------------------------------------- 自测(11 项, 纯 C 无模型)
# ★真层单元针: 编译参数与 young_quant_run 逐项相同★(铁律 2026-08-28 "单测和生产一套代码")
# 手拼参数是错误之源(实撞: 漏 -DDQ_BLAS 走标量路 / 漏 BLAS_CFLAGS 报 CblasRowMajor 未定义 /
# 漏 -lstdc++ 报 __cxa_guard_acquire)。这条规则直接复用 young_quant_run 的那套。
dsq_units_gpu: $(OUT)/quantize/vq_gpu.o
	@mkdir -p $(BUILD)
	$(CC) $(DSQR_FLAGS) $(if $(filter 1,$(HAVE_BLAS)),-DDQ_BLAS -DDS4QUANT_OPENBLAS $(BLAS_CFLAGS)) \
	    -DDSQ_UNITS_TEST -DDS4QUANT_CUDA -I$(CUDA_HOME)/include \
	@mkdir -p $(dir $@) $(OUT)
	    -o $(BUILD)/dsq_units_gpu $(AMP)/dsq_units.c $(OUT)/quantize/vq_gpu.o \
	    $(CUDA_LIBS) -lcublas -lstdc++ $(BLAS_LIBS) -lm -lpthread

tools-test:
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DGO1B_TEST    $(QZ)/onebit_quant.c -o $(BUILD)/onebit_test -lm && $(BUILD)/onebit_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DLINALG_TEST  $(AMP)/linalg_small.c -o $(BUILD)/linalg_test -lm && $(BUILD)/linalg_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) $(if $(filter 1,$(HAVE_BLAS)),-DDQ_BLAS -DDS4QUANT_OPENBLAS $(BLAS_CFLAGS)) -DDSQ_UNITS_TEST $(AMP)/dsq_units.c -o $(BUILD)/dsq_units_test $(BLAS_LIBS) -lpthread -lm && $(BUILD)/dsq_units_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DPROBE_TEST   $(CAL)/layer_probe.c  -o $(BUILD)/probe_test  -lpthread -lm && $(BUILD)/probe_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DHVSOLVE_TEST $(AMP)/hiddenvar_solve.c $(AMP)/linalg_small.c -o $(BUILD)/hv_test -lm && $(BUILD)/hv_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DNPY_TEST     $(CAL)/npy.c -o $(BUILD)/npy_test -lm && $(BUILD)/npy_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DHFREAD_TEST  $(CAL)/hf_read.c -o $(BUILD)/hfread_test -lm && $(BUILD)/hfread_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DPEREXPERT_TEST $(SLV)/solve_perexpert.c $(AMP)/linalg_small.c -o $(BUILD)/perexpert_test -lm && $(BUILD)/perexpert_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DCALIBDIAG_TEST $(CAL)/calib_diag.c $(AMP)/hiddenvar_solve.c $(AMP)/linalg_small.c -o $(BUILD)/calibdiag_test -lm -pthread && $(BUILD)/calibdiag_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DRRR_TEST     $(AMP)/solve_rrr.c $(AMP)/hiddenvar_solve.c $(AMP)/linalg_small.c -o $(BUILD)/rrr_test -lm -pthread && $(BUILD)/rrr_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DV41_VQ3_TEST $(QZ)/v41_vq3_bits.c -o $(BUILD)/vq3_bits_test -lm && $(BUILD)/vq3_bits_test
	$(CC) $(CFLAGS) $(NATIVE) $(INC) -DPOSTTRAIN_REWARD_TEST $(BEN)/posttrain_reward.c -o $(BUILD)/posttrain_reward_test -lm && $(BUILD)/posttrain_reward_test

# 旧名别名(保留一版, 下一轮清)
go-onebit-test: tools-test

# ---------------------------------------------------------------- quality-score
# 父仓引擎对象已从 ds4.o/ds4_metal.o 裂成对象群(src/core|dist|metal + 根杂件): 先让父仓
# 把对象建出来(make -C .. ds4), 再在配方期用 shell find 收集 —— 解析期 $(wildcard) 会在
# 对象未生成时展空, 别改回去。
quality-score:
	$(MAKE) -C .. young-cli
	@mkdir -p $(OUT)/bench/quality-testing
	$(QUALITY_LINK) -o $(OUT)/bench/quality-testing/score_official $(QT)/score_official.c \
	    $$( $(QUALITY_OBJS_CMD) ) $(QUALITY_LDLIBS)

clean:
	rm -rf $(OUT)
