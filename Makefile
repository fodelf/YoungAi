CC ?= cc
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
NATIVE_CPU_FLAG ?= -mcpu=native
MACOS_MIN_VER ?= 13.0
MACOS_MIN_FLAG := -mmacosx-version-min=$(MACOS_MIN_VER)
else
NATIVE_CPU_FLAG ?= -march=native
MACOS_MIN_FLAG :=
endif

# 统一构建输出目录(根目录与源码树零产物残留)
BUILD     := build
BIN       := $(BUILD)/bin
OBJ       := $(BUILD)/obj
TBIN      := $(BUILD)/tests
TOOLS_BIN := $(BUILD)/tools

INC_FLAGS := -I. -Iengine/include -Icommon -Icommon/webfetch -Icommon/third_party

DEBUG_FLAGS ?= -g
CFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) $(MACOS_MIN_FLAG) -Wall -Wextra -std=c99 $(INC_FLAGS)
OBJCFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) $(MACOS_MIN_FLAG) -Wall -Wextra -fobjc-arc -fno-common $(INC_FLAGS)

LDLIBS ?= -lm -pthread
ifeq ($(UNAME_S),Darwin)
LDLIBS += -framework IOKit -framework CoreFoundation
else
LDLIBS += -ldl
endif

# ----------------------------------------------------------------------------
# 源文件与对象文件映射(全部落入 build/obj/...)
# ----------------------------------------------------------------------------
METAL_SRCS      := $(wildcard engine/metal/shaders/*.metal)
METAL_OBJC_SRCS := $(wildcard engine/metal/*.m)
METAL_OBJS      := $(patsubst %.m,$(OBJ)/%.o,$(METAL_OBJC_SRCS))

DIST_SRCS := engine/dist/dist_util.c engine/dist/dist_transport.c engine/dist/dist_framing.c \
    engine/dist/dist_tp.c engine/dist/dist_wire.c engine/dist/dist_reg.c \
    engine/dist/dist_coord_route.c engine/dist/dist_coord_dispatch.c engine/dist/dist_coord_eval.c \
    engine/dist/dist_coord_gen.c engine/dist/dist_prefill_pipe.c engine/dist/dist_prefill.c \
    engine/dist/dist_coord_recover.c engine/dist/dist_coord_ctl.c engine/dist/dist_kv_snapshot.c \
    engine/dist/dist_payload.c engine/dist/dist_coord_kv.c engine/dist/dist_coord_session.c \
    engine/dist/dist_coord_main.c engine/dist/dist_worker_loop.c engine/dist/dist_worker_route.c \
    engine/dist/dist_worker_fwd.c engine/dist/dist_worker_kv.c engine/dist/dist_worker_exec.c \
    engine/dist/dist_worker_prefetch.c engine/dist/dist_worker_main.c engine/dist/dist_cli.c \
    engine/dist/dist_cli_check.c engine/dist/dist_rfetch.c
DIST_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(DIST_SRCS))

EVAL_SRCS     := $(wildcard engine/eval/*.c)
EVAL_OBJS     := $(patsubst %.c,$(OBJ)/%.o,$(EVAL_SRCS))
EVAL_CPU_OBJS := $(patsubst %.c,$(OBJ)/%_cpu.o,$(EVAL_SRCS))

BENCH_SRCS     := $(wildcard engine/bench/*.c)
BENCH_OBJS     := $(patsubst %.c,$(OBJ)/%.o,$(BENCH_SRCS))
BENCH_CPU_OBJS := $(patsubst %.c,$(OBJ)/%_cpu.o,$(BENCH_SRCS))

CLI_SRCS     := $(wildcard engine/cli/*.c)
CLI_OBJS     := $(patsubst %.c,$(OBJ)/%.o,$(CLI_SRCS))
CLI_CPU_OBJS := $(patsubst %.c,$(OBJ)/%_cpu.o,$(CLI_SRCS))

KV_SRCS := $(wildcard engine/kv/*.c)
KV_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(KV_SRCS))

SERVER_SRCS      := $(wildcard engine/server/*.c)
SERVER_OBJS      := $(patsubst %.c,$(OBJ)/%.o,$(SERVER_SRCS))
SERVER_TEST_OBJS := $(patsubst %.c,$(OBJ)/%_test.o,$(SERVER_SRCS))
SERVER_CPU_OBJS  := $(patsubst %.c,$(OBJ)/%_cpu.o,$(SERVER_SRCS))
SERVER_HDRS      := engine/server/server_internal.h engine/server/server_types.h engine/server/server_types2.h engine/server/server_monitor.h

SERVER_TESTS_SRCS := $(wildcard tests/engine/server_tests_*.c)
SERVER_TESTS_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(SERVER_TESTS_SRCS))

TESTS_SRCS := $(wildcard tests/engine/t_*.c)
TESTS_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(TESTS_SRCS))

CORE_ENGINE_SRCS     := $(wildcard engine/core/*.c)
CORE_ENGINE_OBJS     := $(patsubst %.c,$(OBJ)/%.o,$(CORE_ENGINE_SRCS))
CORE_ENGINE_CPU_OBJS := $(patsubst %.c,$(OBJ)/%_cpu.o,$(CORE_ENGINE_SRCS))

COMMON_FMT_SRCS := common/young_quantfmt.c common/young_json.c common/young_pretok.c common/young_pretok_qwen4.c common/young_sha256.c
COMMON_FMT_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(COMMON_FMT_SRCS))

WEB_SRCS := $(wildcard common/webfetch/*.c)
WEB_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(WEB_SRCS))

AGENT_SRCS     := $(sort $(wildcard engine/agent/*.c))
AGENT_OBJS     := $(patsubst %.c,$(OBJ)/%.o,$(AGENT_SRCS))
AGENT_CPU_OBJS := $(patsubst %.c,$(OBJ)/%_cpu.o,$(AGENT_SRCS))
AGENT_HDRS     := engine/agent/agent_internal.h engine/agent/agent_types.h engine/include/young.h engine/include/young_distributed.h engine/include/young_kvstore.h common/webfetch/young_web.h common/third_party/linenoise.h

# 客户端 / 工作台 / 助理模块(在依赖它们的规则之前展开)
ASST_SRCS := $(sort $(wildcard client/assistant/*.c) $(wildcard client/assistant/tools/*.c))
ASST_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(ASST_SRCS))

SANDBOX_SRCS := $(sort $(wildcard client/sandbox/*.c))
SANDBOX_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(SANDBOX_SRCS))

SKILL_OBJS := $(OBJ)/client/skill/skill.o $(OBJ)/client/skill/skill_seed.o

PUSH_SRCS := $(sort $(wildcard client/modules/push/*.c))
PUSH_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(PUSH_SRCS))

DB_SRCS := $(sort $(wildcard client/modules/db/*.c))
DB_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(DB_SRCS))

OFFICE_SRCS := $(sort $(wildcard client/modules/office/*.c))
OFFICE_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(OFFICE_SRCS))

IMAGE_SRCS := $(sort $(wildcard client/modules/image/*.c))
IMAGE_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(IMAGE_SRCS))

VIDEO_SRCS := $(sort $(wildcard client/modules/video/*.c))
VIDEO_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(VIDEO_SRCS))

TTS_SRCS := $(sort $(wildcard client/modules/tts/*.c))
TTS_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(TTS_SRCS))
TTS_LINK := $(TTS_OBJS) $(OBJ)/common/young_gguf.o $(OBJ)/common/young_quantfmt.o

MODEL_SRCS := client/model/model_api.c client/model/model_train_runs.c client/model/model_proc.c \
              client/model/model_catalog.c client/model/model_plugins.c client/model/model_child.c \
              client/model/model_serve.c client/model/model_train_job.c client/model/model_train_pick.c \
              client/model/model_train_results.c client/model/model_hw.c client/model/model_asr.c
MODEL_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(MODEL_SRCS))
MODEL_CLIENT_OBJS := $(OBJ)/client/model/model_llm.o

STUDIO_AUTH_SRCS := client/studio/studio_auth.c client/studio/studio_keys.c client/studio/studio_rl.c \
                    client/studio/studio_rl_scan.c client/studio/studio_rl_visit.c common/young_sha256.c
STUDIO_AUTH_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(STUDIO_AUTH_SRCS))

STUDIO_NET_SRCS := client/studio/studio_net.c client/studio/studio_phone.c client/studio/studio_desktop.c client/studio/studio_exec.c \
                   client/studio/studio_frp.c client/studio/studio_frps.c client/studio/studio_sshtun.c \
                   client/studio/studio_tunnel.c client/studio/studio_cert.c
STUDIO_NET_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(STUDIO_NET_SRCS))

STUDIO_ENTRY_SRCS := client/studio/studio_main.c client/studio/studio_http.c client/studio/studio_proxy.c
STUDIO_ENTRY_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(STUDIO_ENTRY_SRCS))

# 语音识别(ASR)与点提示分割(Seg)
ASR_SRCS     := $(wildcard engine/multimodal/asr/*.c)
ASR_OBJS     := $(patsubst %.c,$(OBJ)/%.o,$(ASR_SRCS))
ASR_CPU_OBJS := $(patsubst %.c,$(OBJ)/%_cpu.o,$(ASR_SRCS))

MM_SRCS      := engine/multimodal/young_multimodal.c engine/multimodal/young_spatial.c engine/multimodal/young_css.c
MM_OBJS      := $(patsubst %.c,$(OBJ)/%.o,$(MM_SRCS))
SIDECAR_OBJS := $(OBJ)/engine/sidecar/young_zchain.o $(OBJ)/engine/sidecar/young_zfinetune.o \
                $(OBJ)/common/young_z.o $(OBJ)/common/young_loss.o
MODULE_OBJS  := $(OBJ)/common/young_z.o $(OBJ)/common/young_loss.o $(OBJ)/common/young_posttrain.o

LINENOISE_OBJ := $(OBJ)/common/third_party/linenoise.o
RAX_OBJ       := $(OBJ)/common/third_party/rax.o

ifeq ($(UNAME_S),Darwin)
METAL_LDLIBS := $(LDLIBS) -framework Foundation -framework Metal -framework Accelerate
CORE_OBJS     = $(CORE_ENGINE_OBJS) $(COMMON_FMT_OBJS) $(OBJ)/engine/sidecar/young_corr.o $(SIDECAR_OBJS) $(MM_OBJS) $(DIST_OBJS) $(METAL_OBJS)
CPU_CORE_OBJS = $(CORE_ENGINE_CPU_OBJS) $(COMMON_FMT_OBJS) $(OBJ)/engine/sidecar/young_corr_cpu.o $(SIDECAR_OBJS) $(MM_OBJS) $(DIST_OBJS)
else
CFLAGS += -D_GNU_SOURCE -fno-finite-math-only
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?=
ifneq ($(strip $(CUDA_ARCH)),)
NVCC_ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif
NVCCFLAGS ?= -O3 -g -lineinfo --use_fast_math $(NVCC_ARCH_FLAGS) -Xcompiler $(NATIVE_CPU_FLAG) -Xcompiler -pthread $(INC_FLAGS) -default-stream per-thread
CORE_OBJS     = $(CORE_ENGINE_OBJS) $(COMMON_FMT_OBJS) $(OBJ)/engine/sidecar/young_corr.o $(SIDECAR_OBJS) $(MM_OBJS) $(DIST_OBJS) $(OBJ)/engine/cuda/young_cuda.o
CPU_CORE_OBJS = $(CORE_ENGINE_CPU_OBJS) $(COMMON_FMT_OBJS) $(OBJ)/engine/sidecar/young_corr_cpu.o $(SIDECAR_OBJS) $(MM_OBJS) $(DIST_OBJS)
CUDA_LDLIBS ?= -lm -ldl -Xcompiler -pthread -L$(CUDA_HOME)/targets/sbsa-linux/lib -L$(CUDA_HOME)/lib64 -lcudart -lcublas -lcublasLt
METAL_LDLIBS := $(LDLIBS)
endif

.PHONY: all help engine client quant modules clean test linecount cpu \
        cuda cuda-spark cuda-generic cuda-fatbin cuda-regression win-all e0 asst-e2e \
        young young-studio young-server young-cli young-agent young-bench young-eval young-seg young-phone \
        engram-pack-fp4 gen-mini-v41 zsolve mm-ui mm-ocr

ifeq ($(UNAME_S),Darwin)
all: engine client modules

help:
	@echo "YoungAi build targets (all outputs in build/):"
	@echo "  make              Build Metal engine + client into build/bin/"
	@echo "  make engine       Build young-cli, young-server, young-bench, young-eval, young-agent, young-seg"
	@echo "  make client       Build young (desktop WebView) and young-studio (workbench)"
	@echo "  make quant        Build offline quantization toolchain (build/quant/)"
	@echo "  make cpu          Build CPU-only engine binaries into build/bin/"
	@echo "  make win-all      Cross-compile Windows .exe binaries into build/bin/"
	@echo "  make test         Build and run tests (build/tests/) + linecount guard"
	@echo "  make clean        Remove build/"

engine: $(BIN)/young-cli $(BIN)/young-server $(BIN)/young-bench $(BIN)/young-eval $(BIN)/young-agent $(BIN)/young-seg
client: $(BIN)/young $(BIN)/young-studio $(BIN)/young-skydive-hud

$(BIN)/young-cli: $(CLI_OBJS) $(LINENOISE_OBJ) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

$(BIN)/young-server: $(SERVER_OBJS) $(KV_OBJS) $(RAX_OBJ) $(MODEL_OBJS) $(ASR_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

$(BIN)/young-bench: $(BENCH_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

$(BIN)/young-eval: $(EVAL_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

$(BIN)/young-agent: $(AGENT_OBJS) $(WEB_OBJS) $(KV_OBJS) $(LINENOISE_OBJ) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

$(TOOLS_BIN)/mm-ui: engine/multimodal/swift/mm_ui.swift
	@mkdir -p $(dir $@)
	swiftc -O $< -o $@

$(TOOLS_BIN)/mm-ocr: engine/multimodal/swift/mm_ocr.swift
	@mkdir -p $(dir $@)
	swiftc -O $< -o $@

mm-ui: $(TOOLS_BIN)/mm-ui
mm-ocr: $(TOOLS_BIN)/mm-ocr

cpu: $(CLI_CPU_OBJS) $(SERVER_CPU_OBJS) $(MODEL_OBJS) $(ASR_CPU_OBJS) $(BENCH_CPU_OBJS) $(EVAL_CPU_OBJS) $(AGENT_CPU_OBJS) $(WEB_OBJS) $(KV_OBJS) $(LINENOISE_OBJ) $(RAX_OBJ) $(CPU_CORE_OBJS)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) -o $(BIN)/young-cli $(CLI_CPU_OBJS) $(LINENOISE_OBJ) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-server $(SERVER_CPU_OBJS) $(KV_OBJS) $(RAX_OBJ) $(MODEL_OBJS) $(ASR_CPU_OBJS) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-bench $(BENCH_CPU_OBJS) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-eval $(EVAL_CPU_OBJS) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-agent $(AGENT_CPU_OBJS) $(WEB_OBJS) $(KV_OBJS) $(LINENOISE_OBJ) $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression:
	@echo "cuda-regression requires a CUDA build"
else
all: help

help:
	@echo "YoungAi build targets (all outputs in build/):"
	@echo "  make cuda-generic        Build CUDA engine + client (-arch=native)"
	@echo "  make cuda-spark          Alias of cuda-generic"
	@echo "  make cuda CUDA_ARCH=sm_N Build CUDA with an explicit nvcc -arch value"
	@echo "  make quant               Build offline quantization toolchain (build/quant/)"
	@echo "  make cpu                 Build CPU-only engine binaries into build/bin/"
	@echo "  make win-all             Cross-compile Windows .exe binaries into build/bin/"
	@echo "  make test                Build and run tests"
	@echo "  make clean               Remove build/"

engine: $(BIN)/young-cli $(BIN)/young-server $(BIN)/young-bench $(BIN)/young-eval $(BIN)/young-agent $(BIN)/young-seg
client: $(BIN)/young $(BIN)/young-studio $(BIN)/young-phone

cuda-generic:
	$(MAKE) -B engine client CUDA_ARCH=native

cuda-spark: cuda-generic

cuda-fatbin:
	$(MAKE) -B $(BIN)/young-cli $(BIN)/young-server $(TBIN)/young_test engram-pack-fp4 gen-mini-v41 \
	    CUDA_ARCH= NATIVE_CPU_FLAG=-march=x86-64-v3 DEBUG_FLAGS= \
	    NVCC_ARCH_FLAGS="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90" \
	    NVCCFLAGS="-O3 --use_fast_math -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 -Xcompiler -march=x86-64-v3 -Xcompiler -pthread $(INC_FLAGS) -default-stream per-thread"

cuda:
	@if [ -z "$(strip $(CUDA_ARCH))" ]; then \
		echo "error: specify CUDA_ARCH, for example: make cuda CUDA_ARCH=sm_120"; \
		exit 2; \
	fi
	$(MAKE) -B $(BIN)/young-cli $(BIN)/young-server $(BIN)/young-bench $(BIN)/young-eval $(BIN)/young-agent CUDA_ARCH="$(CUDA_ARCH)"

$(BIN)/young-cli: $(CLI_OBJS) $(LINENOISE_OBJ) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

$(BIN)/young-server: $(SERVER_OBJS) $(KV_OBJS) $(RAX_OBJ) $(MODEL_OBJS) $(ASR_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

$(BIN)/young-bench: $(BENCH_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

$(BIN)/young-eval: $(EVAL_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

$(BIN)/young-agent: $(AGENT_OBJS) $(WEB_OBJS) $(KV_OBJS) $(LINENOISE_OBJ) $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

cpu: $(CLI_CPU_OBJS) $(SERVER_CPU_OBJS) $(MODEL_OBJS) $(ASR_CPU_OBJS) $(BENCH_CPU_OBJS) $(EVAL_CPU_OBJS) $(AGENT_CPU_OBJS) $(WEB_OBJS) $(KV_OBJS) $(LINENOISE_OBJ) $(RAX_OBJ) $(CPU_CORE_OBJS)
	@mkdir -p $(BIN)
	$(CC) $(CFLAGS) -o $(BIN)/young-cli $(CLI_CPU_OBJS) $(LINENOISE_OBJ) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-server $(SERVER_CPU_OBJS) $(KV_OBJS) $(RAX_OBJ) $(MODEL_OBJS) $(ASR_CPU_OBJS) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-bench $(BENCH_CPU_OBJS) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-eval $(EVAL_CPU_OBJS) $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o $(BIN)/young-agent $(AGENT_CPU_OBJS) $(WEB_OBJS) $(KV_OBJS) $(LINENOISE_OBJ) $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression: $(TBIN)/cuda_long_context_smoke $(TBIN)/cuda_sample_selftest
	$(TBIN)/cuda_long_context_smoke
	$(TBIN)/cuda_sample_selftest
endif

# 便捷别名(实际产物都在 build/bin/)
young:        $(BIN)/young
young-studio: $(BIN)/young-studio
young-server: $(BIN)/young-server
young-cli:    $(BIN)/young-cli
young-agent:  $(BIN)/young-agent
young-bench:  $(BIN)/young-bench
young-eval:   $(BIN)/young-eval
young-seg:    $(BIN)/young-seg
ifneq ($(UNAME_S),Darwin)
young-phone:  $(BIN)/young-phone
endif
quant:
	$(MAKE) -C quant all

# ----------------------------------------------------------------------------
# common/ 与 engine/ 对象编译规则
# ----------------------------------------------------------------------------
$(OBJ)/common/%.o: common/%.c $(wildcard common/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/common/webfetch/%.o: common/webfetch/%.c common/webfetch/web_internal.h common/webfetch/young_web.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(RAX_OBJ): common/third_party/rax.c common/third_party/rax.h common/third_party/rax_malloc.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(LINENOISE_OBJ): common/third_party/linenoise.c common/third_party/linenoise.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/core/%.o: engine/core/%.c $(wildcard engine/core/*.h) $(wildcard engine/include/*.h) engine/multimodal/young_multimodal.h engine/multimodal/young_spatial.h engine/multimodal/young_css.h engine/sidecar/young_zchain.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/core/%_cpu.o: engine/core/%.c $(wildcard engine/core/*.h) $(wildcard engine/include/*.h) engine/multimodal/young_multimodal.h engine/multimodal/young_spatial.h engine/multimodal/young_css.h engine/sidecar/young_zchain.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/sidecar/young_corr.o: engine/sidecar/young_corr.c engine/include/young_internal.h engine/include/young.h engine/include/young_gpu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/sidecar/young_corr_cpu.o: engine/sidecar/young_corr.c engine/include/young_internal.h engine/include/young.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/sidecar/%.o: engine/sidecar/%.c $(wildcard engine/sidecar/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/multimodal/%.o: engine/multimodal/%.c $(wildcard engine/multimodal/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/multimodal/asr/%.o: engine/multimodal/asr/%.c engine/multimodal/asr/young_asr.h engine/multimodal/asr/asr_internal.h engine/include/young_gpu_asr.h common/young_st41.h common/young_json.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/multimodal/asr/%_cpu.o: engine/multimodal/asr/%.c engine/multimodal/asr/young_asr.h engine/multimodal/asr/asr_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/cli/%.o: engine/cli/%.c engine/cli/cli_internal.h engine/include/young.h engine/include/young_distributed.h common/third_party/linenoise.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/cli/%_cpu.o: engine/cli/%.c engine/cli/cli_internal.h engine/include/young.h engine/include/young_distributed.h common/third_party/linenoise.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(DIST_OBJS): $(OBJ)/%.o: %.c engine/dist/dist_internal.h engine/dist/dist_proto.h engine/dist/dist_state.h engine/include/young_distributed.h engine/include/young.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

SERVER_DEP_HDRS := $(SERVER_HDRS) engine/include/young.h engine/include/young_distributed.h engine/include/young_kvstore.h engine/multimodal/young_multimodal.h common/third_party/rax.h

$(OBJ)/engine/server/%_test.o: engine/server/%.c $(SERVER_DEP_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_SERVER_TEST -c -o $@ $<

$(OBJ)/engine/server/%_cpu.o: engine/server/%.c $(SERVER_DEP_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/server/%.o: engine/server/%.c $(SERVER_DEP_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

SERVER_GEN_INCS := $(wildcard engine/server/server_generate_body*.inc)
$(OBJ)/engine/server/server_generate.o $(OBJ)/engine/server/server_generate_test.o $(OBJ)/engine/server/server_generate_cpu.o: $(SERVER_GEN_INCS)

$(OBJ)/engine/bench/%.o: engine/bench/%.c engine/bench/bench_internal.h engine/include/young.h engine/include/young_distributed.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/bench/%_cpu.o: engine/bench/%.c engine/bench/bench_internal.h engine/include/young.h engine/include/young_distributed.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/eval/%.o: engine/eval/%.c engine/eval/eval_internal.h engine/include/young.h engine/include/young_distributed.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/eval/%_cpu.o: engine/eval/%.c engine/eval/eval_internal.h engine/include/young.h engine/include/young_distributed.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/agent/%_cpu.o: engine/agent/%.c $(AGENT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ $<

$(OBJ)/engine/agent/%.o: engine/agent/%.c $(AGENT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/engine/kv/%.o: engine/kv/%.c engine/kv/kv_internal.h engine/include/young_kvstore.h engine/include/young.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

METAL_INTERNAL_HDRS = engine/metal/metal_internal.h engine/metal/metal_args.h engine/metal/metal_expert.h \
                      engine/metal/metal_v41.h engine/metal/metal_v41_args.h \
                      engine/include/young_gpu.h engine/include/young.h engine/include/young_gpu_v41.h \
                      engine/include/young_gpu_bwd.h engine/include/young_gpu_core.h

$(OBJ)/engine/metal/%.o: engine/metal/%.m $(METAL_INTERNAL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<

$(OBJ)/engine/metal/metal_source.o: engine/metal/metal_source.m $(METAL_INTERNAL_HDRS) $(METAL_SRCS)
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<

$(OBJ)/engine/metal/metal_moe_vq.o: engine/metal/metal_moe_vq.m $(METAL_INTERNAL_HDRS) common/vq_fmt.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<

$(OBJ)/engine/metal/metal_routed_moe_batch.o: engine/metal/metal_routed_moe_batch.m $(METAL_INTERNAL_HDRS) common/vq_fmt.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<

$(OBJ)/engine/metal/metal_tier_cache.o: engine/metal/metal_tier_cache.m $(METAL_INTERNAL_HDRS) common/vq_fmt.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<

CUDA_INC_SRCS := $(wildcard engine/cuda/*.inc.cu) engine/cuda/cuda_internal.cuh
$(OBJ)/engine/cuda/young_cuda.o: engine/cuda/young_cuda.cu $(CUDA_INC_SRCS) engine/include/young_gpu.h engine/include/young_gpu_rankprob.h engine/cuda/young_iq2_tables_cuda.inc
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

modules: $(MODULE_OBJS)

# ----------------------------------------------------------------------------
# client/ (工作台 / 模型 / 助理 / 沙盒 / 技能 / 组件)
# ----------------------------------------------------------------------------
$(OBJ)/client/studio/%.o: client/studio/%.c client/studio/studio_internal.h client/model/model_internal.h common/young_json.h common/young_paths.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(OBJ)/client/studio/studio_main.o $(OBJ)/client/studio/studio_phone.o $(OBJ)/client/studio/studio_desktop.o: client/assistant/asst_internal.h client/assistant/asst_desktop.h
$(OBJ)/client/studio/studio_auth.o $(OBJ)/client/studio/studio_keys.o $(OBJ)/client/studio/studio_frp.o: common/young_sha256.h

$(OBJ)/client/model/%.o: client/model/%.c client/model/model_internal.h common/young_json.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(OBJ)/client/model/model_llm.o: client/assistant/asst_internal.h
$(OBJ)/client/model/model_plugins.o: common/young_gr_fnv.h

$(OBJ)/client/assistant/%.o: client/assistant/%.c client/assistant/asst_internal.h client/assistant/asst_project.h client/assistant/asst_desktop.h client/assistant/asst_verify.h common/young_json.h common/young_paths.h client/modules/office/young_office.h client/modules/video/young_video.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/assistant/tools/%.o: client/assistant/tools/%.c client/assistant/tools/tool_image.h client/modules/image/young_image.h client/assistant/asst_internal.h client/assistant/asst_project.h client/assistant/asst_desktop.h client/assistant/asst_verify.h common/young_json.h common/young_paths.h client/modules/office/young_office.h client/modules/video/young_video.h client/modules/tts/young_tts.h common/webfetch/web_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/sandbox/%.o: client/sandbox/%.c client/assistant/asst_internal.h client/assistant/asst_project.h client/assistant/asst_desktop.h common/young_json.h common/young_paths.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/skill/%.o: client/skill/%.c client/assistant/asst_internal.h common/young_json.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/modules/push/%.o: client/modules/push/%.c client/modules/push/young_push.h common/young_sha256.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/modules/db/%.o: client/modules/db/%.c client/modules/db/db.h client/modules/db/bson.h client/modules/db/mongo.h common/young_json.h common/young_sha256.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/modules/office/%.o: client/modules/office/%.c client/modules/office/young_office.h client/modules/office/office_internal.h client/modules/office/office_pdf.h common/young_json.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/modules/image/%.o: client/modules/image/%.c client/modules/image/young_image.h client/modules/office/young_office.h common/third_party/stb_image.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/modules/video/%.o: client/modules/video/%.c client/modules/video/young_video.h client/modules/video/video_internal.h client/modules/video/video_aac.h common/young_json.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(OBJ)/client/modules/tts/%.o: client/modules/tts/%.c client/modules/tts/young_tts.h client/modules/tts/tts_internal.h common/young_gguf.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

# 云手机运行时(Linux 专属)
ifneq ($(UNAME_S),Darwin)
PHONE_SRCS := client/sandbox/phone/phone_main.c client/sandbox/phone/phone_cg.c client/sandbox/phone/phone_net.c \
              client/sandbox/phone/phone_mnt.c client/sandbox/phone/phone_rc.c
PHONE_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(PHONE_SRCS))
$(OBJ)/client/sandbox/phone/%.o: client/sandbox/phone/%.c client/sandbox/phone/phone_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(BIN)/young-phone: $(PHONE_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^
endif

ifeq ($(UNAME_S),Darwin)
DESK_MAC_OBJ := $(OBJ)/client/assistant/tools/tool_desktop_mac.o
DESK_LDLIBS  := -framework AppKit -framework ApplicationServices -framework CoreGraphics -framework ImageIO -framework ScreenCaptureKit -framework UniformTypeIdentifiers
$(DESK_MAC_OBJ): client/assistant/tools/tool_desktop_mac.m client/assistant/asst_desktop.h client/assistant/asst_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<
$(BIN)/young-skydive-hud: client/desktop/skydive_hud_mac.m
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -o $@ $< -framework Cocoa -framework QuartzCore
else
DESK_MAC_OBJ :=
DESK_LDLIBS  :=
endif

$(BIN)/young-studio: $(STUDIO_ENTRY_OBJS) $(MODEL_OBJS) $(STUDIO_AUTH_OBJS) $(STUDIO_NET_OBJS) $(ASST_OBJS) $(DESK_MAC_OBJ) $(SANDBOX_OBJS) $(SKILL_OBJS) $(MODEL_CLIENT_OBJS) $(PUSH_OBJS) $(DB_OBJS) $(OFFICE_OBJS) $(IMAGE_OBJS) $(VIDEO_OBJS) $(TTS_LINK) $(WEB_OBJS) $(OBJ)/common/young_json.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(DESK_LDLIBS)

# 点提示分割(young-seg)
SEG_C_SRCS    := $(sort $(wildcard engine/multimodal/seg/*.c))
SEG_C_OBJS    := $(patsubst %.c,$(OBJ)/%.o,$(SEG_C_SRCS))
SEG_HOST_OBJS := $(filter-out $(OBJ)/engine/multimodal/seg/seg_main.o,$(SEG_C_OBJS)) $(IMAGE_OBJS) $(OBJ)/client/modules/office/office_flate.o $(OBJ)/common/young_json.o
$(OBJ)/engine/multimodal/seg/%.o: engine/multimodal/seg/%.c engine/multimodal/seg/young_seg.h engine/multimodal/seg/seg_ops.h engine/multimodal/seg/seg_internal.h client/modules/office/young_office.h client/modules/image/young_image.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
ifeq ($(UNAME_S),Darwin)
SEG_GPU_OBJS := $(OBJ)/engine/multimodal/seg/seg_metal.o
SEG_LDLIBS   := $(METAL_LDLIBS) -framework MetalPerformanceShaders
$(OBJ)/engine/multimodal/seg/seg_metal.o: engine/multimodal/seg/seg_metal.m engine/multimodal/seg/seg_ops.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<
$(BIN)/young-seg: $(OBJ)/engine/multimodal/seg/seg_main.o $(SEG_HOST_OBJS) $(SEG_GPU_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(SEG_LDLIBS)
$(TBIN)/young_seg_test: tests/client/seg/t_seg.c tests/client/seg/t_seg_ops.c $(SEG_HOST_OBJS) $(SEG_GPU_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(SEG_LDLIBS)
else
SEG_GPU_OBJS := $(OBJ)/engine/multimodal/seg/seg_cuda.o
$(OBJ)/engine/multimodal/seg/seg_cuda.o: engine/multimodal/seg/seg_cuda.cu engine/multimodal/seg/seg_ops.h
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<
$(BIN)/young-seg: $(OBJ)/engine/multimodal/seg/seg_main.o $(SEG_HOST_OBJS) $(SEG_GPU_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)
$(TBIN)/young_seg_test: tests/client/seg/t_seg.c tests/client/seg/t_seg_ops.c $(SEG_HOST_OBJS) $(SEG_GPU_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)
endif

# ----------------------------------------------------------------------------
# 跨平台纯 C 内嵌 WebView 桌面客户端 (client/desktop/)
# ----------------------------------------------------------------------------
DS4_CLIENT_VERSION ?= $(shell git describe --tags --abbrev=0 2>/dev/null || echo v0.6.9)
CLIENT_VER_FLAG := -DDS4_CLIENT_VERSION=\"$(DS4_CLIENT_VERSION)\"
CLIENT_COMMON_SRCS := client/desktop/client_main.c client/desktop/client_backend.c client/desktop/client_backend_os.c \
                      client/desktop/client_runtime.c client/desktop/client_splash.c client/desktop/client_update.c \
                      client/desktop/client_update_http.c client/desktop/client_update_apply.c \
                      client/desktop/client_desktop.c client/desktop/client_instance.c
CLIENT_COMMON_OBJS := $(patsubst %.c,$(OBJ)/%.o,$(CLIENT_COMMON_SRCS))
CLIENT_HDRS := client/desktop/young_webview.h client/desktop/client_internal.h client/desktop/client_update.h common/young_json.h common/young_sha256.h common/young_paths.h

$(OBJ)/client/desktop/%.o: client/desktop/%.c $(CLIENT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(CLIENT_VER_FLAG) -c -o $@ $<
ifeq ($(UNAME_S),Darwin)
$(OBJ)/client/desktop/client_wv_mac.o: client/desktop/client_wv_mac.m $(CLIENT_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<
$(OBJ)/client/desktop/client_skydive_mac.o: client/desktop/client_skydive_mac.m
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<
$(OBJ)/client/desktop/client_skydive_host_mac.o: client/desktop/client_skydive_host_mac.m client/assistant/asst_desktop.h common/young_paths.h
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c -o $@ $<
$(BIN)/young: $(CLIENT_COMMON_OBJS) $(OBJ)/client/desktop/client_wv_mac.o $(OBJ)/client/desktop/client_skydive_mac.o $(OBJ)/client/desktop/client_skydive_host_mac.o $(DESK_MAC_OBJ) $(OBJ)/common/young_json.o $(OBJ)/common/young_sha256.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ -framework Cocoa -framework WebKit -framework AVFoundation -framework Carbon $(DESK_LDLIBS) -lpthread
else
$(BIN)/young: $(CLIENT_COMMON_OBJS) $(OBJ)/client/desktop/client_wv_linux.o $(OBJ)/common/young_json.o $(OBJ)/common/young_sha256.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ -ldl -lpthread
endif

# ----------------------------------------------------------------------------
# 测试构建与运行 (build/tests/)
# ----------------------------------------------------------------------------
$(OBJ)/tests/engine/server_tests_%.o: tests/engine/server_tests_%.c tests/engine/server_tests_internal.h $(SERVER_DEP_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_SERVER_TEST -DDS4_SERVER_TEST_NO_MAIN -c -o $@ $<

$(OBJ)/tests/engine/t_%.o: tests/engine/t_%.c tests/engine/test_internal.h tests/engine/server_tests_internal.h $(SERVER_DEP_HDRS) engine/multimodal/young_spatial.h engine/multimodal/young_css.h engine/core/core_internal.h engine/include/young_internal.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DDS4_SERVER_TEST -Wno-unused-function -c -o $@ $<

$(OBJ)/tests/engine/cuda_long_context_smoke.o: tests/engine/cuda_long_context_smoke.c engine/include/young_gpu.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(OBJ)/tests/engine/cuda_sample_selftest.o: tests/engine/cuda_sample_selftest.c engine/include/young_gpu.h engine/include/young_gpu_v41.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<
$(OBJ)/tests/engine/cuda_rankprob_selftest.o: tests/engine/cuda_rankprob_selftest.c engine/include/young_gpu_rankprob.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(TBIN)/cuda_long_context_smoke: $(OBJ)/tests/engine/cuda_long_context_smoke.o $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)
$(TBIN)/cuda_sample_selftest: $(OBJ)/tests/engine/cuda_sample_selftest.o $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)
$(TBIN)/cuda_rankprob_selftest: $(OBJ)/tests/engine/cuda_rankprob_selftest.o $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

$(TBIN)/young_test: $(TESTS_OBJS) $(SERVER_TEST_OBJS) $(SERVER_TESTS_OBJS) $(KV_OBJS) $(RAX_OBJ) $(MODEL_OBJS) $(ASR_OBJS) $(CORE_OBJS)
	@mkdir -p $(dir $@)
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)
else
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)
endif

$(TBIN)/young_unit: tests/unit/test_common.c tests/unit/test_zmod.c tests/unit/t_zfinetune.c tests/unit/t_sha256.c tests/unit/t_pretok.c \
                    common/young_sha256.c common/young_pretok.c common/young_quantfmt.c common/young_gguf.c \
                    common/young_z.c engine/sidecar/young_zchain.c engine/sidecar/young_zfinetune.c common/young_loss.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(TBIN)/young_push_test: tests/client/push/t_push.c $(PUSH_OBJS) $(OBJ)/common/young_sha256.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(TBIN)/young_image_test: tests/client/image/t_image.c $(IMAGE_OBJS) $(OBJ)/client/modules/office/office_flate.o $(OBJ)/common/young_json.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(TBIN)/young_office_test: tests/client/office/t_office.c $(OFFICE_OBJS) $(OBJ)/common/young_json.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(TBIN)/vidcheck: tests/client/video/vidcheck.m
	@mkdir -p $(dir $@)
	$(CC) -O2 -fobjc-arc -Wall -o $@ $< -framework Foundation -framework AVFoundation -framework CoreMedia -framework CoreVideo

$(TBIN)/young_video_test: tests/client/video/t_video.c $(VIDEO_OBJS) $(OBJ)/common/young_json.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $(filter-out $(TBIN)/vidcheck,$^) $(LDLIBS)
ifeq ($(UNAME_S),Darwin)
$(TBIN)/young_video_test: $(TBIN)/vidcheck
endif

$(TBIN)/young_tts_test: tests/client/tts/t_tts.c $(TTS_LINK)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(TBIN)/adbprobe: tests/client/phone/adbprobe.c $(OBJ)/client/sandbox/sbx_adb.o $(OBJ)/common/young_json.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^

ASST_TEST_SRCS := tests/client/asst/t_asst_sbx.c tests/client/asst/t_asst_logic.c tests/client/asst/t_asst_project.c \
                  tests/client/asst/t_asst_video.c tests/client/asst/t_studio_auth.c tests/client/asst/t_studio_net.c \
                  tests/client/asst/t_studio_models.c tests/client/asst/t_asst_phone.c tests/client/asst/t_asst_pay.c \
                  tests/client/asst/t_asst_task.c tests/client/asst/t_asst_push.c tests/client/asst/t_asst_plan.c \
                  tests/client/asst/t_asst_memory.c tests/client/asst/t_asst_image.c tests/client/asst/t_asst_preview.c \
                  tests/client/asst/t_asst_market.c tests/client/asst/t_asst_lottery.c tests/client/asst/t_asst_db.c \
                  tests/client/asst/t_asst_verify.c tests/client/asst/t_asst_desktop.c
$(TBIN)/young_asst_test: $(ASST_TEST_SRCS) $(ASST_OBJS) $(DESK_MAC_OBJ) $(SANDBOX_OBJS) $(SKILL_OBJS) $(MODEL_CLIENT_OBJS) $(PUSH_OBJS) $(DB_OBJS) $(OFFICE_OBJS) $(IMAGE_OBJS) $(VIDEO_OBJS) $(TTS_LINK) $(WEB_OBJS) $(MODEL_OBJS) $(STUDIO_AUTH_OBJS) $(STUDIO_NET_OBJS) $(OBJ)/common/young_json.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(DESK_LDLIBS)

$(TBIN)/young_client_test: tests/client/desktop/t_client.c tests/client/desktop/t_client_update.c \
                           $(filter-out $(OBJ)/client/desktop/client_main.o,$(CLIENT_COMMON_OBJS)) \
                           $(OBJ)/common/young_json.o $(OBJ)/common/young_sha256.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(CLIENT_VER_FLAG) -o $@ $^ $(LDLIBS)

$(TBIN)/fake/young-server: tests/client/asst/fake_model.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $<
asst-e2e: $(BIN)/young-studio $(TBIN)/fake/young-server
	node tests/client/asst/e2e_device.mjs

test: $(TBIN)/young_test $(BIN)/young-eval $(TBIN)/young_unit $(TBIN)/young_asst_test $(TBIN)/young_office_test \
      $(TBIN)/young_image_test $(TBIN)/young_seg_test $(TBIN)/young_video_test $(TBIN)/young_tts_test \
      $(TBIN)/young_push_test $(TBIN)/young_client_test linecount
	$(TBIN)/young_unit
	$(TBIN)/young_office_test
	$(TBIN)/young_image_test
	$(TBIN)/young_seg_test
	$(TBIN)/young_video_test
	$(TBIN)/young_tts_test gguf/tts/zh-huayan.gguf tests/client/tts/fixtures zh
	$(TBIN)/young_tts_test gguf/tts/en-lessac.gguf tests/client/tts/fixtures en
	$(TBIN)/young_asst_test
	$(TBIN)/young_push_test
	$(TBIN)/young_client_test
	$(BIN)/young-eval --self-test-extractors
	$(TBIN)/young_test

# 500 行守卫(豁免清单见 .linecount-exempt)
linecount:
	@ex=$$(grep -v '^#' .linecount-exempt | grep -v '^$$'); \
	viol=$$(find common engine client quant tests \
	        \( -name '*.c' -o -name '*.h' -o -name '*.m' -o -name '*.cu' -o -name '*.cuh' -o -name '*.metal' -o -name '*.inc' \) \
	        2>/dev/null | sort -u | grep -v -x -F "$$ex" \
	        | xargs wc -l 2>/dev/null | awk '$$2 != "total" && $$1 > 500 {print $$1, $$2}'); \
	if [ -n "$$viol" ]; then echo "linecount: 以下文件超 500 行(豁免走 .linecount-exempt, 要带理由):"; echo "$$viol"; exit 1; \
	else echo "linecount: ok (≤500 行, 豁免清单外零超标)"; fi

clean:
	rm -rf $(BUILD)

# ----------------------------------------------------------------------------
# Windows x64 交叉编译 (build/bin/*.exe, 对象在 build/obj/win/...)
# ----------------------------------------------------------------------------
WIN_CC      ?= x86_64-w64-mingw32-gcc
WIN_WINDRES ?= x86_64-w64-mingw32-windres
WIN_STATIC_RUNTIME := -static-libgcc -Wl,-Bstatic -lpthread -Wl,-Bdynamic
WIN_CFLAGS  ?= -O2 -Wall -Wextra -std=c99 -DUNICODE -D_UNICODE -DWIN32_LEAN_AND_MEAN -DCOBJMACROS $(INC_FLAGS)
WIN_LDLIBS  ?= -mwindows -lole32 -lshlwapi -lshell32 -ldwmapi -luser32 -lgdi32 -ladvapi32 -lws2_32 -lwinhttp -luuid $(WIN_STATIC_RUNTIME)
WIN_COMPAT_FLAGS := -O3 -ffast-math -Wall -Wextra -std=c99 -D_WIN32_WINNT=0x0A00 -DWIN32_LEAN_AND_MEAN -DNOMINMAX -Icommon/win32 $(INC_FLAGS) -include common/young_win32_compat.h
WIN_SYS_LIBS := -lws2_32 -ladvapi32 -luser32 -lshlwapi -lpsapi -lm $(WIN_STATIC_RUNTIME)
WOBJ := $(OBJ)/win

$(WOBJ)/engine/core/%.o: engine/core/%.c $(wildcard engine/core/*.h) $(wildcard engine/include/*.h) engine/multimodal/young_multimodal.h engine/multimodal/young_spatial.h engine/multimodal/young_css.h engine/sidecar/young_zchain.h
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_COMPAT_FLAGS) -DDS4_NO_GPU -c -o $@ $<
$(WOBJ)/engine/sidecar/young_corr.o: engine/sidecar/young_corr.c engine/include/young_internal.h engine/include/young.h
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_COMPAT_FLAGS) -DDS4_NO_GPU -c -o $@ $<
$(WOBJ)/engine/cli/%.o: engine/cli/%.c engine/cli/cli_internal.h engine/include/young.h engine/include/young_distributed.h common/third_party/linenoise.h
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_COMPAT_FLAGS) -DDS4_NO_GPU -c -o $@ $<
$(WOBJ)/engine/server/%.o: engine/server/%.c $(SERVER_DEP_HDRS)
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_COMPAT_FLAGS) -DDS4_NO_GPU -c -o $@ $<
$(WOBJ)/engine/multimodal/asr/%.o: engine/multimodal/asr/%.c engine/multimodal/asr/young_asr.h engine/multimodal/asr/asr_internal.h
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_COMPAT_FLAGS) -DDS4_NO_GPU -c -o $@ $<
$(WOBJ)/%.o: %.c
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_COMPAT_FLAGS) -c -o $@ $<

WIN_COMPAT_OBJS     := $(WOBJ)/common/young_win32_compat.o $(WOBJ)/common/young_win32_proc.o
WIN_COMMON_FMT_OBJS := $(patsubst %.c,$(WOBJ)/%.o,$(COMMON_FMT_SRCS))
WIN_DIST_OBJS       := $(patsubst %.c,$(WOBJ)/%.o,$(DIST_SRCS))
WIN_MM_OBJS         := $(patsubst %.c,$(WOBJ)/%.o,$(MM_SRCS))
WIN_SIDECAR_OBJS    := $(WOBJ)/engine/sidecar/young_zchain.o $(WOBJ)/engine/sidecar/young_zfinetune.o $(WOBJ)/common/young_z.o $(WOBJ)/common/young_loss.o
WIN_CORE_OBJS       := $(patsubst %.c,$(WOBJ)/%.o,$(CORE_ENGINE_SRCS)) $(WIN_COMMON_FMT_OBJS) $(WOBJ)/engine/sidecar/young_corr.o $(WIN_SIDECAR_OBJS) $(WIN_MM_OBJS) $(WIN_DIST_OBJS)
WIN_MODEL_OBJS      := $(patsubst %.c,$(WOBJ)/%.o,$(MODEL_SRCS))
WIN_KV_OBJS         := $(patsubst %.c,$(WOBJ)/%.o,$(KV_SRCS))
WIN_ASR_OBJS        := $(patsubst %.c,$(WOBJ)/%.o,$(ASR_SRCS))
WIN_STUDIO_OBJS     := $(patsubst %.c,$(WOBJ)/%.o,$(STUDIO_ENTRY_SRCS) $(MODEL_SRCS) $(STUDIO_AUTH_SRCS) $(STUDIO_NET_SRCS) $(ASST_SRCS) $(SANDBOX_SRCS) client/skill/skill.c client/skill/skill_seed.c client/model/model_llm.c $(PUSH_SRCS) $(DB_SRCS) $(OFFICE_SRCS) $(IMAGE_SRCS) $(VIDEO_SRCS) $(TTS_SRCS) common/young_gguf.c common/young_quantfmt.c $(WEB_SRCS) common/young_json.c)

$(BIN)/young-cli.exe: $(patsubst %.c,$(WOBJ)/%.o,$(CLI_SRCS)) $(WOBJ)/common/third_party/linenoise.o $(WIN_CORE_OBJS) $(WIN_COMPAT_OBJS)
	@mkdir -p $(dir $@)
	$(WIN_CC) -o $@ $^ $(WIN_SYS_LIBS)

$(BIN)/young-server.exe: $(patsubst %.c,$(WOBJ)/%.o,$(SERVER_SRCS)) $(WIN_KV_OBJS) $(WOBJ)/common/third_party/rax.o $(WIN_MODEL_OBJS) $(WIN_ASR_OBJS) $(WIN_CORE_OBJS) $(WIN_COMPAT_OBJS)
	@mkdir -p $(dir $@)
	$(WIN_CC) -o $@ $^ $(WIN_SYS_LIBS)

$(BIN)/young-studio.exe: $(WIN_STUDIO_OBJS) $(WIN_COMPAT_OBJS)
	@mkdir -p $(dir $@)
	$(WIN_CC) -o $@ $^ $(WIN_SYS_LIBS)

$(WOBJ)/client/desktop/young_res.o: client/desktop/young.rc client/web/young.ico
	@mkdir -p $(dir $@)
	$(WIN_WINDRES) -i client/desktop/young.rc -o $@

$(BIN)/young.exe: $(CLIENT_COMMON_SRCS) client/desktop/client_wv_win.c client/desktop/client_wv_win_com.h $(WOBJ)/client/desktop/young_res.o $(CLIENT_HDRS) common/young_json.c common/young_sha256.c
	@mkdir -p $(dir $@)
	$(WIN_CC) $(WIN_CFLAGS) $(CLIENT_VER_FLAG) -o $@ $(CLIENT_COMMON_SRCS) client/desktop/client_wv_win.c $(WOBJ)/client/desktop/young_res.o common/young_json.c common/young_sha256.c $(WIN_LDLIBS)

win-all: $(BIN)/young.exe $(BIN)/young-studio.exe $(BIN)/young-server.exe $(BIN)/young-cli.exe

# ----------------------------------------------------------------------------
# 辅助工具 (build/tools/)
# ----------------------------------------------------------------------------
e0: $(TOOLS_BIN)/e0-pingpong
$(TOOLS_BIN)/e0-pingpong: engine/tools/e0_pingpong.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $< -lm

zsolve: $(TOOLS_BIN)/zsolve
$(TOOLS_BIN)/zsolve: quant/amp/zsolve.c $(OBJ)/common/young_z.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ -lm

engram-pack-fp4: $(TOOLS_BIN)/engram_pack_fp4
$(TOOLS_BIN)/engram_pack_fp4: quant/quantize/engram_pack_fp4.c common/young_engram4.h $(OBJ)/common/young_quantfmt.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ quant/quantize/engram_pack_fp4.c $(OBJ)/common/young_quantfmt.o $(LDLIBS)

gen-mini-v41: $(TOOLS_BIN)/gen_mini_v41_gguf
$(TOOLS_BIN)/gen_mini_v41_gguf: engine/tools/gen_mini_v41_gguf.c common/vq_fmt.h $(OBJ)/common/young_quantfmt.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ engine/tools/gen_mini_v41_gguf.c $(OBJ)/common/young_quantfmt.o $(LDLIBS)
