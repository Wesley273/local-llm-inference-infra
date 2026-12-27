# 探索过程实录

从「Ollama 本地模型报 400 上下文超限」到「原生 llama.cpp 吃满 16GB 显存、200K 上下文可用」的完整过程。保留失败尝试和根因，避免以后重复踩坑。

---

## 阶段 0：Ollama 起步与 400 报错

1. 安装 Ollama，拉取 `qwen4:35b-a3b`（Q4_K_M，36GB，56.4B 参数，支持 completion / vision / tools / thinking）。
   - 下载过程踩坑：`OLLAMA_HOST=0.0.0.0:11434` 与 `HTTP_PROXY` 冲突导致 CLI 请求被代理拦截；托盘 serve 直连 CDN 卡在 32%，改用 `HTTP_PROXY=http://127.0.0.1:5446` 重启并断点续传；最后 1GB 分片 27 反复卡住，重启 pull 后完成。
2. 验证 `/v1/models` 与 `/v1/chat/completions`（非流式 + SSE 流式）。
   - OpenAI 兼容端点 `think:false` 不生效；原生 `/api/chat` 生效。OpenAI 端点需给足 `max_tokens` 并单独解析 reasoning 字段。
3. 接入 WorkBuddy 后报 `400 the prompt is longer than the context length currently available to the model`。
   - 根因：Ollama 在该显存条件下默认 `num_ctx=4096`（<24 GiB 显存 → 4K）；WorkBuddy 的 `models.json` 里写 `maxInputTokens` **只影响客户端预算，不会扩大服务端窗口**。
   - 二分实测：4023 prompt tokens 正常，4523 tokens 报 400。
   - 修复：创建派生模型 `FROM qwen4:35b-a3b` + `PARAMETER num_ctx 16384`，命名 `qwen4:35b-a3b-16k`（Ollama 模型名只允许一个冒号，`qwen4:35b-a3b:16k` 无效），`maxInputTokens=8192`；10023 prompt tokens 与模拟 WorkBuddy system+tools+多轮请求均通过。

## 阶段 1：1M 上下文的 KV 计算与纠正

最初按 41 层标准 attention 估算 f16 KV 约 82 GiB，与实测不符。依据 Ollama 日志和实测修正：

- Qwen4 是**混合架构**：30 层 Gated DeltaNet 线性注意力（固定 recurrent state，不随长度增长）+ 10 层稀疏注意力（产生随上下文增长的 KV 与 indexer KV）。
- 65536 tokens 下 Ollama 日志：主 KV 1280 MiB + indexer KV 320 MiB + recurrent 71.49 MiB（固定）≈ **25 KiB/token**（f16）。
- 开启 `OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=q4_0` 后：
  - f16 KV 在 256K 即崩溃（`CUDA error: shared object initialization failed`，需要约 27.5 GiB 显存，卡只有 16 GiB）。
  - q4_0 KV 下 256K / 512K / 1M 全部 200 OK；1M KV 约 7.03 GiB，驻留总计 44.8 GB，仅用 8.5 GB 显存。
  - 但 44.8 GB > 31.82 GB 物理内存，MoE 权重在 pagefile 反复换页；实测 prefill 6689 tokens/7.2s ≈ 934 tok/s、20023 tokens/11.2s ≈ 1788 tok/s，1M 光 prefill 需 10 分钟以上。
- 结论：WorkBuddy 日常用保持 16K / 8192 输入上限；超长上下文不是「量化权重就能解决」的问题，瓶颈在 prefill 算力与主机内存换页。

## 阶段 2：为什么换原生 llama.cpp

参考知乎文章《...》第 5.5 节与 `ggml-org/Qwen4-35B-A3B-GGUF` 官方 README，指出三个 Ollama 未暴露的 llama.cpp 能力：

- `--lazy-mode auto`：Q4_K_M 中 20B PLE n-gram 表（约 14.1GB）留磁盘按需读，常驻内存从 ~36GB 降到 ~21.9GB，质量零损失。
- `-ncmoe N` / `-cmoe`：MoE 专家层逐层留 CPU，每层约省 0.48GB 显存，注意力/共享专家/路由留 GPU。
- `--spec-type draft-mtp --spec-draft-n-max 3`：MTP 投机解码（1.09GB Q4_0 sidecar），生成速度 +22%~26%。

关键点：**Ollama 底层本来就是 llama.cpp**（`/api/ps` 显示 `"runner": "llamacpp"`），所以不是换引擎提速，而是换用原生 llama-server 拿到这些加载策略参数。

### 量化档位对比（官方 GGUF 仓库）

| 档位 | 体积 | 评价 |
|---|---|---|
| Q4_K_M（当前） | 32.9 GB | 推荐，配合 lazy-mode / ncmoe 即可 |
| Q2_K | 27.9 GB | 用 imatrix 校准 gate/up experts，down 层仍 Q4_K，降压第二选择 |
| IQ3_XXS / IQ2_XS（社区） | 25.4 / 22.2 GB | 更省内存，代码/工具调用质量风险明显 |
| IQ1_M（社区） | 19.9 GB | 官方明确标注输出会崩，别碰 |

即使 Q2_K 仍是 27.9GB，塞不进 16GB 显存；**单靠换小量化治不了本**，且不会减少 1M prefill 计算量。

## 阶段 3：llama.cpp 安装与模型复用

- 从 GitHub release 下载 `llama-b13727-bin-win-cuda-13.5-x64.zip`（用户直接下到 `D:\Users\wesley\Downloads`，解压到 `C:\Users\wesley\AppData\Local\llama.cpp\bin`）。
- 用 NTFS 硬链接复用 Ollama 的 GGUF blob：
  - `Qwen4-35B-A3B-Q4_K_M.gguf`（33.6 GiB）
  - `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（0.84 GiB）
  - 磁盘零额外占用。
- 下载 `mtp-Qwen4-35B-A3B-Q4_0.gguf`（1.09 GB）用于 MTP 投机解码。

## 阶段 4：关键排障——静默纯 CPU 与显存冲突

### 4.1 缺 cudart64_13.dll，静默退化纯 CPU

现象：无论 `-ngl 99` 怎么调，显存纹丝不动，却能得到 14.5 tok/s 的「不慢」速度。

- 根因：`b13727` 的 CUDA 13.5 zip **不含** `cudart64_13.dll`。缺它时 `llama-server` 不报错，`--list-devices` 输出 `(none)`，`ggml-cuda.dll` 根本没加载。
- 解决：Ollama 自带 CUDA 13 runtime（`C:\Users\wesley\AppData\Local\Programs\Ollama\lib\ollama\cuda_v13`），复制 7 个 DLL 到 `llama.cpp\bin`：
  `cudart64_13.dll`、`cublas64_13.dll`、`cublasLt64_13.dll`、`nvrtc64_130_0.dll`、`nvrtc64_130_0.alt.dll`、`nvrtc-builtins64_130.dll`、`nvJitLink_130_0.dll`。
- 验证：CUDA 生效后显存直接吃到 **15664 / 16376 MiB**，仅剩 398 MiB。

### 4.2 SD WebUI 常驻占 ~5.8GB 显存

前几轮 `-cmoe --moe-cache-mib 6500`、`--moe-cache-fit` 等 MoE 缓存方案反复失败，查 `nvidia-smi --query-compute-apps` 才发现 SD WebUI 进程（PID 33932 / 25940）占约 5.8GB 显存，留给 llama.cpp 的不足 7GB。停掉 SD WebUI 后问题消失。

> 16GB 显存下两者不能同时满速运行。

### 4.3 `--lazy-mode auto` vs `off`

| 模式 | 短 prompt decode | 4465 token 冷 prefill | 说明 |
|---|---|---|---|
| `auto` | 12.69 tok/s | 307 tok/s | 13.4GB PLE 表按需从磁盘随机读，每 token 触发 I/O |
| **`off`** | **19.48 tok/s** | **520.7 tok/s / TTFT 11.8s** | PLE 表常驻主机内存，31.8GB RAM 放得下，消除换页 |

MTP draft acceptance 从 Ollama 0.279 提升到 0.444（短 prompt 最高 0.51~0.67）。

## 阶段 5：最终配置与 WorkBuddy 切换

- `models.json`：`vendor` → `llama.cpp`，`url` → `http://127.0.0.1:8080/v1/chat/completions`，`id=qwen4:35b-a3b-16k`、`maxInputTokens=8192` 等保持不变；验证 `/v1/models`、tools、reasoning_content、流式均正常。
- 启动脚本 `start-qwen4.bat`：清代理、固定最佳参数、自包含 CUDA runtime。
- Ollama 服务已停但保留安装作回退（q4_0 KV 在 1M 上下文可加载；模型文件是硬链接，删 Ollama blob 不影响 llama.cpp）。

## 阶段 6：200K 上下文探索

- 先按混合架构精算 KV：204800 cells 下 q8_0 主 KV 2125 MiB + indexer KV 531.25 MiB + RS 69.81 MiB + MTP 草稿 KV 500 MiB ≈ 3.15 GiB。
- 用 `-ncmoe 6 -np 1 -c 204800` 加载成功，显存 15826 / 16376 MiB；**不需要更小权重量化**，因为省显存的正确旋钮是 `-ncmoe`（每层约 0.48GB），质量与 Q4_K_M 完全一致。
- 实测 50K 冷 prefill 206.56 tok/s（TTFT 242.17s），195K 冷 prefill 304.84 tok/s（TTFT 639.71s / 10.66 min），全流程无 OOM；短 prompt decode 22~25 tok/s。
- Windows 不支持 `--kv-offload-dir`（官方标注仅 Linux/macOS），因此 Windows 下靠 `-ncmoe` 调节显存。

详见 [`200K-CONTEXT.md`](200K-CONTEXT.md)。

## 阶段 7：WorkBuddy 35K tokens 400 → 日常配置升到 128K

现象：WorkBuddy 5.13.2 报 `400 request (34518 tokens) exceeds the available context size (16384 tokens)`。

- 服务端日志确认是 WorkBuddy 自己把整段会话历史（含 system/tools/多轮）一次性发来，实测 **34998 tokens**；`models.json` 里的 `maxInputTokens=8192` 对自定义 OpenAI 兼容模型并不构成硬性截断。
- 修复：日常启动配置改为 `-c 131072 -ncmoe 5 -np 1`，显存 **15884 / 16376 MiB**，并用 `--alias "qwen4:35b-a3b-16k,qwen4:35b-a3b-128k"` 保留旧模型 id，WorkBuddy 无需重新选择模型。
- 实测：34998 token 请求 prefill 174.18 s（200.93 tok/s）、生成 258 tokens（10.96 tok/s），顺利通过；同一对话后续轮次命中 slot KV 缓存，无需重复全量 prefill。
- 同时再次发现 SD WebUI 会自动重启占约 6GB 显存，切配置前需确认 `nvidia-smi --query-compute-apps` 已清空。
