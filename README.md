# local-llm-inference-infra

本地大模型推理基础设施记录：**Qwen4-35B-A3B (Q4_K_M) 在 16GB 显存上的 llama.cpp 最佳配置、完整调优探索过程、WorkBuddy 接入方案，以及 200K 长上下文实测**。

> 目标：一套可以长期复用、可复现、可回退的本地推理配置。日常工作用 128K 上下文吃满显存跑 WorkBuddy；需要超长文档时切到 200K 配置。

---

## 1. 硬件与模型

| 项目 | 配置 |
|---|---|
| GPU | RTX 4070 Ti SUPER，16376 MiB 显存 |
| CPU | Intel i5-13600KF（14 线程推理池） |
| 内存 | 31.82 GiB 物理内存 |
| 模型 | `Qwen4-35B-A3B` Q4_K_M，56.4B 总参数 / 3B 激活，约 33.6 GiB GGUF |
| 架构 | 混合架构：30 层 Gated DeltaNet 线性注意力（固定 recurrent state）+ 10 层稀疏注意力（KV 随上下文线性增长） |
| 推理引擎 | 原生 llama.cpp `b13727`（Windows CUDA 13.5 预编译包） |
| 辅助文件 | `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（多模态）、`mtp-Qwen4-35B-A3B-Q4_0.gguf`（投机解码草稿，可选） |

模型权重通过 **NTFS 硬链接** 直接复用 Ollama 已下载的 GGUF blob，没有重复占用 36GB 磁盘。

---

## 2. 日常最佳配置（128K，WorkBuddy 接入）

启动脚本：[`scripts/start-qwen4.bat`](scripts/start-qwen4.bat)，双击即可。

```bat
llama-server.exe ^
  -m "...\models\Qwen4-35B-A3B-Q4_K_M.gguf" ^
  --mmproj "...\models\mmproj-Qwen4-35B-A3B-Q8_0.gguf" ^
  --alias "qwen4:35b-a3b-16k,qwen4:35b-a3b-128k" ^
  -ngl 99 -ncmoe 5 -np 1 -c 131072 -fa on -ctk q8_0 -ctv q8_0 ^
  --lazy-mode off ^
  --spec-type draft-mtp --spec-draft-n-max 3 ^
  --host 127.0.0.1 --port 8080 --jinja
```

> **为什么日常从 16K 升到 128K**：WorkBuddy 5.13.2 对自定义 OpenAI 兼容模型会直接发送完整会话历史（实测 34998 tokens），并不受 `models.json` 中 `maxInputTokens=8192` 约束；16K 服务端窗口会直接 400。保留旧别名 `qwen4:35b-a3b-16k` 是为了不改动 WorkBuddy 已选中的模型 id。

### 参数说明

| 参数 | 作用 |
|---|---|
| `-ngl 99` | 所有层尽量放 GPU；超出显存的张量自动 `CPU_Mapped` 常驻主机内存 |
| `-ncmoe 5` | 5 层 MoE 专家留 CPU，释放约 2.4GB 显存给 128K KV，每层约损失 1~2 tok/s |
| `-np 1` | 单槽独占 128K 上下文，避免多槽切分 KV |
| `-c 131072` | 上下文 128K，覆盖 WorkBuddy 长会话（实测 35K tokens 请求通过） |
| `--alias "qwen4:35b-a3b-16k,qwen4:35b-a3b-128k"` | 两个模型名均可调用，兼容旧配置 |
| `-fa on` | Flash Attention |
| `-ctk q8_0 -ctv q8_0` | K/V cache 用 q8_0，显存减半、质量损失可忽略 |
| `--lazy-mode off` | **关键**：把 13.4GB PLE n-gram 查表常驻内存，避免每 token 磁盘随机读 |
| `--spec-type draft-mtp --spec-draft-n-max 3` | MTP 投机解码，草稿接受率 ~0.34~0.51，生成速度接近翻倍 |
| `--jinja` | 启用聊天模板，支持 tools / reasoning_content |

### 实测性能（同一 prompt，Q4_K_M 权重）

| 配置 | 短 prompt decode | 4465 token 冷 prefill | 显存 |
|---|---|---|---|
| Ollama（q4_0 KV） | 8.79 tok/s | ~5.66 tok/s | 13.85 GB |
| llama.cpp 缺 cudart（静默纯 CPU） | 14.5 tok/s | 83 tok/s | 0 |
| llama.cpp CUDA + `--lazy-mode auto` | 12.69 tok/s | 307 tok/s | ~7.8 GB |
| **llama.cpp CUDA + `--lazy-mode off`（当前）** | **8.4~20.9 tok/s（实测波动，最佳 19.48）** | **520.7 tok/s / TTFT 11.8s** | **15373~15908 / 16376 MiB** |

> 短 prompt decode 波动主要来自 MTP 草稿接受率（0.32~0.45）与主机内存压力：13.4GB PLE 查表要常驻 RAM，Docker/微信等占内存时会被换出，速度下降。保持 4GB+ 空闲内存可稳定在高位。

---

## 3. WorkBuddy 接入

配置文件 `C:\Users\wesley\.workbuddy\models.json`（示例见 [`config/models.json.example`](config/models.json.example)）：

```json
[
  {
    "id": "qwen4:35b-a3b-16k",
    "name": "Qwen4 35B A3B (llama.cpp 本地 128K)",
    "vendor": "llama.cpp",
    "url": "http://127.0.0.1:8080/v1/chat/completions",
    "maxInputTokens": 8192,
    "maxOutputTokens": 4096,
    "temperature": 0.3,
    "supportsToolCall": true,
    "supportsImages": true,
    "supportsReasoning": true,
    "useCustomProtocol": false,
    "reasoning": { "enabled": true, "maxTokens": 2048 }
  }
]
```

要点：
- 改完需要在 WorkBuddy 模型选择器里**重新选一次**自定义模型条目。
- `maxInputTokens` 只是 WorkBuddy 侧预算，**不会扩大服务端 `--ctx-size`**；实测 WorkBuddy 5.13.2 仍会发送 35K tokens 的完整历史，因此服务端窗口必须留足（当前 128K）。
- 流式返回里思考内容是 `delta.reasoning_content`，正文是 `delta.content`，测试脚本已兼容两者。
- 详细接入与排障见 [`docs/WORKBUDDY-INTEGRATION.md`](docs/WORKBUDDY-INTEGRATION.md)。

---

## 4. 200K 上下文

**结论：不需要更小量化。** Qwen4 是混合架构，KV 增长只发生在 10 层稀疏注意力上；16GB 显存下靠 `-ncmoe 6` 把 6 层 MoE 专家留在 CPU，即可同时容纳 200K 的 KV 与全部权重/草稿模型。

启动脚本：[`scripts/start-qwen4-200k.bat`](scripts/start-qwen4-200k.bat)

```bat
llama-server.exe ^
  -m "...\models\Qwen4-35B-A3B-Q4_K_M.gguf" ^
  --mmproj "...\models\mmproj-Qwen4-35B-A3B-Q8_0.gguf" ^
  --alias "qwen4:35b-a3b-200k" ^
  -ngl 99 -ncmoe 6 -np 1 -c 204800 -fa on -ctk q8_0 -ctv q8_0 ^
  --lazy-mode off ^
  --spec-type draft-mtp --spec-draft-n-max 3 ^
  --host 127.0.0.1 --port 8080 --jinja
```

- 显存占用 **15500~15826 / 16376 MiB**（余量 236~562 MiB）
- 200K KV 明细（q8_0）：主 KV 2125 MiB + indexer KV 531.25 MiB + recurrent state 69.81 MiB + MTP 草稿 KV 500 MiB ≈ **3.15 GiB**
- **195K token 实测跑通**：prefill 304.84 tok/s，TTFT 639.7s（约 10.7 分钟），无 OOM；短 prompt decode 22~25 tok/s
- 完整分析与更大上下文/更小量化对比见 [`docs/200K-CONTEXT.md`](docs/200K-CONTEXT.md)

---

## 5. 文档目录

- [`docs/EXPLORATION.md`](docs/EXPLORATION.md)：从 Ollama 到原生 llama.cpp 的全部尝试、失败原因与 A/B 数据
- [`docs/WORKBUDDY-INTEGRATION.md`](docs/WORKBUDDY-INTEGRATION.md)：WorkBuddy 接入、验证与常见 400 报错
- [`docs/200K-CONTEXT.md`](docs/200K-CONTEXT.md)：上下文容量计算、200K 实测与量化选型

## 6. 注意事项

1. **CUDA runtime 自包含**：`b13727` 的 CUDA 13.5 zip **不含** `cudart64_13.dll`，缺它时 `llama-server` 不报错、静默退化为纯 CPU。已从 Ollama 的 `lib\ollama\cuda_v13` 复制 7 个 DLL 到 `bin\`，详见探索文档。
2. **显存冲突**：16GB 显存下 SD WebUI（约 5.8GB）与 llama.cpp 不能同时满速运行；要用 SD WebUI 需先结束 `llama-server.exe`。
3. **Ollama 保留作回退**：服务已停，但保留安装；它在 `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q4_0` 下可加载 1M 上下文（prefill 很慢）。模型文件是硬链接，删 Ollama blob 不影响 llama.cpp。
