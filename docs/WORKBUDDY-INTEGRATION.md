# WorkBuddy 接入本地 llama.cpp

## 配置

WorkBuddy 自定义模型配置文件：`C:\Users\wesley\.workbuddy\models.json`

```json
[
  {
    "id": "qwen4:35b-a3b-128k",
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
    "reasoning": {
      "enabled": true,
      "maxTokens": 2048
    }
  }
]
```

服务端必须给出匹配的 `--alias "qwen4:35b-a3b-16k,qwen4:35b-a3b-128k"`（见 `scripts/start-qwen4.bat`），否则模型 id 对不上。主 id 用 `qwen4:35b-a3b-128k`，旧别名 `qwen4:35b-a3b-16k` 仅作向后兼容。

## 切换步骤

1. 双击 `scripts/start-qwen4.bat`，等待 `/health` 返回 `{"status":"ok"}`（约 36 秒）。
2. 确认 `GET http://127.0.0.1:8080/v1/models` 返回 `qwen4:35b-a3b-128k`，且 `aliases` 包含 `qwen4:35b-a3b-16k`。
3. 在 WorkBuddy 模型选择器里**重新选择一次**自定义模型条目（仅首次配置或改 `models.json` 时需要；以后重启服务不用重选）。
4. 验证一次带 tools 的对话，确认 `tool_calls` 与 `reasoning_content` 字段正常。

## 常见错误

| 报错 | 根因 | 处理 |
|---|---|---|
| `400 the prompt is longer than the context length currently available to the model` | 服务端 `--ctx-size` 太小，Ollama 默认 4096；`maxInputTokens` 只改客户端预算 | 用 `scripts/start-qwen4.bat`（128K 上下文） |
| `400 request (34518 tokens) exceeds the available context size (16384 tokens)` | WorkBuddy 5.13.2 对自定义 OpenAI 兼容模型发送完整会话历史（实测 34998 tokens），不受 `maxInputTokens=8192` 约束 | 服务端升到 `-c 131072 -ncmoe 5 -np 1`（显存 15884 MiB），保留旧 alias 无需重选模型；首轮长历史 prefill ~174s（200.93 tok/s），后续轮次复用 slot KV 缓存 |
| 连接被拒绝 / 超时 | 服务未启动，或被系统代理拦截 | 启动 `start-qwen4.bat`（脚本已清空 `HTTP_PROXY` 等变量），本机地址用 `127.0.0.1` |
| 模型 id 不匹配 | `--alias` 与 `models.json` 的 `id` 不一致 | 对齐为 `qwen4:35b-a3b-16k` |
| 有思考无正文 | 流式字段是 `delta.reasoning_content` 而非 `delta.content` | 解析两个字段；`max_tokens` 给足（≥4096） |
| 速度突然掉到 7~14 tok/s | CUDA 未加载，或 SD WebUI 占显存 | 查 `llama-server.exe` 模块列表是否含 `ggml-cuda.dll`；查 `nvidia-smi --query-compute-apps` |

## 验证脚本

```bash
python scripts/bench_local.py --url http://127.0.0.1:8080/v1/chat/completions \
  --model qwen4:35b-a3b-16k --max-tokens 300 --repeat 2
```

预期：decode 8~20 tok/s（受草稿接受率与主机内存压力影响），显存 ~15880 MiB。
