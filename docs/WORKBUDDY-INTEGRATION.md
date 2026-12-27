# WorkBuddy 接入本地 llama.cpp

## 配置

WorkBuddy 自定义模型配置文件：`C:\Users\wesley\.workbuddy\models.json`

```json
[
  {
    "id": "qwen4:35b-a3b-16k",
    "name": "Qwen4 35B A3B (llama.cpp 本地 16K)",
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

服务端必须给出匹配的 `--alias qwen4:35b-a3b-16k`（见 `scripts/start-qwen4.bat`），否则模型 id 对不上。

## 切换步骤

1. 双击 `scripts/start-qwen4.bat`，等待 `/health` 返回 `{"status":"ok"}`（约 45 秒）。
2. 确认 `GET http://127.0.0.1:8080/v1/models` 返回 `qwen4:35b-a3b-16k`。
3. 在 WorkBuddy 模型选择器里**重新选择一次**自定义模型条目（改完 `models.json` 不会自动刷新当前会话选中项）。
4. 验证一次带 tools 的对话，确认 `tool_calls` 与 `reasoning_content` 字段正常。

## 常见错误

| 报错 | 根因 | 处理 |
|---|---|---|
| `400 the prompt is longer than the context length currently available to the model` | 服务端 `--ctx-size` 太小，Ollama 默认 4096；`maxInputTokens` 只改客户端预算 | 16K 服务用 `--ctx-size 16384`，并设 `maxInputTokens=8192` 给 system/tools 留余量 |
| 连接被拒绝 / 超时 | 服务未启动，或被系统代理拦截 | 启动 `start-qwen4.bat`（脚本已清空 `HTTP_PROXY` 等变量），本机地址用 `127.0.0.1` |
| 模型 id 不匹配 | `--alias` 与 `models.json` 的 `id` 不一致 | 对齐为 `qwen4:35b-a3b-16k` |
| 有思考无正文 | 流式字段是 `delta.reasoning_content` 而非 `delta.content` | 解析两个字段；`max_tokens` 给足（≥4096） |
| 速度突然掉到 7~14 tok/s | CUDA 未加载，或 SD WebUI 占显存 | 查 `llama-server.exe` 模块列表是否含 `ggml-cuda.dll`；查 `nvidia-smi --query-compute-apps` |

## 验证脚本

```bash
python scripts/bench_local.py --url http://127.0.0.1:8080/v1/chat/completions \
  --model qwen4:35b-a3b-16k --max-tokens 300 --repeat 2
```

预期：约 19 tok/s，显存 ~15900 MiB。
