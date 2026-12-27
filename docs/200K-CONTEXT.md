# 200K 上下文：容量计算、实测与量化选型

## 1. 先算清楚 KV 与显存

Qwen4-35B-A3B 不是标准 41 层attention，而是**混合架构**：

- 30 层 Gated DeltaNet 线性注意力：recurrent state 固定，约 **69.81 MiB**，与上下文长度无关。
- 10 层稀疏注意力：主 KV + indexer KV 随上下文线性增长。

以 llama.cpp `-c 204800 -fa on -ctk q8_0 -ctv q8_0` 实际加载日志为准：

| 组成 | 大小 |
|---|---|
| 主 KV cache（q8_0，204800 cells） | 2125.00 MiB |
| indexer KV cache（204800 cells） | 531.25 MiB |
| recurrent state（RS） | 69.81 MiB |
| MTP 草稿 KV + indexer KV | 400.00 + 100.00 MiB |
| **KV/RS 合计** | **3226.06 MiB（约 3.15 GiB）** |

折算约 **15.8 KiB/token（含 MTP 草稿）**；不含草稿为 13.28 KiB/token。

Ollama 的 f16 KV 参考值（65536 tokens）：主 KV 1280 MiB + indexer KV 320 MiB + recurrent 71.49 MiB ≈ 25 KiB/token。

## 2. 关键结论：不需要更小量化

要让 Q4_K_M 权重 + 16K~200K KV 塞进 16GB 显存，真正的调节旋钮是 **`-ncmoe`**（把部分 MoE 专家层留 CPU），而不是降低权重量化：

- `-ncmoe 6`：每层约省 0.48GB 显存，共释放约 2.9GB，正好容纳 200K 的 q8_0 KV 与 MTP 草稿。
- 注意力层、共享专家、路由、PLE 查表依旧在 GPU / 内存映射，生成质量与 Q4_K_M 完全一致。
- 显存实测 **15826 / 16376 MiB**，仅余 236 MiB。

如果硬要 `-ncmoe 0`（全部专家进 GPU），代价是砍掉 MTP 草稿（省 ~1.8GB）或把 KV 降到 `q4_0`（省 ~1.3GB），两者都会牺牲速度或长上下文质量，不划算。

### 什么时候才考虑 Q2_K

官方 `Qwen4-35B-A3B-Q2_K` 体积 27.9GB（Q4_K_M 32.9GB，省 ~5GB），用 imatrix 校准 gate/up experts，down 层仍 Q4_K。只有在你**同时想跑 200K+ 且保持全部专家在 GPU、又不想停其他显存程序**时才值得；社区 IQ1_M 官方明确标注输出会崩，不要用。

更小的权重量化**不会减少 prefill 计算量**，200K 的长文档首 token 等待时间主要由算力与 KV 访存决定。

## 3. 实测数据

启动脚本：[`scripts/start-qwen4-200k.bat`](../scripts/start-qwen4-200k.bat)

```
-ngl 99 -ncmoe 6 -np 1 -c 204800 -fa on -ctk q8_0 -ctv q8_0
--lazy-mode off --spec-type draft-mtp --spec-draft-n-max 3
```

`-np 1` 让单槽独占 200K 上下文，避免多槽切分；`--lazy-mode off` 保持 PLE 表常驻，避免 disk random read 拖慢 prefill。

| 测试 | prompt tokens | prefill 速度 | TTFT | 显存 |
|---|---|---|---|---|
| 50K 冷 prefill | 50023 | 206.56 tok/s | 242.17 s | 15644 MiB |
| **195K 冷 prefill** | **195009** | **304.84 tok/s** | **639.71 s（10.66 min）** | 15561 MiB |
| 195K 后短 prompt decode | 50 | — | 1.85~14.58 s | 15500 MiB |

195K 测试完整通过：无 OOM、无崩溃，16 个输出 token 的 decode 17.43 tok/s；短 prompt 生成 300 tokens 的 decode 22.04~25.02 tok/s。50K 那次较慢主要受首次冷启动与页缓存影响，稳定后长上下文 prefill 约 **300 tok/s**。

> 参考：16K 配置下 4465 token 冷 prefill 为 520.7 tok/s、TTFT 11.8s；上下文变长后稀疏注意力 indexer 与 MoE 专家卸载开销上升，prefill 降到 ~300 tok/s 量级，200K 满上下文首 token 约 11 分钟。

## 4. 使用建议

- **WorkBuddy 日常对话继续用 16K 配置**（`start-qwen4.bat`），19.48 tok/s 且 TTFT 秒级；200K 配置的 prefill 要等数分钟到十几分钟，不适合普通对话。
- 需要读超长文档时再切 200K 配置，并把 WorkBuddy 的 `maxInputTokens` 临时提高（服务端与客户端都要改）。
- **Windows 不能用 `--kv-offload-dir`**：该参数官方标注仅 Linux / macOS 支持，Windows 下用 `-ncmoe` 调节显存即可。
- 若想跑 256K / 512K / 1M：在 `-ncmoe 6` 基础上继续加大 `-ncmoe`（每增加 1 约省 0.48GB），或临时用 Ollama 的 `q4_0` KV（实测 1M 可加载，但驻留 44.8GB 超物理内存、prefill 10 分钟以上）。

## 5. 其他可选旋钮

| 参数 | 效果 | 代价 |
|---|---|---|
| `-ncmoe 6 → 8~12` | 再省 1~3GB 显存，可上更大上下文 | decode 每增加 1 层约 -1~2 tok/s |
| `-ctk q4_0 -ctv q4_0` | KV 再减半（约省 1.3GB） | 长上下文检索质量下降 |
| `--spec-type none` | 省 ~1.8GB（草稿权重+KV） | 生成速度大幅下降，不推荐 |
| Q2_K 权重 | 省 ~5GB 权重空间 | 需重下 27.9GB，质量下降 |
