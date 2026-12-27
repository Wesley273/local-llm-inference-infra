"""Probe long-context prefill on llama-server (/v1/chat/completions)."""
import argparse, json, time, urllib.request

URL = 'http://127.0.0.1:8080'


def post(path, body, timeout=1200):
    req = urllib.request.Request(
        URL + path, data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def build_text(target_tokens, tag):
    # unique-ish mixture so the prompt cache cannot shortcut prefill
    base = (
        '高并发系统里首token时延受排队、连接建立、线程调度和KV缓存命中影响。'
        'Gated DeltaNet 线性注意力用固定 recurrent state 换取线性复杂度，'
        '稀疏注意力层的 KV 随上下文长度线性增长，需要量化或卸载到主机内存。'
    )
    chunks = []
    i = 0
    while True:
        chunks.append(f'[{tag}-{i}] ' + base)
        text = '\n'.join(chunks) + '\n请只回答：收到。'
        if i % 20 == 0:
            n = len(post('/tokenize', {'content': text})['tokens'])
            if n >= target_tokens:
                # trim roughly to target
                ratio = target_tokens / n
                cut = int(len(text) * ratio)
                text = text[:cut] + '\n请只回答：收到。'
                n = len(post('/tokenize', {'content': text})['tokens'])
                return text, n
        i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=195000)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--max-tokens', type=int, default=16)
    ap.add_argument('--model', default='qwen4:35b-a3b-200k')
    args = ap.parse_args()

    prompt, n = build_text(args.tokens, args.tag)
    print(f'built prompt: {n} tokens, {len(prompt)} chars', flush=True)

    body = {
        'model': args.model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': args.max_tokens,
        'temperature': 0.3,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    t0 = time.time()
    ttft = None
    text = ''
    usage = None
    req = urllib.request.Request(
        URL + '/v1/chat/completions', data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=2400) as resp:
        for raw in resp:
            line = raw.decode('utf-8', 'ignore').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            obj = json.loads(data)
            if obj.get('usage'):
                usage = obj['usage']
            delta = (obj.get('choices') or [{}])[0].get('delta') or {}
            part = delta.get('content') or delta.get('reasoning') or delta.get('reasoning_content') or ''
            if part:
                if ttft is None:
                    ttft = time.time() - t0
                text += part
    total = time.time() - t0
    print(json.dumps({
        'prompt_tokens': usage['prompt_tokens'] if usage else n,
        'completion_tokens': usage['completion_tokens'] if usage else -1,
        'ttft_s': round(ttft, 2) if ttft else None,
        'total_s': round(total, 2),
        'prefill_tok_s': round(usage['prompt_tokens'] / ttft, 1) if usage and ttft else None,
        'preview': text[:120],
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
