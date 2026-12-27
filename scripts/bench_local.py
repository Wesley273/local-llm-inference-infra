import argparse, json, time, urllib.request

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8080/v1/chat/completions')
    ap.add_argument('--model', default='qwen4')
    ap.add_argument('--max-tokens', type=int, default=300)
    ap.add_argument('--prompt', default='用中文写一段约150字的关于高并发下首token时延抖动的技术分析，直接给正文，不要列表。')
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--long-prompt', type=int, default=0, help='pad prompt with repeated technical text to ~N chars')
    ap.add_argument('--tag', default='', help='unique prefix to defeat prompt cache')
    args = ap.parse_args()

    prompt = args.prompt
    if args.long_prompt:
        pad = '高并发系统里首token时延受排队、连接建立、线程调度和KV缓存命中影响。' * 200
        prompt = pad[:args.long_prompt] + '\n\n' + prompt
    if args.tag:
        prompt = args.tag + '\n' + prompt

    for r in range(args.repeat):
        body = {
            'model': args.model,
            'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': args.max_tokens,
            'temperature': 0.3,
            'stream': True,
            'stream_options': {'include_usage': True},
        }
        req = urllib.request.Request(
            args.url, data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'})
        t0 = time.time()
        ttft = None
        chunks = 0
        text = ''
        usage = None
        with urllib.request.urlopen(req, timeout=600) as resp:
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
                    chunks += 1
                    text += part
        total = time.time() - t0
        comp = usage['completion_tokens'] if usage else chunks
        prm = usage['prompt_tokens'] if usage else -1
        print(json.dumps({
            'run': r + 1,
            'prompt_tokens': prm,
            'completion_tokens': comp,
            'ttft_s': round(ttft, 3) if ttft else None,
            'total_s': round(total, 3),
            'tok_s': round(comp / total, 2),
            'decode_tok_s': round(comp / max(total - (ttft or 0), 1e-6), 2),
            'preview': text[:80],
        }, ensure_ascii=False))

if __name__ == '__main__':
    main()
