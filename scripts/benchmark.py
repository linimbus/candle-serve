#!/usr/bin/env python3
"""Benchmark a running candle-serve instance.

Usage:
    python3 scripts/benchmark.py
    python3 scripts/benchmark.py --base-url http://127.0.0.1:8080
    python3 scripts/benchmark.py --json-out /tmp/bench.json

Uses only the Python standard library.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

BASE = "http://127.0.0.1:8080"
API_KEY: Optional[str] = None


def post(path: str, payload: Dict[str, Any], timeout: float = 600.0) -> Tuple[Dict[str, Any], float]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(BASE + path, data=body, headers=headers, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    return data, time.perf_counter() - start


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
    return values[idx]


def summarize(values: List[float]) -> Dict[str, float]:
    return {
        "mean_ms": statistics.mean(values) * 1000.0,
        "p50_ms": percentile(values, 0.50) * 1000.0,
        "p95_ms": percentile(values, 0.95) * 1000.0,
        "min_ms": min(values) * 1000.0,
        "n": len(values),
    }


def embed_case(model: str, name: str, texts: List[str], iters: int) -> Dict[str, Any]:
    payload = {"model": model, "input": texts}
    # Cold request (also loads the model on first use).
    first, first_s = post("/v1/embeddings", payload)
    cold_ms = first_s * 1000.0
    prompt_tokens = int(first.get("usage", {}).get("prompt_tokens", 0))
    # Warm-up
    post("/v1/embeddings", payload)
    times = []
    for _ in range(iters):
        _, elapsed = post("/v1/embeddings", payload)
        times.append(elapsed)
    s = summarize(times)
    s.update(
        {
            "model": model,
            "case": name,
            "n_texts": len(texts),
            "prompt_tokens": prompt_tokens,
            "cold_ms": cold_ms,
            "texts_per_s": len(texts) / statistics.mean(times),
            "tokens_per_s": prompt_tokens / statistics.mean(times),
        }
    )
    return s


def chat_case(model: str, name: str, messages: List[Dict[str, str]], max_tokens: int, iters: int) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
    }
    first, first_s = post("/v1/chat/completions", payload)
    cold_ms = first_s * 1000.0
    usage = first.get("usage", {})
    # Warm-up
    post("/v1/chat/completions", payload)
    times = []
    sample = ""
    for _ in range(iters):
        data, elapsed = post("/v1/chat/completions", payload)
        times.append(elapsed)
        sample = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    s = summarize(times)
    mean = statistics.mean(times)
    completion_tokens = int(usage.get("completion_tokens", 0))
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    s.update(
        {
            "model": model,
            "case": name,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cold_ms": cold_ms,
            "output_tokens_per_s": completion_tokens / mean if mean else 0.0,
            "total_tokens_per_s": (prompt_tokens + completion_tokens) / mean if mean else 0.0,
            "sample": sample[:160].replace("\n", " "),
        }
    )
    return s


def stream_case(model: str, name: str, messages: List[Dict[str, str]], max_tokens: int, iters: int) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ttfts: List[float] = []
    totals: List[float] = []
    steady: List[float] = []
    usage: Dict[str, Any] = {}
    sample = ""

    for _ in range(iters):
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"
        req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers=headers, method="POST")
        start = time.perf_counter()
        first_content_at: Optional[float] = None
        last_content_at: Optional[float] = None
        text = ""
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload_str = line[6:]
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                if "usage" in chunk and chunk["usage"]:
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        if first_content_at is None:
                            first_content_at = now
                        last_content_at = now
                        text += content

        end = time.perf_counter()
        if first_content_at is None:
            raise RuntimeError("stream returned no content")
        ttfts.append(first_content_at - start)
        totals.append(end - start)
        completion_tokens = int(usage.get("completion_tokens", 0))
        if completion_tokens > 1 and last_content_at and last_content_at > first_content_at:
            steady.append((completion_tokens - 1) / (last_content_at - first_content_at))
        sample = text

    s = summarize(ttfts)
    s.update(
        {
            "model": model,
            "case": name,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "ttft_ms_mean": statistics.mean(ttfts) * 1000.0,
            "ttft_ms_p50": percentile(ttfts, 0.50) * 1000.0,
            "total_ms_mean": statistics.mean(totals) * 1000.0,
            "steady_tokens_per_s": statistics.mean(steady) if steady else 0.0,
            "sample": sample[:160].replace("\n", " "),
        }
    )
    return s


def print_embedding(rows: List[Dict[str, Any]]) -> None:
    print("\n### Embedding")
    print("| model | case | texts | tokens | mean ms | p50 ms | p95 ms | cold ms | texts/s | tokens/s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['model']} | {r['case']} | {r['n_texts']} | {r['prompt_tokens']} | "
            f"{r['mean_ms']:.1f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['cold_ms']:.1f} | "
            f"{r['texts_per_s']:.1f} | {r['tokens_per_s']:.1f} |"
        )


def print_chat(rows: List[Dict[str, Any]]) -> None:
    print("\n### Chat (non-stream)")
    print("| model | case | prompt tok | out tok | mean ms | p50 ms | p95 ms | cold ms | out tok/s | total tok/s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['model']} | {r['case']} | {r['prompt_tokens']} | {r['completion_tokens']} | "
            f"{r['mean_ms']:.1f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['cold_ms']:.1f} | "
            f"{r['output_tokens_per_s']:.1f} | {r['total_tokens_per_s']:.1f} |"
        )


def print_stream(rows: List[Dict[str, Any]]) -> None:
    print("\n### Chat (stream)")
    print("| model | case | prompt tok | out tok | TTFT mean ms | TTFT p50 ms | total mean ms | steady tok/s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['model']} | {r['case']} | {r['prompt_tokens']} | {r['completion_tokens']} | "
            f"{r['ttft_ms_mean']:.1f} | {r['ttft_ms_p50']:.1f} | {r['total_ms_mean']:.1f} | "
            f"{r['steady_tokens_per_s']:.1f} |"
        )


def main() -> int:
    global BASE, API_KEY
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-chat", action="store_true")
    args = parser.parse_args()
    BASE = args.base_url.rstrip("/")
    API_KEY = args.api_key

    long_zh = (
        "人工智能是研究如何让计算机模拟人类智能的学科，涵盖机器学习、自然语言处理、"
        "计算机视觉和知识推理等方向。近年来，大规模预训练模型显著提升了文本理解、"
        "代码生成和多模态任务的效果，同时也带来了算力消耗、数据隐私和结果可靠性等挑战。"
    ) * 12
    long_en = (
        "Artificial intelligence is the study of building systems that can perceive, reason, "
        "and act. Recent progress in large language models has improved text understanding, "
        "code generation, and multimodal reasoning, while raising questions about compute cost, "
        "privacy, and reliability. "
    ) * 12

    emb_rows: List[Dict[str, Any]] = []
    if not args.skip_embeddings:
        bge_texts = ["今天天气很好", "股票市场下跌", "机器学习模型部署"]
        xlm_texts = ["今天天气很好", "股票市场下跌", "机器学习模型部署"]
        emb_rows += [
            embed_case("bge-m3", "short x1 (q)", ["今天天气很好"], 20),
            embed_case("bge-m3", "short x8", bge_texts * 3, 10),
            embed_case("bge-m3", "short x32", bge_texts * 10 + bge_texts[:2], 5),
            embed_case("bge-m3", "long x1", [long_zh], 3),
            embed_case("xlm-roberta-base", "short x1 (q)", ["今天天气很好"], 20),
            embed_case("xlm-roberta-base", "short x8", xlm_texts * 3, 10),
            embed_case("xlm-roberta-base", "short x32", xlm_texts * 10 + xlm_texts[:2], 5),
            embed_case("xlm-roberta-base", "long x1", [long_zh], 3),
        ]

    chat_rows: List[Dict[str, Any]] = []
    stream_rows: List[Dict[str, Any]] = []
    if not args.skip_chat:
        qwen_short = [{"role": "user", "content": "用一句话解释什么是机器学习。"}]
        qwen_medium = [{"role": "user", "content": "请分点说明 Rust 语言的五个优点，每点一句话。"}]
        qwen_long = [{"role": "user", "content": long_zh + "\n\n请用一句话总结上文。"}]
        smol_short = [{"role": "user", "content": "Explain machine learning in one sentence."}]
        smol_medium = [{"role": "user", "content": "List five advantages of Rust, one sentence each."}]
        smol_long = [{"role": "user", "content": long_en + "\n\nSummarize the text in one sentence."}]

        chat_rows += [
            chat_case("qwen2.5-0.5b-instruct", "short -> 64", qwen_short, 64, 5),
            chat_case("qwen2.5-0.5b-instruct", "medium -> 128", qwen_medium, 128, 3),
            chat_case("qwen2.5-0.5b-instruct", "long prompt -> 32", qwen_long, 32, 3),
            chat_case("smollm2-360m-instruct", "short -> 64", smol_short, 64, 5),
            chat_case("smollm2-360m-instruct", "medium -> 128", smol_medium, 128, 3),
            chat_case("smollm2-360m-instruct", "long prompt -> 32", smol_long, 32, 3),
        ]
        stream_rows += [
            stream_case("qwen2.5-0.5b-instruct", "short -> 96", qwen_short, 96, 3),
            stream_case("smollm2-360m-instruct", "short -> 96", smol_short, 96, 3),
        ]

    print(f"candle-serve benchmark @ {BASE}")
    print(f"host time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if emb_rows:
        print_embedding(emb_rows)
    if chat_rows:
        print_chat(chat_rows)
    if stream_rows:
        print_stream(stream_rows)
    if chat_rows or stream_rows:
        print("\n### Sample outputs")
        for r in chat_rows + stream_rows:
            print(f"- {r['model']} / {r['case']}: {r['sample']}")

    result = {"embedding": emb_rows, "chat": chat_rows, "stream": stream_rows}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nJSON written to {args.json_out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        sys.exit(130)
