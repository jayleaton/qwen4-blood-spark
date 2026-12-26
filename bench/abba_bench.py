#!/usr/bin/env python3
"""Paired ABBA benchmark harness for qwen4-blood-spark (Wave-8 comparable).

Measures prefill (8K/32K), plain x1 decode, Option B drafted x1 (code/code2/chat/chat2),
batched copies (x4/x16), distinct N=1/8/16/32, and sparkDash c=32 (code/structured/json/prose),
comparing medians/peaks and ABBA drift noise bands against Wave 8 baselines.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

from prompts import (
    BENCH_PROMPTS_X1,
    DISTINCT_32_PROMPTS,
    SPARKDASH_C32_PROMPTS,
    WAVE8_BASELINE,
    WAVE8_PROMPTS_X1,
    make_real_text_prefill_prompt,
)


def drop_page_cache(model_dir: Optional[str]) -> int:
    """Advise the OS page cache to drop model files between paired ABBA arms (no sudo required)."""
    if not model_dir or not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return 0
    dropped = 0
    for root, _, files in os.walk(model_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                fd = os.open(fpath, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    dropped += 1
                finally:
                    os.close(fd)
            except OSError:
                continue
    return dropped


def post_json(base_url: str, path: str, payload: Dict[str, Any], timeout_s: float = 300.0) -> Tuple[Dict[str, Any], float]:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_s = time.perf_counter() - t0
    return json.loads(raw), elapsed_s


def run_single_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    draft: bool,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 0,
        "draft": draft,
        "ignore_eos": True,
        "enable_thinking": enable_thinking,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    resp, wall_s = post_json(base_url, "/v1/chat/completions", payload)
    usage = resp.get("usage", {})
    tf = resp.get("tensorfold", {})
    spec = resp.get("speculative", {})
    prefill_ms = float(tf.get("prefill_ms", 0.0))
    if prefill_ms <= 0.0 and float(tf.get("prefill_seconds", 0.0)) > 0.0:
        prefill_ms = float(tf["prefill_seconds"]) * 1000.0
    decode_ms = float(tf.get("decode_ms", 0.0))
    if decode_ms <= 0.0 and float(tf.get("seconds", 0.0)) > 0.0:
        decode_ms = float(tf["seconds"]) * 1000.0
    mean_accept = float(tf.get("mean_accept_len", 0.0))
    if mean_accept <= 0.0:
        mean_accept = float(spec.get("tokens_per_round", 1.0)) if isinstance(spec, dict) else 1.0
    return {
        "wall_s": wall_s,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "mean_accept_len": mean_accept if mean_accept > 0.0 else 1.0,
    }


def run_concurrent_batch(
    base_url: str,
    model: str,
    prompts: List[str],
    max_tokens: int,
    draft: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futs = [
            pool.submit(run_single_chat, base_url, model, p, max_tokens, draft)
            for p in prompts
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    total_gen = sum(r["completion_tokens"] for r in results)
    total_prompt = sum(r["prompt_tokens"] for r in results)
    mean_acc = statistics.mean(r["mean_accept_len"] for r in results) if results else 1.0
    tok_s = total_gen / wall_s if wall_s > 0 else 0.0
    return {
        "tok_s": tok_s,
        "wall_s": wall_s,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_gen,
        "mean_accept_len": mean_acc,
    }


def measure_cell(
    base_url: str,
    model: str,
    cell: str,
    max_tokens: int,
    prompt_pack: str = "blood",
    round_idx: int = 0,
    plain_url: Optional[str] = None,
) -> Dict[str, Any]:
    x1_prompts = WAVE8_PROMPTS_X1 if prompt_pack == "wave8" else BENCH_PROMPTS_X1
    if cell == "cold.8192":
        seed_off = 1 + round_idx * 10000
        r = run_single_chat(base_url, model, make_real_text_prefill_prompt(8192, seed_off), max_tokens=1, draft=False)
        denom_s = (r["prefill_ms"] / 1000.0) if r["prefill_ms"] > 0 else r["wall_s"]
        return {"tok_s": r["prompt_tokens"] / denom_s if denom_s > 0 else 0.0, **r}
    if cell == "cold.32768":
        seed_off = 100000 + round_idx * 10000
        r = run_single_chat(base_url, model, make_real_text_prefill_prompt(32768, seed_off), max_tokens=1, draft=False)
        denom_s = (r["prefill_ms"] / 1000.0) if r["prefill_ms"] > 0 else r["wall_s"]
        return {"tok_s": r["prompt_tokens"] / denom_s if denom_s > 0 else 0.0, **r}
    if cell == "plain.x1":
        target_url = plain_url or base_url
        r = run_single_chat(target_url, model, x1_prompts["code"], max_tokens=max_tokens, draft=False)
        if r["decode_ms"] > 0:
            decode_toks = max(r["completion_tokens"] - 1, 1)
            tok_s = decode_toks / (r["decode_ms"] / 1000.0)
        else:
            tok_s = r["completion_tokens"] / r["wall_s"] if r["wall_s"] > 0 else 0.0
        return {"tok_s": tok_s, **r}
    if cell.startswith("spec.x1."):
        key = cell.split(".", 2)[2]
        r = run_single_chat(base_url, model, x1_prompts[key], max_tokens=max_tokens, draft=True)
        if r["decode_ms"] > 0:
            decode_toks = max(r["completion_tokens"] - 1, 1)
            tok_s = decode_toks / (r["decode_ms"] / 1000.0)
        else:
            tok_s = r["completion_tokens"] / r["wall_s"] if r["wall_s"] > 0 else 0.0
        return {"tok_s": tok_s, **r}
    if cell == "copies.x4":
        return run_concurrent_batch(base_url, model, [x1_prompts["code"]] * 4, max_tokens=max_tokens, draft=True)
    if cell == "copies.x16":
        return run_concurrent_batch(base_url, model, [x1_prompts["code"]] * 16, max_tokens=max_tokens, draft=True)
    if cell.startswith("distinct.n"):
        n = int(cell.split("distinct.n", 1)[1])
        return run_concurrent_batch(base_url, model, DISTINCT_32_PROMPTS[:n], max_tokens=max_tokens, draft=True)
    if cell.startswith("sparkdash.c32."):
        cat = cell.split(".", 2)[2]
        return run_concurrent_batch(base_url, model, [SPARKDASH_C32_PROMPTS[cat]] * 32, max_tokens=max_tokens, draft=True)
    raise ValueError(f"Unknown benchmark cell: {cell}")


def summarize_samples(samples: List[float]) -> Dict[str, float]:
    s_sorted = sorted(samples)
    med = statistics.median(s_sorted)
    peak = max(s_sorted)
    p95_idx = min(len(s_sorted) - 1, int(0.95 * (len(s_sorted) - 1)))
    noise_pct = ((max(s_sorted) - min(s_sorted)) / med * 100.0) if med > 0 and len(s_sorted) > 1 else 0.0
    return {
        "median_tok_s": round(med, 2),
        "peak_tok_s": round(peak, 2),
        "p95_tok_s": round(s_sorted[p95_idx], 2),
        "noise_band_pct": round(noise_pct, 2),
    }


def run_abba_suite(
    url_a: str,
    url_b: Optional[str],
    model: str,
    cells: List[str],
    rounds: int,
    max_tokens: int,
    prompt_pack: str = "blood",
    drop_cache_dir: Optional[str] = None,
    plain_url_a: Optional[str] = None,
    plain_url_b: Optional[str] = None,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "model": model,
        "prompt_pack": prompt_pack,
        "rounds": rounds,
        "max_tokens": max_tokens,
        "cells": {},
    }
    for cell in cells:
        a_vals: List[float] = []
        b_vals: List[float] = []
        a_acc: List[float] = []
        b_acc: List[float] = []
        order = ["A", "B", "B", "A"] if url_b else ["A"]
        sample_idx = 0
        for _ in range(rounds):
            prev_side: Optional[str] = None
            for side in order:
                if drop_cache_dir and prev_side is not None and prev_side != side:
                    drop_page_cache(drop_cache_dir)
                url = url_a if side == "A" else str(url_b)
                p_url = plain_url_a if side == "A" else plain_url_b
                res = measure_cell(
                    url,
                    model,
                    cell,
                    max_tokens,
                    prompt_pack=prompt_pack,
                    round_idx=sample_idx,
                    plain_url=p_url,
                )
                sample_idx += 1
                prev_side = side
                if side == "A":
                    a_vals.append(res["tok_s"])
                    a_acc.append(res.get("mean_accept_len", 1.0))
                else:
                    b_vals.append(res["tok_s"])
                    b_acc.append(res.get("mean_accept_len", 1.0))
        a_sum = summarize_samples(a_vals)
        a_sum["mean_accept_len"] = round(statistics.mean(a_acc), 3) if a_acc else 1.0
        entry: Dict[str, Any] = {"A": a_sum}
        wave8 = WAVE8_BASELINE.get(cell)
        if wave8 is not None:
            entry["wave8_baseline_tok_s"] = wave8
            entry["vs_wave8_pct"] = round((a_sum["median_tok_s"] - wave8) / wave8 * 100.0, 2)
        if url_b and b_vals:
            b_sum = summarize_samples(b_vals)
            b_sum["mean_accept_len"] = round(statistics.mean(b_acc), 3) if b_acc else 1.0
            entry["B"] = b_sum
            if b_sum["median_tok_s"] > 0:
                entry["a_vs_b_pct"] = round(
                    (a_sum["median_tok_s"] - b_sum["median_tok_s"]) / b_sum["median_tok_s"] * 100.0, 2
                )
        report["cells"][cell] = entry
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wave-8 comparable paired ABBA speed harness")
    parser.add_argument("--url-a", required=True, help="Candidate server base URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--url-b", default=None, help="Optional baseline server base URL for paired ABBA")
    parser.add_argument("--plain-url-a", default=None, help="Optional separate no-drafts URL for arm A plain.x1")
    parser.add_argument("--plain-url-b", default=None, help="Optional separate no-drafts URL for arm B plain.x1")
    parser.add_argument("--model", default="Qwen4-35B-A3B-EXL3-408v2")
    parser.add_argument(
        "--prompt-pack",
        choices=["blood", "wave8"],
        default="blood",
        help="Prompt pack for x1/copies cells (both arms always run identical prompts)",
    )
    parser.add_argument(
        "--drop-cache-dir",
        default=None,
        help="Optional model directory to posix_fadvise(DONTNEED) between A and B arms",
    )
    parser.add_argument(
        "--cells",
        default="plain.x1,spec.x1.code,spec.x1.chat,copies.x4,distinct.n8",
        help="Comma-separated list of cells",
    )
    parser.add_argument("--rounds", type=int, default=2, help="Number of ABBA pairs (or A samples if solo)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    report = run_abba_suite(
        args.url_a,
        args.url_b,
        args.model,
        cells,
        args.rounds,
        args.max_tokens,
        prompt_pack=args.prompt_pack,
        drop_cache_dir=args.drop_cache_dir,
        plain_url_a=args.plain_url_a,
        plain_url_b=args.plain_url_b,
    )
    rendered = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
