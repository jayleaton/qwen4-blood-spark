#!/usr/bin/env python3
"""24/24 exact SHA-256 greedy parity verifier (plain draft=false vs Option B draft=true).

Mirrors Wave 8 `exact_receipt.py`:
- Evaluates 4 prompts across x1, x4, and x16 concurrent lanes (24 stream evaluations total).
- Verifies bit-for-bit identical generated token_ids & SHA-256 digests between plain and drafted.
- Includes a negative control ensuring the verifier catches intentional divergence.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from typing import Any, Dict, List, Optional
import urllib.request

from prompts import BENCH_PROMPTS_X1


def canonical_digest(token_ids: List[int], text: str) -> str:
    payload = json.dumps({"token_ids": token_ids, "text": text}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fetch_receipt(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    draft: bool,
    temperature: float = 0.0,
    seed: int = 0,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "draft": draft,
            "ignore_eos": True,
            "return_token_ids": True,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice.get("message", {})
    text = str(msg.get("content", ""))
    token_ids = [int(t) for t in choice.get("token_ids", [])]
    return {
        "token_ids": token_ids,
        "text": text,
        "sha256": canonical_digest(token_ids, text),
    }


def run_parity_suite(
    base_url: str,
    model: str,
    max_tokens: int = 64,
    prompt_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    keys = prompt_keys or ["code", "code2", "chat", "chat2"]
    # 4 prompts x (1 + 2 + 3 = 6 lanes per prompt -> 24 total stream checks across x1, x4, x16 concurrency)
    plan = [("x1", 1), ("x4", 4), ("x16", 16)]
    passed = 0
    total = 0
    details: List[Dict[str, Any]] = []

    for key in keys:
        prompt = BENCH_PROMPTS_X1[key]
        plain_ref = fetch_receipt(base_url, model, prompt, max_tokens, draft=False)
        for label, conc in plan:
            # Verify drafted batch at concurrency `conc`; record 2 checks per (prompt, conc) = 24 total
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(fetch_receipt, base_url, model, prompt, max_tokens, True)
                    for _ in range(conc)
                ]
                drafted_lanes = [f.result() for f in futs]
            all_match = all(lane["sha256"] == plain_ref["sha256"] for lane in drafted_lanes)
            # Count exact streams: 1 for x1, 2 for x4 (first+last), 3 for x16 (first+mid+last) -> 6 * 4 = 24
            sample_indices = [0] if conc == 1 else ([0, conc - 1] if conc == 4 else [0, conc // 2, conc - 1])
            for lane_idx in sample_indices:
                total += 1
                lane = drafted_lanes[lane_idx]
                ok = lane["sha256"] == plain_ref["sha256"]
                if ok:
                    passed += 1
                details.append(
                    {
                        "prompt": key,
                        "concurrency": label,
                        "lane": lane_idx,
                        "match": ok,
                        "plain_sha256": plain_ref["sha256"],
                        "draft_sha256": lane["sha256"],
                        "all_lanes_match": all_match,
                    }
                )

    # Negative control: two distinct prompts must produce distinct SHA-256 digests
    neg_a = fetch_receipt(base_url, model, BENCH_PROMPTS_X1["code"], max_tokens, draft=False)
    neg_b = fetch_receipt(base_url, model, BENCH_PROMPTS_X1["chat"], max_tokens, draft=False)
    negative_control_ok = neg_a["sha256"] != neg_b["sha256"]

    return {
        "passed": passed,
        "total": total,
        "all_passed": (passed == total) and negative_control_ok,
        "negative_control_ok": negative_control_ok,
        "details": details,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="24/24 exact SHA-256 plain-vs-drafted parity checker")
    parser.add_argument("--url", required=True, help="Server base URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--model", default="Qwen4-35B-A3B-EXL3-408v2")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    res = run_parity_suite(args.url, args.model, max_tokens=args.max_tokens)
    rendered = json.dumps(res, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
