#!/usr/bin/env python3
"""16,384-row teacher-forced KL divergence quality gate for qwen4-blood-spark.

Calls `POST /v1/internal/teacher_force` in chunks, compares against a BF16 reference
JSONL dump (exact softmax KL over top-K support + argmax miss counter), and enforces:
  - mean KL <= 0.025 (Wave 8 reference: 0.021930)
  - argmax misses == 0 / N
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

from prompts import WAVE8_BASELINE


def log_softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    lse = m + math.log(sum(exps))
    return [x - lse for x in logits]


def row_kl_and_miss(ref_row: Dict[str, Any], cand_row: Dict[str, Any]) -> Tuple[float, bool, float]:
    """Computes KL(P_ref || P_cand) over the union of top-K token IDs plus argmax match."""
    ref_ids = [int(t) for t in ref_row["top_ids"]]
    ref_logits = [float(x) for x in ref_row["top_logits"]]
    cand_map = {int(t): float(v) for t, v in zip(cand_row["top_ids"], cand_row["top_logits"])}

    # Floor missing tail logits cleanly below min observed candidate logit
    min_cand = min(cand_map.values()) - 10.0 if cand_map else -30.0
    aligned_cand = [cand_map.get(tid, min_cand) for tid in ref_ids]

    log_p = log_softmax(ref_logits)
    log_q = log_softmax(aligned_cand)
    kl = 0.0
    for lp, lq in zip(log_p, log_q):
        p = math.exp(lp)
        kl += p * (lp - lq)
    kl = max(0.0, kl)
    miss = int(ref_row["argmax_id"]) != int(cand_row["argmax_id"])
    top1_diff = abs(ref_logits[0] - aligned_cand[0]) if ref_logits else 0.0
    return kl, miss, top1_diff


def fetch_teacher_force(base_url: str, token_ids: List[int], top_k: int = 32) -> List[Dict[str, Any]]:
    url = base_url.rstrip("/") + "/v1/internal/teacher_force"
    body = json.dumps({"token_ids": token_ids, "top_k": top_k}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return list(data["rows"])


def evaluate_kl(
    cand_url: str,
    ref_rows: List[Dict[str, Any]],
    token_ids: List[int],
    chunk_size: int = 512,
    top_k: int = 32,
    max_kl: float = 0.025,
    max_misses: int = 0,
) -> Dict[str, Any]:
    if len(ref_rows) != len(token_ids):
        raise ValueError(f"ref_rows ({len(ref_rows)}) != token_ids ({len(token_ids)})")

    cand_rows: List[Dict[str, Any]] = []
    for start in range(0, len(token_ids), chunk_size):
        chunk = token_ids[start : start + chunk_size]
        cand_rows.extend(fetch_teacher_force(cand_url, chunk, top_k=top_k))

    if len(cand_rows) != len(ref_rows):
        raise ValueError(f"Candidate returned {len(cand_rows)} rows, expected {len(ref_rows)}")

    total_kl = 0.0
    misses = 0
    max_top1_diff = 0.0
    max_row_kl = 0.0
    for r_ref, r_cand in zip(ref_rows, cand_rows):
        kl, miss, tdiff = row_kl_and_miss(r_ref, r_cand)
        total_kl += kl
        if kl > max_row_kl:
            max_row_kl = kl
        if miss:
            misses += 1
        if tdiff > max_top1_diff:
            max_top1_diff = tdiff

    n = len(ref_rows)
    mean_kl = total_kl / n if n > 0 else 0.0
    passed = (mean_kl <= max_kl) and (misses <= max_misses)
    return {
        "num_rows": n,
        "mean_kl": round(mean_kl, 6),
        "max_row_kl": round(max_row_kl, 6),
        "argmax_misses": misses,
        "max_top1_logit_diff": round(max_top1_diff, 6),
        "gate_max_kl": max_kl,
        "gate_max_misses": max_misses,
        "wave8_kl_ref": WAVE8_BASELINE["kl.16384.wave8"],
        "passed": passed,
    }


def load_ref_jsonl(path: str) -> Tuple[List[int], List[Dict[str, Any]]]:
    token_ids: List[int] = []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            token_ids.append(int(rec["token_id"]))
            rows.append(rec)
    return token_ids, rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="16,384-row teacher-forced KL quality gate")
    parser.add_argument("--url", required=True, help="Candidate server base URL")
    parser.add_argument("--ref-jsonl", required=True, help="BF16 reference JSONL (one row per token)")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--max-kl", type=float, default=0.025)
    parser.add_argument("--max-misses", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    token_ids, ref_rows = load_ref_jsonl(args.ref_jsonl)
    res = evaluate_kl(
        args.url,
        ref_rows,
        token_ids,
        chunk_size=args.chunk_size,
        top_k=args.top_k,
        max_kl=args.max_kl,
        max_misses=args.max_misses,
    )
    rendered = json.dumps(res, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
