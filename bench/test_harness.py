#!/usr/bin/env python3
"""End-to-end self-test for bench/ (ABBA speed harness, 24/24 parity check, and KL gate)."""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
from typing import Any, Dict, List

import abba_bench
import kl_gate
import parity_check
import prompts


class _MockQwen4Handler(BaseHTTPRequestHandler):
    logit_noise: float = 0.0
    force_miss: bool = False

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "ready": True, "engine": "qwen4-blood-spark"})
            return
        if self.path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": "Qwen4-35B-A3B-EXL3-408v2"}]})
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/v1/chat/completions":
            if "enable_thinking" not in body or "chat_template_kwargs" not in body:
                self._send_json(400, {"error": {"message": "missing enable_thinking fields"}})
                return
            msg_text = body["messages"][-1]["content"]
            max_tokens = int(body.get("max_tokens", 16))
            draft = bool(body.get("draft", True))
            ret_ids = bool(body.get("return_token_ids", False))
            # Deterministic token sequence derived strictly from prompt text (draft-invariant!)
            digest = hashlib.sha256(msg_text.encode("utf-8")).digest()
            tok_ids = [1000 + ((digest[i % len(digest)] + i * 7) % 500) for i in range(max_tokens)]
            text = " ".join(f"t{t}" for t in tok_ids[:8])
            prompt_tokens = max(1, len(msg_text) // 4)
            choice: Dict[str, Any] = {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length",
            }
            if ret_ids:
                choice["token_ids"] = tok_ids
            self._send_json(
                200,
                {
                    "id": "cmpl-mock",
                    "object": "chat.completion",
                    "model": body.get("model", "Qwen4-35B-A3B-EXL3-408v2"),
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(tok_ids),
                        "total_tokens": prompt_tokens + len(tok_ids),
                    },
                    "tensorfold": {
                        "engine": "qwen4-blood-spark",
                        "draft_enabled": draft,
                        "prefill_ms": 0.0,
                        "decode_ms": 0.0,
                        "mean_accept_len": 3.5 if draft else 1.0,
                    },
                },
            )
            return

        if self.path == "/v1/internal/teacher_force":
            tids: List[int] = [int(t) for t in body["token_ids"]]
            rows = []
            for tid in tids:
                base = (tid * 3 + 5) % 1000
                argmax = (base + 1) % 1000 if self.force_miss else base
                rows.append(
                    {
                        "argmax_id": argmax,
                        "top_ids": [base, (base + 1) % 1000, (base + 2) % 1000, (base + 3) % 1000],
                        "top_logits": [
                            6.0 - self.logit_noise,
                            2.5 + self.logit_noise,
                            1.0,
                            0.2,
                        ],
                    }
                )
            self._send_json(200, {"object": "teacher_force", "num_rows": len(rows), "rows": rows})
            return

        self._send_json(404, {"error": {"message": "not found"}})


class _BacklogHTTPServer(ThreadingHTTPServer):
    request_queue_size = 128


class BenchHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _BacklogHTTPServer(("127.0.0.1", 0), _MockQwen4Handler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_prompts_integrity(self) -> None:
        self.assertEqual(len(prompts.BENCH_PROMPTS_X1), 4)
        self.assertEqual(len(prompts.WAVE8_PROMPTS_X1), 4)
        self.assertEqual(len(prompts.DISTINCT_32_PROMPTS), 32)
        self.assertEqual(set(prompts.SPARKDASH_C32_PROMPTS.keys()), {"code", "structured", "json", "prose"})
        p8k = prompts.make_real_text_prefill_prompt(8192)
        self.assertGreaterEqual(len(p8k), 32000)
        self.assertNotEqual(
            prompts.make_real_text_prefill_prompt(8192, 1),
            prompts.make_real_text_prefill_prompt(8192, 10001),
        )

    def test_abba_bench_end_to_end(self) -> None:
        for pack in ("blood", "wave8"):
            report = abba_bench.run_abba_suite(
                url_a=self.base_url,
                url_b=self.base_url,
                model="Qwen4-35B-A3B-EXL3-408v2",
                cells=["cold.8192", "plain.x1", "spec.x1.code", "copies.x4", "distinct.n8", "sparkdash.c32.code"],
                rounds=1,
                max_tokens=16,
                prompt_pack=pack,
            )
            self.assertEqual(report["prompt_pack"], pack)
            for cell in ["cold.8192", "plain.x1", "spec.x1.code", "copies.x4", "distinct.n8", "sparkdash.c32.code"]:
                self.assertIn(cell, report["cells"])
                self.assertGreater(report["cells"][cell]["A"]["median_tok_s"], 0.0)
                self.assertIn("B", report["cells"][cell])
                self.assertIn("wave8_baseline_tok_s", report["cells"][cell])

    def test_parity_24_of_24(self) -> None:
        res = parity_check.run_parity_suite(self.base_url, "Qwen4-35B-A3B-EXL3-408v2", max_tokens=16)
        self.assertEqual(res["total"], 24)
        self.assertEqual(res["passed"], 24)
        self.assertTrue(res["negative_control_ok"])
        self.assertTrue(res["all_passed"])

    def test_kl_gate_pass_and_fail_detection(self) -> None:
        tids = list(range(1, 257))
        _MockQwen4Handler.logit_noise = 0.0
        _MockQwen4Handler.force_miss = False
        ref_rows = kl_gate.fetch_teacher_force(self.base_url, tids, top_k=4)

        # Exact match -> KL == 0.0, 0 misses -> PASS
        res_exact = kl_gate.evaluate_kl(self.base_url, ref_rows, tids, chunk_size=64, top_k=4)
        self.assertTrue(res_exact["passed"])
        self.assertEqual(res_exact["mean_kl"], 0.0)
        self.assertEqual(res_exact["argmax_misses"], 0)

        # Mild quantization noise -> KL > 0 but <= 0.025, 0 misses -> PASS
        _MockQwen4Handler.logit_noise = 0.25
        res_mild = kl_gate.evaluate_kl(self.base_url, ref_rows, tids, chunk_size=64, top_k=4)
        self.assertTrue(res_mild["passed"])
        self.assertGreater(res_mild["mean_kl"], 0.0)
        self.assertLessEqual(res_mild["mean_kl"], 0.025)

        # Severe drift + argmax miss -> FAIL
        _MockQwen4Handler.logit_noise = 1.5
        _MockQwen4Handler.force_miss = True
        res_bad = kl_gate.evaluate_kl(self.base_url, ref_rows, tids, chunk_size=64, top_k=4)
        self.assertFalse(res_bad["passed"])
        self.assertGreater(res_bad["argmax_misses"], 0)
        _MockQwen4Handler.logit_noise = 0.0
        _MockQwen4Handler.force_miss = False


if __name__ == "__main__":
    unittest.main(verbosity=2)
