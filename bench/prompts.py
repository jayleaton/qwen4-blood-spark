"""Wave-8-comparable prompt suites and GB10 baseline targets for qwen4-blood-spark."""

from __future__ import annotations

from typing import Dict, List

# Wave 8 TensorFold EXL3 4.08v2 baseline on single NVIDIA DGX Spark (GB10, sm_121a)
WAVE8_BASELINE: Dict[str, float] = {
    "cold.8192": 7305.7,
    "cold.32768": 7570.1,
    "plain.x1": 71.81,
    "spec.x1.code": 227.5,
    "spec.x1.code2": 224.0,
    "spec.x1.chat": 113.0,
    "spec.x1.chat2": 97.0,
    "copies.x4": 220.2,
    "copies.x16": 579.5,
    "distinct.n1": 137.6,
    "distinct.n8": 328.3,
    "distinct.n16": 469.2,
    "distinct.n32": 624.9,
    "sparkdash.c32.code": 1644.2,
    "sparkdash.c32.structured": 1528.0,
    "sparkdash.c32.json": 1035.6,
    "sparkdash.c32.prose": 761.2,
    "kl.16384.max": 0.025,
    "kl.16384.wave8": 0.021930,
}

# Exact 4-prompt single-stream / receipt benchmark pack (Blood default pack)
BENCH_PROMPTS_X1: Dict[str, str] = {
    "code": (
        "Write a complete, well-structured Python implementation of an LRU cache using "
        "a doubly linked list and a hash map, with type annotations, O(1) get/put/delete, "
        "and a short self-test verifying eviction order."
    ),
    "code2": (
        "Implement a thread-safe bounded ring buffer in C11 with atomic head/tail indices, "
        "power-of-two capacity masking, acquire/release memory ordering, and clean push/pop APIs."
    ),
    "chat": (
        "Explain how speculative decoding preserves the exact output distribution of the "
        "target language model, contrasting greedy verification with stochastic rejection sampling."
    ),
    "chat2": (
        "Compare paged KV caches, sliding-window attention, and linear recurrent state-space "
        "layers (like Gated DeltaNet) for long-context LLM serving on memory-bandwidth-limited GPUs."
    ),
}

# Wave 8 reference x1 prompt pack (for identical-prompt apples-to-apples paired ABBA on Wave 8's home prompts)
WAVE8_PROMPTS_X1: Dict[str, str] = {
    "code": (
        "Write a Python function merge_sorted(a, b) that merges two sorted lists into one "
        "sorted list without using sort(). Include a docstring and three doctest examples."
    ),
    "code2": (
        "def is_palindrome(s: str) -> bool:\n"
        "    \"\"\"Return True if s is a palindrome, ignoring case and non-alphanumeric chars.\n\n"
        "    >>> is_palindrome('A man, a plan, a canal: Panama')\n"
        "    True\n"
        "    \"\"\"\n\n"
        "Complete this function and then write a quicksort implementation in Python."
    ),
    "chat": "Explain in a few paragraphs why the sky is blue and why sunsets are red.",
    "chat2": "Give me a short travel itinerary for three days in Kyoto, with one paragraph per day.",
}

# Exact sparkDash c=32 concurrent prompt suites (from sparkDash/src/shared/llmPrompts.js)
SPARKDASH_C32_PROMPTS: Dict[str, str] = {
    "structured": "Count from 1 to 200. Output only the numbers, separated by spaces. No other text.",
    "prose": (
        "Write a detailed step-by-step explanation of how a hash map works, including "
        "collision handling, resizing, and time complexity. Be thorough."
    ),
    "code": (
        "Output only Python source code. No comments, no docstrings, no markdown fences. "
        "Write functions clamp_00 through clamp_49 using this exact template, substituting "
        "only the two-digit index NN from 00 to 49:\n"
        "def clamp_NN(value, lo=0, hi=100):\n"
        "    if value < lo:\n"
        "        return lo\n"
        "    if value > hi:\n"
        "        return hi\n"
        "    return value\n"
        "Start immediately with def clamp_00."
    ),
    "json": (
        "Emit only a JSON array of fake GPU metrics rows. Each object needs host, gpuIndex, "
        "utilPct, tempC, powerW, memUsedMb. Invent many rows. No markdown. Keep expanding the array."
    ),
}

# 32 distinct prompts for N=1, 8, 16, 32 concurrent distinct-request throughput tests
DISTINCT_32_PROMPTS: List[str] = [
    f"Task {i:02d}: " + topic
    for i, topic in enumerate(
        [
            "Write a Python function to merge k sorted iterators using heapq.",
            "Explain the difference between L1, L2, and shared memory on modern NVIDIA GPUs.",
            "Implement binary search returning the leftmost insertion index in Rust.",
            "Summarize how BPE tokenization handles multi-byte UTF-8 sequences cleanly.",
            "Write a SQL query finding the top 3 earners per department using window functions.",
            "Explain why FP8 E4M3 uses block-wise UE8M0 scaling factors in MXFP8.",
            "Write a minimal HTTP/1.1 Server-Sent Events parser in Python without external libs.",
            "Describe how prefix caching reduces time-to-first-token in multi-turn chat.",
            "Implement topological sort with cycle detection using Kahn's algorithm in C.",
            "Compare warp-level shuffle reductions versus shared-memory tree reductions.",
            "Write a regex-free lexer for JSON numbers supporting scientific notation.",
            "Explain how chunked prefill prevents head-of-line blocking for decode batches.",
            "Implement a Lock-Free SPSC queue header in C11 with cache-line padding.",
            "Explain why memory-bound decode benefits from lower bits-per-weight quantization.",
            "Write a Python generator producing balanced parentheses for length 2n.",
            "Describe how continuous batching manages dynamic slot eviction and admission.",
            "Implement Dijkstra's shortest path algorithm over an adjacency list in Go.",
            "Explain Hadamard rotation preconditioning in EXL3 trellis quantization.",
            "Write a compact CRC32C implementation in Python using a 256-entry lookup table.",
            "Describe how KL divergence measures quantization drift relative to BF16 logits.",
            "Implement an interval tree supporting overlap queries in TypeScript.",
            "Explain why CUDA graphs eliminate host launch bubbles during small-batch decode.",
            "Write a Python context manager that measures wall-clock latency in milliseconds.",
            "Describe how sliding-window drafters like DFlash2 reuse target hidden-state taps.",
            "Implement Tarjan's strongly connected components algorithm in Python.",
            "Explain Programmatic Dependent Launch (PDL) overlap on Blackwell GPUs.",
            "Write a shell one-liner to verify SHA-256 checksums of model shard files.",
            "Describe how n-gram copy drafting accelerates repetitive code and JSON generation.",
            "Implement a Bloom filter with configurable false positive rate in Python.",
            "Explain the trade-off between prefill compute roof and decode bandwidth roof.",
            "Write a deterministic SplitMix64 PRNG in Python and explain its statistical properties.",
            "Describe how ReplaySSM commits recurrent state only up to the verified draft boundary.",
        ]
    )
]


_PREFILL_PARAGRAPHS: List[str] = [
    (
        "Modern large language model inference alternates between two distinct hardware regimes: "
        "compute-bound prompt prefill, where matrix multiplications process thousands of tokens in "
        "parallel on tensor cores, and memory-bandwidth-bound autoregressive decode, where each "
        "generated token streams gigabytes of model weights across DRAM for a single vector."
    ),
    (
        "Hybrid architectures such as Qwen4-35B-A3B combine Gated DeltaNet linear recurrence layers "
        "with periodic sparse full-attention layers and fine-grained 256-expert Mixture-of-Experts "
        "blocks, keeping active parameters compact while preserving long-range recall across "
        "hundreds of thousands of context tokens."
    ),
    (
        "Trellis quantization packs groups of weights into structured codebook indices preceded by "
        "fast Walsh-Hadamard transforms, minimizing worst-case quantization outliers so four-bit "
        "weights stay within a narrow KL divergence envelope against full BF16 reference logits."
    ),
    (
        "Speculative decoding breaks the single-token DRAM bottleneck by verifying a block of "
        "draft tokens in one batched forward pass, accepting every matching prefix token plus one "
        "bonus token from the exact target distribution while rolling back any rejected tail."
    ),
]


def make_real_text_prefill_prompt(approx_tokens: int, seed_offset: int = 0) -> str:
    """Builds deterministic, non-trivial real-text prompt (~4 chars/tok) for cold prefill."""
    target_chars = max(64, approx_tokens * 4)
    chunks: List[str] = []
    total = 0
    idx = seed_offset
    while total < target_chars:
        para = _PREFILL_PARAGRAPHS[idx % len(_PREFILL_PARAGRAPHS)]
        line = f"[Section {idx:05d}] {para}\n"
        chunks.append(line)
        total += len(line)
        idx += 1
    chunks.append("Summarize the primary bottleneck described in the sections above in one sentence.")
    return "".join(chunks)[: target_chars + 128]
