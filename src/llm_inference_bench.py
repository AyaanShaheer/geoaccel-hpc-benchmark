#!/usr/bin/env python3
"""
Reproducible PyTorch LLM Inference Benchmark for Geoanthropology Workflows.
Compares CPU (FP32) vs. GPU (FP16) vs. GPU (4-bit NF4 quantization) across
throughput (tokens/sec), latency, and peak VRAM footprint.
"""

import argparse
import csv
import gc
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "benchmarks" / "results"

GEOANTHRO_PROMPTS = [
    "Summarize in two sentences how Holocene monsoon shifts influenced early irrigated agriculture in river basins.",
    "Extract two key environmental drivers of urban abandonment in arid pre-industrial societies.",
    "Explain in two sentences how sediment core pollen records help reconstruct historical deforestation.",
    "List two trade-offs of using satellite LiDAR versus ground surveys for mapping ancient terraces.",
]


def build_prompt_batch(batch_size: int) -> list[str]:
    """Cycle deterministic geoanthropology prompts to match requested batch size."""
    return [GEOANTHRO_PROMPTS[i % len(GEOANTHRO_PROMPTS)] for i in range(batch_size)]


def compute_throughput(new_tokens: int, elapsed_sec: float, batch_size: int) -> dict[str, float]:
    tokens_per_sec = new_tokens / elapsed_sec if elapsed_sec > 0 else 0.0
    ms_per_prompt = (elapsed_sec * 1000.0) / batch_size if batch_size > 0 else 0.0
    return {
        "tokens_per_sec": round(tokens_per_sec, 2),
        "ms_per_prompt": round(ms_per_prompt, 2),
    }


def _dtype_kwarg(torch_dtype: Any) -> dict[str, Any]:
    """Handle transformers v4 (torch_dtype) and v5 (dtype) cleanly."""
    import transformers
    parts = transformers.__version__.split(".")
    major, minor = int(parts[0]), int(parts[1])
    key = "dtype" if (major > 4 or (major == 4 and minor >= 56)) else "torch_dtype"
    return {key: torch_dtype}


def benchmark_mode(
    model_id: str,
    mode: str,
    batch_sizes: list[int],
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    is_gpu = mode.startswith("gpu_")
    if is_gpu and not torch.cuda.is_available():
        raise RuntimeError(f"Mode '{mode}' requested, but CUDA is unavailable.")

    gc.collect()
    if is_gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if mode == "cpu_fp32":
        model = AutoModelForCausalLM.from_pretrained(model_id, **_dtype_kwarg(torch.float32))
        model.to("cpu")
        device_label = "CPU"
    elif mode == "gpu_fp16":
        model = AutoModelForCausalLM.from_pretrained(model_id, low_cpu_mem_usage=True, **_dtype_kwarg(torch.float16))
        model.to("cuda")
        device_label = torch.cuda.get_device_name(0)
    elif mode == "gpu_int4_nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map={"": 0},
        )
        device_label = torch.cuda.get_device_name(0)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    model.eval()
    if is_gpu:
        torch.cuda.synchronize()
    load_sec = time.perf_counter() - t_load0

    # One short warmup pass to initialize CUDA kernels / allocators
    warm_in = tokenizer(["Warmup prompt."], return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        model.generate(**warm_in, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    if is_gpu:
        torch.cuda.synchronize()

    rows: list[dict[str, Any]] = []
    sample_output = ""

    for bs in batch_sizes:
        prompts = build_prompt_batch(bs)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        if is_gpu:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        if is_gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        generated_tokens = int((outputs.shape[1] - prompt_len) * bs)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if is_gpu else 0.0
        )
        perf = compute_throughput(generated_tokens, elapsed, bs)

        if bs == batch_sizes[0]:
            sample_output = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()

        row = {
            "model": model_id,
            "mode": mode,
            "device": device_label,
            "batch_size": bs,
            "max_new_tokens": max_new_tokens,
            "generated_tokens": generated_tokens,
            "load_sec": round(load_sec, 2),
            "elapsed_sec": round(elapsed, 4),
            "tokens_per_sec": perf["tokens_per_sec"],
            "ms_per_prompt": perf["ms_per_prompt"],
            "peak_vram_mb": peak_vram_mb,
        }
        rows.append(row)
        print(json.dumps(row))

    del model
    gc.collect()
    if is_gpu:
        torch.cuda.empty_cache()

    return rows, sample_output


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch LLM Inference Benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tag", type=str, default="local_rtx3050")
    parser.add_argument("--modes", nargs="+", default=["cpu_fp32", "gpu_fp16", "gpu_int4_nf4"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    samples: dict[str, str] = {}

    for mode in args.modes:
        # Keep CPU test quick (batch_size=1 only)
        bs_list = [1] if mode == "cpu_fp32" else args.batch_sizes
        print(f"\n=== Benchmarking {args.model} [{mode}] ===")
        rows, sample = benchmark_mode(args.model, mode, bs_list, args.max_new_tokens)
        all_rows.extend(rows)
        samples[mode] = sample

    csv_path = RESULTS_DIR / f"llm_bench_{args.tag}.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved LLM benchmark CSV: {csv_path}")
    print("\n=== Qualitative Output Sanity Check (Prompt 1) ===")
    for mode, text in samples.items():
        snippet = " ".join(text.split())[:200]
        print(f"  [{mode}] {snippet}...")


if __name__ == "__main__":
    main()
