from src.llm_inference_bench import build_prompt_batch, compute_throughput


def test_build_prompt_batch_length_and_determinism():
    b1 = build_prompt_batch(6)
    b2 = build_prompt_batch(6)
    assert len(b1) == 6
    assert b1 == b2
    assert all(isinstance(p, str) and len(p) > 20 for p in b1)


def test_compute_throughput():
    metrics = compute_throughput(new_tokens=256, elapsed_sec=2.0, batch_size=4)
    assert metrics["tokens_per_sec"] == 128.0
    assert metrics["ms_per_prompt"] == 500.0
