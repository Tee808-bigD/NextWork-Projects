import torch
import pandas as pd
import triton
from fused_softmax import fused_softmax
import os

SIZES = [512, 1024, 2048, 4096]
N_ROWS = 4096

def validate_correctness(n_cols):
    x = torch.randn(N_ROWS, n_cols, device='cuda', dtype=torch.float32)
    triton_out = fused_softmax(x)
    torch_out = torch.softmax(x, dim=-1)
    return (triton_out - torch_out).abs().max().item()

def benchmark_softmax(n_cols):
    x = torch.randn(N_ROWS, n_cols, device='cuda', dtype=torch.float32)
    nbytes = 2 * x.numel() * x.element_size()
    triton_ms = triton.testing.do_bench(lambda: fused_softmax(x))
    triton_gbps = nbytes / (triton_ms * 1e-3) / 1e9
    torch_ms = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
    torch_gbps = nbytes / (torch_ms * 1e-3) / 1e9
    return triton_ms, torch_ms, triton_gbps, torch_gbps

if __name__ == "__main__":
    print("=" * 60)
    print("Fused Softmax Benchmark: Triton vs PyTorch")
    print("=" * 60)
    
    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)

    print("\n--- Correctness Validation ---")
    for size in SIZES:
        max_err = validate_correctness(size)
        status = "PASS" if max_err < 1e-5 else "FAIL"
        print(f"  n_cols={size:>5}: max_abs_error={max_err:.2e} [{status}]")

    print("\n--- Performance Benchmark ---")
    print(f"  {'Size':<8} {'Triton(ms)':<12} {'Torch(ms)':<12} {'Triton(GB/s)':<14} {'Torch(GB/s)':<14} {'Speedup':<8}")
    print(f"  {'-'*68}")

    results = []
    for size in SIZES:
        triton_ms, torch_ms, triton_gbps, torch_gbps = benchmark_softmax(size)
        speedup = torch_ms / triton_ms
        print(f"  {size:<8} {triton_ms:<12.3f} {torch_ms:<12.3f} {triton_gbps:<14.1f} {torch_gbps:<14.1f} {speedup:<8.2f}x")
        results.append({
            "matrix_size": size, "triton_latency_ms": round(triton_ms, 3),
            "torch_latency_ms": round(torch_ms, 3), "triton_gbps": round(triton_gbps, 1),
            "torch_gbps": round(torch_gbps, 1), "speedup": round(speedup, 2),
        })

    df = pd.DataFrame(results)
    df.to_csv("./results/softmax_benchmark.csv", index=False)
    print(f"\nResults saved to ./results/softmax_benchmark.csv")
