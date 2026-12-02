# LLM Inference Optimization: Benchmarking Quantization with vLLM

A benchmarking and optimization suite for LLM inference. Demonstrates vLLM deployment, AWQ quantization tradeoffs, and custom GPU kernel development with OpenAI Triton.

## Hardware
*Adapted for Google Colab (Tesla T4 GPU) due to local hardware constraints.*

## Results: FP16 vs AWQ Quantization

| Metric | FP16 (Baseline) | AWQ (INT4) | Change |
|--------|-----------------|------------|--------|
| TTFT (ms) | 1489.50 | 493.06 | -67% (Faster) |
| TPOT (ms) | 42.45 | 49.94 | +17% (Slower) |
| Throughput (tok/s) | 371.36 | 373.72 | +0.6% |

## Results: Triton Fused Softmax vs torch.softmax

| Matrix Size | Triton (ms) | PyTorch (ms) | Speedup |
|-------------|-------------|--------------|--------|
| 512 | *TBD* | *TBD* | *TBD* |
| 1024 | *TBD* | *TBD* | *TBD* |
| 2048 | *TBD* | *TBD* | *TBD* |
| 4096 | *TBD* | *TBD* | *TBD* |

## Analysis
AWQ reduces model weights from FP16 to INT4. On the T4 GPU, this resulted in a massive 67% reduction in Time To First Token (TTFT) because less memory bandwidth is required to load the weights. However, Time Per Output Token (TPOT) increased slightly due to the overhead of dequantizing the weights on the fly. Overall throughput remains stable.https://nextwork.ai/vibrant_lavender_shy_sheep/docs/32d49c96-6e27-4d44-b337-c40e59c0b214
