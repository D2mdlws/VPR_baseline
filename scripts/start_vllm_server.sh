#!/bin/bash
# Start vLLM server for Qwen3-VL-30B-A3B-Thinking-FP8

# Set environment variables
export CUDA_VISIBLE_DEVICES=3
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Local model path (avoid network downloads)
MODEL_PATH="/data/mdl/baseline/models/Qwen3-VL-30B-A3B-Thinking-FP8"

# Server port
PORT=8100

echo "Starting vLLM server for Qwen3-VL..."
echo "Model: $MODEL_PATH"
echo "Port: $PORT"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Start vLLM server
python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --port $PORT \
    --trust-remote-code \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    --enable-reasoning \
    --reasoning-parser deepseek_r1 \
    2>&1 | tee /data/mdl/baseline/logs/vllm_server.log
