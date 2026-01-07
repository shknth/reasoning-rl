#!/bin/bash
# Training script for Reasoning-RL
# 
# Usage:
#   ./scripts/train.sh train           # Run training
#   ./scripts/train.sh train-lora      # Run training with LoRA
#   ./scripts/train.sh eval            # Evaluate model
#   ./scripts/train.sh demo            # Interactive demo
#
# Environment variables:
#   HF_TOKEN        - HuggingFace token for model access
#   WANDB_API_KEY   - Weights & Biases API key
#   CUDA_VISIBLE_DEVICES - GPUs to use

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Default configuration
MODEL="${MODEL:-Qwen/Qwen2.5-7B}"
DATASET="${DATASET:-gsm8k}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GROUP_SIZE="${GROUP_SIZE:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
WANDB_PROJECT="${WANDB_PROJECT:-reasoning-rl}"

echo -e "${BLUE}"
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║           Reasoning-RL Training Pipeline                  ║"
echo "║           Mini-o1 via GRPO                                ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# Function to check requirements
check_requirements() {
    echo -e "${YELLOW}Checking requirements...${NC}"
    
    # Check Python
    if ! command -v python &> /dev/null; then
        echo -e "${RED}Python not found. Please install Python 3.10+${NC}"
        exit 1
    fi
    
    # Check CUDA
    if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        echo -e "${YELLOW}Warning: CUDA not available. Training will be slow.${NC}"
    else
        GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
        echo -e "${GREEN}Found $GPU_COUNT GPU(s)${NC}"
    fi
    
    # Check HF token
    if [ -z "$HF_TOKEN" ]; then
        echo -e "${YELLOW}Warning: HF_TOKEN not set. Some models may not be accessible.${NC}"
    fi
    
    echo -e "${GREEN}Requirements check passed${NC}"
}

# Function to setup environment
setup_env() {
    echo -e "${YELLOW}Setting up environment...${NC}"
    
    cd "$PROJECT_ROOT"
    
    # Create virtual environment if using uv
    if command -v uv &> /dev/null; then
        echo "Using uv for environment management"
        uv venv --python 3.11 .venv 2>/dev/null || true
        source .venv/bin/activate
        uv pip install -e ".[dev]"
    else
        # Fallback to pip
        python -m pip install -e ".[dev]"
    fi
    
    echo -e "${GREEN}Environment ready${NC}"
}

# Training function
train() {
    echo -e "${BLUE}Starting GRPO training...${NC}"
    echo "  Model: $MODEL"
    echo "  Dataset: $DATASET"
    echo "  Output: $OUTPUT_DIR"
    
    python scripts/train.py \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --output-dir "$OUTPUT_DIR" \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --group-size "$GROUP_SIZE" \
        --lr "$LEARNING_RATE" \
        --wandb-project "$WANDB_PROJECT" \
        --flash-attn \
        --gradient-checkpointing \
        "$@"
}

# Training with LoRA
train_lora() {
    echo -e "${BLUE}Starting GRPO training with LoRA...${NC}"
    
    train --lora --lora-r 64 "$@"
}

# Evaluation function
evaluate() {
    CHECKPOINT="${1:-$OUTPUT_DIR/best}"
    
    echo -e "${BLUE}Evaluating model...${NC}"
    echo "  Checkpoint: $CHECKPOINT"
    
    python -m reasoning_rl.cli evaluate "$CHECKPOINT" \
        --dataset "$DATASET" \
        --max-samples 1000 \
        --output "$OUTPUT_DIR/eval_results.json"
}

# Demo function
demo() {
    CHECKPOINT="${1:-$OUTPUT_DIR/best}"
    
    echo -e "${BLUE}Starting interactive demo...${NC}"
    
    python -m reasoning_rl.cli demo "$CHECKPOINT"
}

# Full pipeline
all() {
    check_requirements
    setup_env
    train "$@"
    evaluate
    echo -e "${GREEN}Pipeline complete!${NC}"
}

# Help function
show_help() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  train         Run GRPO training"
    echo "  train-lora    Run training with LoRA"
    echo "  eval          Evaluate trained model"
    echo "  demo          Interactive demo"
    echo "  all           Run full pipeline"
    echo "  setup         Setup environment only"
    echo "  help          Show this help"
    echo ""
    echo "Environment variables:"
    echo "  MODEL         Model name (default: Qwen/Qwen2.5-7B)"
    echo "  DATASET       Dataset (gsm8k, math, both)"
    echo "  OUTPUT_DIR    Output directory"
    echo "  EPOCHS        Number of epochs"
    echo "  BATCH_SIZE    Batch size"
    echo "  GROUP_SIZE    Completions per prompt"
    echo "  LEARNING_RATE Learning rate"
    echo "  WANDB_PROJECT W&B project name"
    echo "  HF_TOKEN      HuggingFace token"
    echo ""
    echo "Examples:"
    echo "  $0 train --epochs 5"
    echo "  MODEL=meta-llama/Llama-3.1-8B $0 train-lora"
    echo "  $0 eval outputs/step_1000"
}

# Main command dispatch
case "${1:-help}" in
    train)
        shift
        check_requirements
        train "$@"
        ;;
    train-lora)
        shift
        check_requirements
        train_lora "$@"
        ;;
    eval|evaluate)
        shift
        evaluate "$@"
        ;;
    demo)
        shift
        demo "$@"
        ;;
    all)
        shift
        all "$@"
        ;;
    setup)
        setup_env
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        show_help
        exit 1
        ;;
esac

