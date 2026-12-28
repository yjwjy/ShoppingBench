

# ShoppingBench: A Real-World Intent-Grounded Shopping Benchmark for LLM-based Agents

[![Paper](https://img.shields.io/badge/Paper-arXiv:2412.12345-red)](https://arxiv.org/abs/2508.04266)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/WJYBUPT/ShoppingBench)

## Overview

ShoppingBench is a novel end-to-end shopping benchmark designed to encompass increasingly challenging levels of grounded intent. Specifically, we propose a scalable framework to simulate user instructions based on various intents derived from sampled real-world products. To facilitate consistent and reliable evaluations, we provide a large-scale shopping sandbox that serves as an interactive simulated environment, incorporating over 2.5 million real-world products.

![](img/intro.png)
## Features

- various real-world shopping intents
- a large-scale shopping sandbox
- Comprehensive evaluation metrics

## Dataset

The ShoppingBench dataset includes:

1. **Product corpus (`documents.jsonl.gz`)**: Available from the [Hugging Face dataset](https://huggingface.co/datasets/WJYBUPT/ShoppingBench), rather than GitHub LFS.
   - [Download the original archive](https://huggingface.co/datasets/WJYBUPT/ShoppingBench/resolve/d76f4b3c72b601cfbea46e42c8cfb05a7f51db71/resources/documents.jsonl.gz).
   - Size: 1,471,795,629 bytes compressed, ~4.8 GB uncompressed. Allow at least 7 GB for data preparation, plus additional space for the search index.
   - SHA-256: `a0ba9a8618ce72a7b383a6de31acf6e5bf138873da0d13ad8a1a6b0271e8e9d1`.
   - To download, verify, and extract it automatically (Python 3.10+ and curl required):

     ```bash
     python3 scripts/download_data.py
     ```

   The script caches the verified archive in `.cache/shoppingbench/` and writes the uncompressed corpus to `resources/documents.jsonl`. Interrupted downloads can be resumed by running the same command. Existing non-empty `resources/documents.jsonl` files are left untouched.

   **Upgrading an existing clone:** Back up any local `resources/documents.jsonl.gz` before pulling this change, as the old tracked LFS pointer is removed. If you want to reuse a verified compressed copy, place it in `.cache/shoppingbench/documents.jsonl.gz`. Keep only the uncompressed corpus in the search engine's `resources/` input directory.

2. **Test files**: Located in the `data/` directory
   - `synthesize_product_test.jsonl`: Product Intent test cases
   - `synthesize_shop_test.jsonl`: Shop Intent test cases  
   - `synthesize_voucher_test.jsonl`: Voucher Intent test cases
   - `synthesize_web_simpleqa_test.jsonl`: Web search Intent test cases

## Environment Setup

### Prerequisites

1. install java (jdk21 recommended)

2. install uv

3. install curl (used for downloading the corpus). The initialization script below will automatically download, verify and extract the corpus if `resources/documents.jsonl` is missing. You may also run `python3 scripts/download_data.py` manually.

4. prepare related KEY
```bash
export OPENAI_API_KEY="your openai api key"
export OPENAI_BASE_URL="your openai base url"
export SERPER_KEY="your serper web search key"
```

### Python Environment Installation and Search Engine Preparation

Run the initialization script to set up the Python environment, prepare the corpus, and start the product search engine:

```bash
./init_env.sh
```

After running the environment setup script, the search engine will be automatically started in the background. 


## Running Inference and Evaluation

To run model inference on test data and evaluate the models for different intents:
   
1. Run the inference scripts (take gpt-4.1 as example):
   
   The script will automatically create necessary directories and validate the data folder structure before running model inference and evaluation.

   ```bash
   ./run.sh product rollout gpt-4.1
   ./run.sh shop rollout gpt-4.1
   ./run.sh voucher rollout gpt-4.1
   ./run.sh web simpleqa_rollout gpt-4.1
   ```

   the inference process will be running in background, you can check the log in logs folder. you can uncomment the specific line to evaluate the inference result or kill the inference process.

2. Run the evaluation scripts (take gpt-4.1 as example):
   
   Please update run.sh by uncommenting the line for run_evaluate.py and commenting out the line for run_rollout, then rerun the scripts.
   ```bash
   ./run.sh product rollout gpt-4.1
   ./run.sh shop rollout gpt-4.1
   ./run.sh voucher rollout gpt-4.1
   ./run.sh web simpleqa_rollout gpt-4.1
   ```
   
## Training SFT and RL Models

### SFT Environment Installation

Install SFT environment and its dependencies (llama factory):

```bash
cd src/sft/LLaMA-Factory
uv pip install -e ".[torch,metrics,deepspeed]" --no-build-isolation
```

### RL Environment Installation

Install RL environment and its dependencies:

```bash
cd src/rl
USE_MEGATRON=0 bash install_vllm_sglang_mcore.sh
# verl
uv pip install -e .
```

### Usage
To train the SFT and RL models:

For SFT training:  
1. prepare sft data
   ```bash
   cd src/sft
   mkdir data
   ```
   place dataset_info.json and training data in the data directory

2.  run sft scripts
```bash
   ./submit.sh yaml_file
   ```

For RL training:  
1. run rl scripts
   ```bash
   cd src/rl
   ./run_grpo.sh
   ```


## Paper

For more details about ShoppingBench, please refer to our paper
