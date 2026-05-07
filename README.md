# GPT-2 LLM from Scratch

## Repository Layout

- `gpt2_llm_from_scratch/` - core package modules
- `examples/` - sample training and generation scripts
- `tests/` - unit tests for core components
- `dev_notebook/` - test notebook and script artifact

## Installation

Create a Python virtual environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Train a model

```bash
python examples/train.py
```

### Generate text

```bash
python examples/generate.py
```

## Package Overview

- `gpt2_llm_from_scratch/tokenizer.py` - custom tokenizers and GPT-2 tokenizer helpers
- `gpt2_llm_from_scratch/data.py` - dataset and dataloader construction
- `gpt2_llm_from_scratch/model.py` - transformer blocks and GPT model implementation
- `gpt2_llm_from_scratch/training.py` - training loop and evaluation helpers
- `gpt2_llm_from_scratch/inference.py` - autoregressive generation utilities

## Testing

Run the test suite with:

```bash
pytest tests
```

## Notes

- The examples assume a corpus file at `data/the_verdict.txt`.
- The repository keeps the test notebook for individual modules in `dev_notebook/` as a reference and demo asset.
