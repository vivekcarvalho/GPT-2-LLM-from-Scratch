from pathlib import Path

import torch

from gpt2_llm_from_scratch import (
    GPTModel,
    create_dataloader,
    get_device,
    load_gpt2_tokenizer,
    train_model_simple,
)
from gpt2_llm_from_scratch.inference import generate_text


GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 128,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


def main():
    data_path = Path("data/the_verdict.txt")
    if not data_path.exists():
        raise FileNotFoundError(
            f"Corpus not found at {data_path}. Please add a text file and retry."
        )

    text = data_path.read_text(encoding="utf-8")
    train_text = text[: int(0.9 * len(text))]
    val_text = text[int(0.9 * len(text)) :]

    train_loader = create_dataloader(
        train_text,
        batch_size=2,
        context_size=GPT_CONFIG["context_length"],
        stride=64,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = create_dataloader(
        val_text,
        batch_size=2,
        context_size=GPT_CONFIG["context_length"],
        stride=64,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=False,
    )

    device = get_device()
    tokenizer = load_gpt2_tokenizer()
    model = GPTModel(GPT_CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1)

    train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=1,
        eval_freq=2,
        eval_iter=2,
        start_context="Hello world",
        tokenizer=tokenizer,
        generate_fn=lambda model, tokenizer, device, prompt: generate_text(
            model, tokenizer, device, prompt, max_new_tokens=16
        ),
    )


if __name__ == "__main__":
    main()
