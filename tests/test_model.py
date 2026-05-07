import torch

from gpt2_llm_from_scratch.model import GPTModel


def test_gptmodel_forward_shape():
    cfg = {
        "vocab_size": 100,
        "context_length": 16,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }
    model = GPTModel(cfg)
    batch = torch.randint(low=0, high=cfg["vocab_size"], size=(2, 16))
    logits = model(batch)

    assert logits.shape == (2, 16, cfg["vocab_size"])
