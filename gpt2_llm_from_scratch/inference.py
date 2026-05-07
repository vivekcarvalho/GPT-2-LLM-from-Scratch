import torch

from .tokenizer import text_to_tokens_ids, token_id_to_text


def generate_new_tokens(
    model: torch.nn.Module,
    idx: torch.LongTensor,
    max_new_tokens: int,
    context_size: int,
) -> torch.LongTensor:
    """Generate a sequence of new token ids from a trained model.

    Args:
        model: GPT-style model that returns logits over vocabulary.
        idx: Input token ids with shape (batch, sequence_length).
        max_new_tokens: Number of tokens to generate.
        context_size: Maximum context window size to retain.

    Returns:
        Expanded token id tensor including newly generated tokens.
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.argmax(probs, dim=-1, keepdim=True)
        idx = torch.cat([idx, next_token], dim=1)
    return idx


def generate_text(
    model: torch.nn.Module,
    tokenizer,
    device: str,
    start_context: str,
    max_new_tokens: int = 50,
) -> str:
    """Generate text from a language model using a starting context.

    Args:
        model: Trained GPT model.
        tokenizer: Tokenizer object capable of encode/decode.
        device: Device string, such as 'cpu', 'cuda', or 'mps'.
        start_context: Initial prompt text.
        max_new_tokens: Number of tokens to generate after the prompt.

    Returns:
        Decoded text string produced by the model.
    """
    model.eval()
    idx = text_to_tokens_ids(start_context, tokenizer).to(device)
    context_size = model.pos_emb.num_embeddings
    token_ids = generate_new_tokens(model, idx, max_new_tokens, context_size)
    text = token_id_to_text(token_ids.cpu(), tokenizer)
    model.train()
    return text
