import math

import torch
import torch.nn.functional as F


class LayerNorm(torch.nn.Module):
    """Layer normalization module for transformer inputs.

    Normalizes activations across the last dimension and applies learned scale
    and shift parameters.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5):
        """Initialize layer normalization parameters.

        Args:
            emb_dim: Embedding dimension to normalize.
            eps: Term added to variance for numerical stability.
        """
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(emb_dim))
        self.shift = torch.nn.Parameter(torch.zeros(emb_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor along the last dimension.

        Args:
            x: Input tensor of shape (batch, seq_len, emb_dim).

        Returns:
            Normalized tensor with the same shape as the input.
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * x_norm + self.shift


class FeedForward(torch.nn.Module):
    """Position-wise feed-forward block used in transformer layers."""

    def __init__(self, emb_dim: int):
        """Initializes the two-layer feed-forward network.

        Args:
            emb_dim: Embedding dimension of the transformer.
        """
        super().__init__()
        self.layer = torch.nn.Sequential(
            torch.nn.Linear(in_features=emb_dim, out_features=4 * emb_dim),
            torch.nn.GELU(),
            torch.nn.Linear(in_features=4 * emb_dim, out_features=emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward transformation.

        Args:
            x: Input tensor of shape (batch, seq_len, emb_dim).

        Returns:
            Tensor of the same shape after the feed-forward network.
        """
        return self.layer(x)


class MultiHeadAttention(torch.nn.Module):
    """Multi-head causal self-attention module.

    This block computes attention scores, applies a causal mask, and returns
    concatenated head outputs.
    """

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        context_length: int,
        n_heads: int,
        dropout: float = 0.1,
        qkv_bias: bool = False,
    ):
        """Initialize multi-head attention parameters.

        Args:
            dim_in: Input embedding dimension.
            dim_out: Output embedding dimension.
            context_length: Maximum context length for causal masking.
            n_heads: Number of attention heads.
            dropout: Dropout probability for attention weights.
            qkv_bias: Whether to use bias in the Q/K/V projections.
        """
        super().__init__()
        assert dim_out % n_heads == 0, "dim_out must be divisible by n_heads"

        self.n_heads = n_heads
        self.head_dim = dim_out // n_heads
        self.w_key = torch.nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.w_query = torch.nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.w_value = torch.nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.dropout = torch.nn.Dropout(dropout)
        mask = torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        self.register_buffer("attention_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute causal multi-head self-attention.

        Args:
            x: Input tensor of shape (batch, seq_len, dim_in).

        Returns:
            Output tensor of shape (batch, seq_len, dim_out).
        """
        batch_size, n_tokens, _ = x.shape
        key = self.w_key(x).view(batch_size, n_tokens, self.n_heads, self.head_dim).transpose(1, 2)
        query = self.w_query(x).view(batch_size, n_tokens, self.n_heads, self.head_dim).transpose(1, 2)
        value = self.w_value(x).view(batch_size, n_tokens, self.n_heads, self.head_dim).transpose(1, 2)

        attention_score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_score = attention_score.masked_fill(self.attention_mask[:n_tokens, :n_tokens], float("-inf"))
        attention_probs = torch.softmax(attention_score, dim=-1)
        attention_probs = self.dropout(attention_probs)

        context = torch.matmul(attention_probs, value)
        context = context.transpose(1, 2).contiguous().view(batch_size, n_tokens, -1)
        return context


class TransformerBlock(torch.nn.Module):
    """Single transformer block combining attention, normalization, and feedforward."""

    def __init__(self, cfg: dict):
        """Create a transformer block from configuration.

        Args:
            cfg: Configuration dictionary containing transformer hyperparameters.
        """
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.attention = MultiHeadAttention(
            dim_in=cfg["emb_dim"],
            dim_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            n_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg["emb_dim"])
        self.dropout = torch.nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute transformer block output with residual connections.

        Args:
            x: Input tensor of shape (batch, seq_len, emb_dim).

        Returns:
            Tensor of the same shape after attention, residuals, and feed-forward layers.
        """
        residual = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.dropout(x)
        return x + residual


class GPTModel(torch.nn.Module):
    """GPT-style transformer model with token and positional embeddings."""

    def __init__(self, cfg: dict):
        """Initialize the GPT model from configuration.

        Args:
            cfg: Dictionary with keys 'vocab_size', 'context_length', 'emb_dim', 'drop_rate', and 'n_layers'.
        """
        super().__init__()
        self.tok_emb = torch.nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = torch.nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop = torch.nn.Dropout(cfg["drop_rate"])
        self.blocks = torch.nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = torch.nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute logits for a sequence of token ids.

        Args:
            idx: Tensor of token ids with shape (batch, seq_len).

        Returns:
            Logits tensor with shape (batch, seq_len, vocab_size).
        """
        batch_size, seq_len = idx.shape
        token_embeddings = self.tok_emb(idx)
        position_ids = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        pos_embeddings = self.pos_emb(position_ids)
        x = token_embeddings + pos_embeddings
        x = self.drop(x)
        x = self.blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)
