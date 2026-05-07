import re
from typing import List

import torch
import tiktoken

# Global constants used for tokenizer splitting and special-token handling.
TOKEN_SPLIT_PATTERN = re.compile(r"([.,~!@#$%^&*:;?()\"']|--|\s)")
SPECIAL_TOKENS = {"<|endoftext|>", "<|endofdoc|>"}


class SimpleTokenizerV1:
    """A basic text tokenizer using a custom vocabulary mapping."""

    def __init__(self, vocab: dict):
        """Initialize the tokenizer with a vocabulary mapping.

        Args:
            vocab: Mapping from token string to token id.
        """
        self.str_to_id = vocab
        self.id_to_str = {idx: token for token, idx in self.str_to_id.items()}

    def encode(self, text: str) -> List[int]:
        """Encode text into token ids using vocabulary lookups.

        Args:
            text: Raw text to tokenize.

        Returns:
            List of token ids.
        """
        tokens = [item.strip() for item in TOKEN_SPLIT_PATTERN.split(text) if item.strip()]
        return [self.str_to_id[token] for token in tokens]

    def decode(self, ids: List[int]) -> str:
        """Decode a list of token ids back into a text string.

        Args:
            ids: List of integer token ids.

        Returns:
            Decoded text with cleaned whitespace around punctuation.
        """
        return _clean_decoded_text([self.id_to_str[token_id] for token_id in ids])


class SimpleTokenizerV2:
    """Tokenizer that handles unknown tokens by mapping them to an <UNK> token."""

    def __init__(self, vocab: dict):
        """Initialize the tokenizer with a vocabulary mapping.

        Args:
            vocab: Mapping from token string to token id.
        """
        self.str_to_id = vocab
        self.id_to_str = {idx: token for token, idx in self.str_to_id.items()}

    def encode(self, text: str) -> List[int]:
        """Encode text and replace unknown tokens with the <UNK> token.

        Args:
            text: Raw text to tokenize.

        Returns:
            List of token ids including unknown token replacements.
        """
        tokens = [item.strip() for item in TOKEN_SPLIT_PATTERN.split(text) if item.strip()]
        tokens = [token if token in self.str_to_id else "|<UNK>|" for token in tokens]
        return [self.str_to_id[token] for token in tokens]

    def decode(self, ids: List[int]) -> str:
        """Decode token ids into text, preserving unknown tokens where present.

        Args:
            ids: List of integer token ids.

        Returns:
            Decoded text string.
        """
        return _clean_decoded_text([self.id_to_str[token_id] for token_id in ids])


def _clean_decoded_text(tokens: List[str]) -> str:
    """Clean decoded tokens into a readable text string."""
    text = " ".join(tokens)
    return re.sub(r"\s+([.,~!@#$%^&*:;?()\"'])", r"\1", text)


def load_gpt2_tokenizer(encoding_name: str = "gpt2"):
    """Load a GPT-2 tokenizer encoding from tiktoken."""
    return tiktoken.get_encoding(encoding_name)


def text_to_tokens_ids(text: str, tokenizer) -> torch.LongTensor:
    """Convert text into a batched tensor of GPT-2 token ids."""
    token_ids = tokenizer.encode(text, allowed_special=SPECIAL_TOKENS)
    return torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)


def token_id_to_text(token_ids: torch.Tensor, tokenizer) -> str:
    """Decode batched token ids back into a text string."""
    token_list = token_ids.squeeze(0).tolist()
    return tokenizer.decode(token_list)
