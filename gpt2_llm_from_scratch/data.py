from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
import tiktoken


def load_text_file(path: str, encoding: str = "utf-8") -> str:
    """Load a text file and return its contents as a string.

    Args:
        path: Path to a text file.
        encoding: Text encoding to use when reading the file.

    Returns:
        The full contents of the text file.
    """
    path_obj = Path(path)
    with path_obj.open("r", encoding=encoding) as file:
        return file.read()


class GPTDataset(Dataset):
    """A PyTorch dataset for autoregressive GPT-style language modeling.

    The dataset creates overlapping context windows from a text corpus. Each
    example consists of input token ids and target token ids shifted by one
    position.
    """

    def __init__(
        self,
        text: str,
        tokenizer,
        context_size: int = 256,
        stride: int = 128,
        token_encoding: Optional[str] = None,
    ):
        """Initialize the dataset with raw text and tokenizer settings.

        Args:
            text: Raw text to encode.
            tokenizer: Tokenizer object with an encode method.
            context_size: Length of each input context window.
            stride: Step size between successive windows.
            token_encoding: Optional token encoding name used by some tokenizer APIs.
        """
        self.input_ids = []
        self.output_ids = []
        self.tokenizer = tokenizer
        self.context_size = context_size
        self.stride = stride

        token_ids = self._encode(text)
        for i in range(0, len(token_ids) - context_size, stride):
            input_chunk = token_ids[i : i + context_size]
            output_chunk = token_ids[i + 1 : i + 1 + context_size]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.output_ids.append(torch.tensor(output_chunk, dtype=torch.long))

    def _encode(self, text: str):
        """Encode raw text into token ids using the configured tokenizer.

        Args:
            text: Raw text to encode.

        Returns:
            A list of token ids.
        """
        if token_encoding := getattr(self.tokenizer, "name", None):
            return self.tokenizer.encode(text, allowed_special={"<|endoftext|>", "<|endofdoc|>"})
        return self.tokenizer.encode(text)

    def __len__(self):
        """Return the number of examples in the dataset."""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """Return a single input/target pair by index."""
        return self.input_ids[idx], self.output_ids[idx]


def create_dataloader(
    text: str,
    batch_size: int = 4,
    context_size: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    token_encoding: str = "gpt2",
) -> DataLoader:
    """Create a PyTorch DataLoader for a GPT dataset.

    Args:
        text: Raw text to tokenize and batch.
        batch_size: Number of examples per batch.
        context_size: Length of each context window.
        stride: Sliding window stride.
        shuffle: Whether to shuffle the dataset.
        drop_last: Whether to drop the final incomplete batch.
        num_workers: Number of worker processes for the loader.
        pin_memory: Whether to pin memory for CUDA.
        token_encoding: GPT2 tokenizer encoding name.

    Returns:
        A DataLoader producing input and target token batches.
    """
    tokenizer = tiktoken.get_encoding(token_encoding)
    dataset = GPTDataset(text=text, tokenizer=tokenizer, context_size=context_size, stride=stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
