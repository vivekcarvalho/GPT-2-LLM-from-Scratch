import time
from typing import Optional

import torch
from torch.utils.data import DataLoader


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end = time.perf_counter()
        self.interval = self.end - self.start
        print(f"Elapsed time: {self.interval:.6f} seconds")


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def calc_loss_batch(
    input_batch: torch.Tensor,
    output_batch: torch.Tensor,
    model: torch.nn.Module,
    device: str,
) -> torch.Tensor:
    input_batch = input_batch.to(device)
    output_batch = output_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), output_batch.view(-1))


def calc_loss_loader(
    data_loader: DataLoader,
    model: torch.nn.Module,
    device: str,
    num_batches: Optional[int] = None,
) -> float:
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    num_batches = min(num_batches, len(data_loader))

    model.eval()
    with torch.no_grad():
        for i, (input_batch, target_batch) in enumerate(data_loader):
            if i >= num_batches:
                break
            total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()

    return total_loss / num_batches


def evaluate_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    eval_iter: int,
) -> tuple[float, float]:
    train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
    val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_model_simple(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer,
    generate_fn,
) -> tuple[list[float], list[float], list[int]]:
    train_losses = []
    val_losses = []
    tokens_seen = []
    token_count = 0
    global_step = 0

    model.to(device)
    model.train()

    for epoch in range(num_epochs):
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            token_count += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                tokens_seen.append(token_count)
                print(
                    f"Epoch {epoch} step {global_step}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
                )

        print(f"Epoch {epoch} complete. Generating sample text...")
        print(generate_fn(model, tokenizer, device, start_context))

    return train_losses, val_losses, tokens_seen
