import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import TokenWindowDataset
from mini_llama import MiniLLaMA
from tokenizer import encode


MODEL_CONFIG = dict(
    vocab_size=256, block_size=4, d_model=8, n_heads=2, d_ff=24, n_layers=2, dropout=0.0
)


def run_epoch(
    model: MiniLLaMA, loader: DataLoader, optimizer: torch.optim.Optimizer | None = None
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0

    with torch.set_grad_enabled(training):
        for token_ids, targets in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(token_ids)  # (B, T, V)
            loss = F.cross_entropy(logits.flatten(end_dim=1), targets.flatten())
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError("Mini LLaMA loss must be finite")

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            # 按标签数累加，末尾不足一批时也按同样的权重统计。
            total_loss += loss_value * targets.numel()
            total_tokens += targets.numel()

    return total_loss / total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mini LLaMA on data/raw.txt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mini-llama-v1.pt"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.checkpoint.exists():
        parser.error(f"Checkpoint already exists: {args.checkpoint}")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    # 先划分原文，再分别编码和切窗。
    lines = Path("data/raw.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    seq_len = MODEL_CONFIG["block_size"]
    train_dataset = TokenWindowDataset(encode("".join(lines[:4])), seq_len=seq_len)
    val_dataset = TokenWindowDataset(encode("".join(lines[4:])), seq_len=seq_len)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=2)

    model = MiniLLaMA(**MODEL_CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer)
        val_loss = run_epoch(model, val_loader)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}", flush=True)

    checkpoint = {
        "model_type": "mini_llama",
        "model_config": MODEL_CONFIG,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "tokenizer": "utf8_bytes",
        "epoch": args.epochs,
        "global_step": args.epochs * len(train_loader),
        "val_loss": history[-1]["val_loss"],
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "train_generator_state": generator.get_state(),
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.checkpoint.parent) as temp_dir:
        temporary_path = Path(temp_dir) / args.checkpoint.name
        torch.save(checkpoint, temporary_path)
        temporary_path.rename(args.checkpoint)

    # 从磁盘重建模型，比较同一验证批次的 logits。
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    restored = MiniLLaMA(**saved["model_config"]).eval()
    restored.load_state_dict(saved["model_state"])
    token_ids, _ = next(iter(val_loader))
    with torch.inference_mode():
        torch.testing.assert_close(restored(token_ids), model(token_ids), rtol=0, atol=0)
    print(f"Checkpoint verified: {args.checkpoint}")


if __name__ == "__main__":
    main()
