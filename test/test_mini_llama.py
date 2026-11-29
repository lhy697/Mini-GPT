import torch
from torch.nn import functional as F

from mini_llama import MiniLLaMA


torch.manual_seed(42)
model = MiniLLaMA(
    vocab_size=11, block_size=8, d_model=8, n_heads=2, d_ff=24, n_layers=2
).eval()
sequence = torch.randint(11, (2, 6))
token_ids, targets = sequence[:, :-1], sequence[:, 1:]
logits = model(token_ids)
assert logits.shape == (2, 5, 11)
assert torch.isfinite(logits).all()

with torch.no_grad():
    changed = token_ids.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % 11
    torch.testing.assert_close(model(changed)[:, :3], logits[:, :3])

    torch.testing.assert_close(model(token_ids, position_ids=torch.arange(5) + 7), logits)
    gapped_positions = torch.tensor([0, 1, 3, 6, 10])
    assert not torch.allclose(model(token_ids, position_ids=gapped_positions), logits)

try:
    model(torch.zeros(1, 9, dtype=torch.long))
except ValueError as error:
    assert "sequence length" in str(error)
else:
    raise AssertionError("MiniLLaMA accepted a sequence longer than block_size")

loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
loss.backward()
for name, parameter in model.named_parameters():
    assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

print("Mini LLaMA 前向、因果性与反向传播检查通过")
