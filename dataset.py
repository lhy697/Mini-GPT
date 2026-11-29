import torch
from torch.utils.data import Dataset


class TokenWindowDataset(Dataset):
    def __init__(self, token_ids: list[int], seq_len: int):
        if seq_len < 1 or len(token_ids) < seq_len + 1:
            raise ValueError("需要正数 seq_len 和至少 seq_len + 1 个 token")

        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.tokens) - self.seq_len

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)

        window = self.tokens[index : index + self.seq_len + 1]
        return window[:-1], window[1:]