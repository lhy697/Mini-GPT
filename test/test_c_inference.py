import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from export_weights import load_mini_llama
from inference import next_token_logits
from tokenizer import encode


@torch.inference_mode()
def test_c_inference_parity():
    root = Path(__file__).resolve().parents[1]
    weights = root / "exports/stage11/mini_llama_weights.bin"
    model, config = load_mini_llama(root / "checkpoints/mini-llama-v1.pt")

    with TemporaryDirectory() as directory:
        executable = Path(directory) / "inference.exe"
        subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
             "inference.c", "mini_llama.c", "-o", executable, "-lm"],
            cwd=root, check=True,
        )
        for prompt in ("rede", "éred"):
            generated = torch.tensor([encode(prompt)], dtype=torch.long)
            expected = []
            for _ in range(12):
                logits = next_token_logits(model, generated, config["block_size"], None)
                token = logits.argmax(dim=-1, keepdim=True)
                expected.append(token.item())
                generated = torch.cat((generated, token), dim=1)

            output = subprocess.check_output([executable, weights, prompt, "12"], text=True)
            actual = list(map(int, output.split()))
            assert actual == expected, (prompt, actual, expected)
            print(f"{prompt!r}: {actual}")

        assert subprocess.check_output([executable, weights, "re", "0"], text=True) == "\n"
        for prompt, count in (("", "1"), ("re", "-1"), ("re", "1.5")):
            result = subprocess.run([executable, weights, prompt, count], capture_output=True)
            assert result.returncode and not result.stdout and result.stderr


if __name__ == "__main__":
    test_c_inference_parity()
