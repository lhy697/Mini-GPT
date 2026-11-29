import torch

from embedding import TokenEmbedding


def test_lookup_and_gradients():
    embedding = TokenEmbedding(vocab_size=5, d_model=2)
    weight = torch.arange(10, dtype=torch.float32).reshape(5, 2)

    with torch.no_grad():
        embedding.weight.copy_(weight)

    token_ids = torch.tensor([[1, 2, 1], [3, 0, 1]], dtype=torch.long)
    output = embedding(token_ids)

    assert output.shape == (2, 3, 2)
    assert torch.equal(output[0, 1], torch.tensor([4.0, 5.0]))
    assert torch.equal(output[0, 0], output[1, 2])

    output.sum().backward()
    expected_grad = torch.tensor([
        [1.0, 1.0],
        [3.0, 3.0],
        [1.0, 1.0],
        [1.0, 1.0],
        [0.0, 0.0],
    ])
    assert torch.equal(embedding.weight.grad, expected_grad)


if __name__ == "__main__":
    test_lookup_and_gradients()
    print("Token Embedding 检查通过")