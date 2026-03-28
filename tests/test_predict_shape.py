import torch


def test_softmax_output_shape():
    logits = torch.tensor([[1.0, 0.5, 0.2, -0.1]])
    probs = torch.softmax(logits, dim=1)
    assert probs.shape == (1, 4)
    assert abs(float(torch.sum(probs)) - 1.0) < 1e-6