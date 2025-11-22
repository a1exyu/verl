import torch

from verl.trainer.ppo.weighted_grpo import build_group_ids_tensor, normalize_group_weights


def test_build_group_ids_tensor_orders_groups():
    uids = ["uid_a", "uid_b", "uid_a", "uid_c"]
    ids = build_group_ids_tensor(uids, device=torch.device("cpu"))
    assert ids.tolist() == [0, 1, 0, 2]


def test_normalize_group_weights_temperature_limits():
    scores = torch.tensor([0.1, 0.9, 0.2, 0.8], dtype=torch.float32)
    group_ids = torch.tensor([0, 0, 1, 1])
    weights = normalize_group_weights(scores, group_ids, temperature=1e6, epsilon=0.0)
    expected = torch.tensor([0.5, 0.5, 0.5, 0.5])
    assert torch.allclose(weights, expected, atol=1e-3)


def test_normalize_group_weights_clamps_with_epsilon():
    scores = torch.tensor([0.0, 5.0, 1.0], dtype=torch.float32)
    group_ids = torch.tensor([0, 0, 0])
    weights = normalize_group_weights(scores, group_ids, temperature=0.5, epsilon=0.1)
    assert torch.allclose(weights.sum(), torch.tensor(1.0))
    uniform = torch.full_like(weights, 1 / 3)
    assert torch.all((weights - uniform).abs() <= 0.1 + 1e-5)
