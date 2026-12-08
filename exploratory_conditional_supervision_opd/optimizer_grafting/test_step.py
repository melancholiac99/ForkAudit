import torch
from replay import objective, step


def test():
    torch.manual_seed(42)
    for scale in (0.0, 1e-9, 0.01):
        p = torch.randn(71)
        g = torch.randn_like(p) * scale
        ref = p.clone()
        ref.grad = -0.47 * g
        torch.optim.AdamW([ref], lr=1e-6, weight_decay=0.01, foreach=False).step()
        adam, graft, error = step(p, g, 0.47)
        torch.testing.assert_close(adam, ref, rtol=0, atol=1e-10)
        assert error < 1e-6
        assert torch.isfinite(graft).all()
    ratios = torch.tensor([2.0, 0.3, 1.0, 2.0, 0.3, 4.0, 1.0])
    advantages = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    expected = torch.tensor([1.2, 0.3, 1.0, -2.0, -0.8, -3.0, -1.0])
    torch.testing.assert_close(objective(ratios.log(), advantages), expected)


if __name__ == "__main__":
    test()
