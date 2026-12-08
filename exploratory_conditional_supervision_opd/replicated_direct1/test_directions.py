import torch

from worker import directions, signal


def main():
    g1 = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.001], dtype=torch.float64)
    g2 = torch.tensor([0.0, 1.0, -1.0, 0.0, -0.0009], dtype=torch.float64)
    for clip in (1.0, 0.4):
        mean = (g1 + g2) * (0.5 * clip)
        u, v = directions(g1, g2, clip)
        torch.testing.assert_close(u, mean / (mean.abs() + 1e-8))
        torch.testing.assert_close(
            v, mean / ((((g1.square() + g2.square()) * 0.5).sqrt()) * clip + 1e-8)
        )
        torch.testing.assert_close(
            directions(g1, g1, clip)[1], directions(g1, g1, clip)[0]
        )
        matched = u * (v.norm() / u.norm())
        torch.testing.assert_close(matched.norm(), v.norm())
    lp = torch.linspace(-6.0, 0.0, 16).reshape(1, 16)
    difference = torch.linspace(-2.0, 1.0, 16).reshape(1, 16)
    oracle = lp.softmax(1) * difference
    expected = torch.zeros_like(lp)
    for i in range(16):
        ix = torch.tensor([[i]])
        expected += lp.softmax(1)[0, i] * signal(
            lp, ix, difference[:, i : i + 1], "Direct-1"
        )
    torch.testing.assert_close(expected, oracle)


if __name__ == "__main__":
    main()
