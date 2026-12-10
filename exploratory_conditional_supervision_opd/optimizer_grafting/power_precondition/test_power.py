import unittest

import torch

from check import adaptive


class AdaptiveDirectionTest(unittest.TestCase):
    def test_equal_radius_and_direction(self):
        m = torch.tensor([-.7, .004, .01], dtype=torch.float32)
        v = torch.tensor([.3, .05, .0001], dtype=torch.float32)
        meta = dict(lr=.01, eps=1e-8, betas=(.9, .999))
        for step in (1, 25):
            den = (v.double() / (1-.999**step)).sqrt() + meta['eps']
            adam = m.double() / den
            radius = meta['lr'] * adam.norm() / (1-.9**step)
            for alpha in (0., .05, .1, .25, .5, 1.):
                direction = m.double() / den**alpha
                update, err = adaptive(m, v, step, meta, 'power', alpha)
                self.assertLess(err, 1e-6)
                torch.testing.assert_close(update.double(), -radius * direction / direction.norm(), atol=1e-9, rtol=1e-6)
            update, err = adaptive(torch.zeros_like(m), v, step, meta, 'fusion', .25)
            self.assertEqual(update.count_nonzero().item(), 0)
            self.assertEqual(err, 0.)


if __name__ == '__main__':
    unittest.main()
