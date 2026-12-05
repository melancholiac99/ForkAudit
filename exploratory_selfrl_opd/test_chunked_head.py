import unittest

import torch

from chunked_head import compact_head, pack_ids


class ChunkedHeadTest(unittest.TestCase):
    def test_full_normalization_across_chunk_boundaries(self):
        torch.manual_seed(42)
        m = torch.nn.Module()
        m.lm_head = torch.nn.Linear(48, 128, bias=False)
        x = torch.randn(1, 530, 48, requires_grad=True)
        targets = torch.randint(128, (530,))
        support = torch.randint(128, (530, 16))
        logits = m.lm_head(x)[0]
        lp = logits.log_softmax(-1)
        top = logits.topk(16).indices
        for ids, teacher in ((None, False), (support, False), (support, True)):
            keep = top if ids is None else support
            with compact_head(m, targets, ids, 16, 1., True, teacher):
                got = m.lm_head(x)[0]
            torch.testing.assert_close(got[:, 0], lp.gather(-1, targets[:, None])[:, 0])
            torch.testing.assert_close(got[:, 1], -(lp.exp()*lp).sum(-1))
            self.assertTrue(torch.equal(got[:, 2:18].long(), top if teacher else keep))
            gold = lp.gather(-1, keep)
            torch.testing.assert_close(gold, got[:, 18:34])
            if teacher:
                torch.testing.assert_close(lp.gather(-1, top), got[:, 34:])
            args = (x, m.lm_head.weight)
            a = torch.autograd.grad(gold.sum(), args, retain_graph=True)
            b = torch.autograd.grad(got[:, 18:34].sum(), args)
            for left, right in zip(a, b):
                torch.testing.assert_close(left, right, atol=1e-4, rtol=1e-5)

    def test_packed_support_shift(self):
        ids = torch.tensor([[[7],[8]], [[9],[10]]])
        indices = torch.tensor([1,2,3,4,5,6,7,8,9])
        got = pack_ids(ids, (2,5), 2, indices)
        self.assertEqual(got.flatten().tolist(), [0,7,8,0,0,0,9,10,0])
