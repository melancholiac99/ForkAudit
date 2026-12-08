"""Check the actual held-out measurement against a dense, exactly soluble Jacobian."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import spectrum
from report import ca_panel


class DenseOperator:
    ca = True
    rank = 0
    arm_names = ('A', 'CA')
    size = (24, 24)

    def __init__(self):
        self.singular = torch.arange(24, 0, -1, dtype=torch.float32)
        self.test_jacobian = torch.diag(self.singular.flip(0))
        self.student_a = torch.linspace(-1, 1, 24)
        self.teacher_c = torch.cos(torch.arange(24, dtype=torch.float32))

    def labels(self, fold):
        return {'A': self.student_a, 'CA': self.teacher_c - self.student_a}

    def vjp(self, fold, vector):
        value = self.singular * vector if fold == 0 else self.test_jacobian.T @ vector
        return {'parameter': value}

    def jvp(self, fold, direction):
        value = direction['parameter']
        return self.singular * value if fold == 0 else self.test_jacobian @ value


class TestCoverage(unittest.TestCase):
    def test_held_out_difference_and_denominator(self):
        op = DenseOperator()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            reference = {'ritz_history': [{'values': op.singular.square().tolist()}], 'subspaces': {}}
            (path/'fold0.json').write_text(json.dumps(reference))
            with patch.object(spectrum, 'HERE', path), patch.object(spectrum, 'CACHE', path):
                with contextlib.redirect_stdout(io.StringIO()):
                    spectrum.solve(op, 0, device='cpu')
            actual = json.loads((path/'ca_fold0.json').read_text())
            difference = op.test_jacobian.T @ op.teacher_c - op.test_jacobian.T @ op.student_a
            self.assertAlmostEqual(actual['test_norm2']['CA'], difference.double().square().sum().item(), delta=0.002)
            for k in (1, 4, 8):
                expected = difference[:k].square().sum() / difference.square().sum()
                stats = actual['subspaces'][str(k)]
                self.assertAlmostEqual(stats['energy_fraction']['CA'], expected.item(), delta=0.0002)
            panel = '\n'.join(ca_panel(path))
            self.assertIn('测试折 0 尚无补测回执', panel)
            self.assertIn('|1|8|', panel)


if __name__ == '__main__':
    unittest.main()
