import unittest
from run import WEIGHTS,key,select

class CalibrationTest(unittest.TestCase):
    def test_infeasible_and_ties(self):
        cal={'base':{'values':[[0.,1.,1.]]},'AA':{'values':[[1.,.94,.95]]}}
        for kind in ('original','residual'):
            for w in WEIGHTS[1:]:
                cal[key(kind,w)]={'values':[[2.,.96,.89]]}
        self.assertEqual(select(cal,'base'),dict(original=None,residual=None))
        self.assertEqual(select(cal,None),dict(original='original/0.125',residual='residual/0.125'))
        cal['AA']['values']=[[2.,.95,.90]]
        self.assertEqual(select(cal,'base'),dict(original='AA',residual='AA'))
        self.assertEqual(select(cal,None),dict(original='AA',residual='AA'))
