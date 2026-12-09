import unittest
from panel import first_repeat, last_box, lcp


class LocationsTest(unittest.TestCase):
    def test_repeat_marks_second_copy_only_when_span_is_long_enough(self):
        block=list(range(16))
        self.assertEqual(first_repeat([90,91]+block*3),(18,16))
        self.assertIsNone(first_repeat(block*2+block[:-1]))
        self.assertEqual(first_repeat([1]*48),(1,1))

    def test_box_at_token_boundary_and_in_token(self):
        surfaces={0:b'\\box',1:b'ed{',2:b'{a}',3:b'}!',4:b'\\boxed{unfinished'}
        self.assertEqual(last_box([0,1,2,3,4],surfaces),4)
        self.assertIsNone(last_box([0,1,2],surfaces))
        self.assertEqual(lcp([1,2,3],[1,3]),1)

if __name__=='__main__':
    unittest.main()
