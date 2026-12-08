import unittest
from build import Build,EQUATION,foil,solve
from summarize import vector
from boundary_inventory import label

class AuditTests(unittest.TestCase):
    def test_math(self):
        for text,result in [(r'$12\div 3=4$',4),(r'$7-10=-3$',-3),(r'$2\times3=6.$',6)]:
            m=EQUATION.search(text)
            self.assertEqual(solve(m),result)
            self.assertNotEqual(int(foil('example',m['n'])),result)
        self.assertIsNone(EQUATION.search('$x+2+3=5$'))
        self.assertIsNone(EQUATION.search('$2+3=4+1$'))

    def test_matched_paths(self):
        b=Build()
        for ending,kind in [('$.','aligned'),('$\n','mismatch')]:
            r=b.contrast('The answer is $','7','8',ending)
            self.assertEqual(r['kind'],kind)
            self.assertEqual(r['m'],2)
            self.assertEqual(r['right'].replace('7','8'),r['wrong'])
        self.assertIsNone(b.contrast('Answer: ','7','70','.'))

    def test_half_tie_and_geometry(self):
        self.assertEqual(vector(dict(q=0,p=-1,d=1))[:,0].tolist(),[.5,0,1])
        self.assertEqual(label(' ab',0,3,{1},{1,2}),'inside_letters')
        self.assertEqual(label('2$\n',0,3,{1},{1,2}),'touches_space_or_symbol_only')

if __name__=='__main__':unittest.main()
