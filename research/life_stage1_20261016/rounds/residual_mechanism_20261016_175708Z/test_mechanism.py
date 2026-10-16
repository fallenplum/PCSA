import unittest
import numpy as np
import torch
from mechanism_core import permutation,assemble_oof,residual_target,net,ARMS

class MechanismTests(unittest.TestCase):
    def test_permutation_isolated_and_no_self(self):
        cells=[f'c{i}' for i in range(16)];roles={'fit':cells[:8],'select':cells[8:12],'development':cells[12:]}
        p,a=permutation(cells,roles,'synthetic')
        self.assertTrue(np.all(p!=np.arange(16)))
        for ids in roles.values():self.assertEqual({cells[p[cells.index(n)]] for n in ids},set(ids))
        self.assertTrue(all(x['final_fixed_points']==0 for x in a))
    def test_identity_only_determinism(self):
        cells=list('abcdefgh');roles={'fit':cells[:4],'select':cells[4:]}
        p,_=permutation(cells,roles,'s');q,_=permutation(cells,roles,'s')
        np.testing.assert_array_equal(p,q)
        # Reordered cache rows preserve the same name-to-name mapping.
        rev=cells[::-1];r,_=permutation(rev,roles,'s')
        self.assertEqual({cells[i]:cells[j] for i,j in enumerate(p)},{rev[i]:rev[j] for i,j in enumerate(r)})
    def test_singleton_rejected(self):
        with self.assertRaises(ValueError):permutation(['a'],{'fit':['a']},'s')
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):permutation(list('abcd'),{'fit':list('abc'),'select':list('bcd')},'s')
    def test_oof_identity_alignment(self):
        p=assemble_oof(['a','b','c'],[{'held_cells':['c','a']},{'held_cells':['b']}],[np.array([3.,1.]),np.array([2.])])
        np.testing.assert_array_equal(p,[1.,2.,3.])
    def test_missing_or_duplicate_oof_rejected(self):
        with self.assertRaises(ValueError):assemble_oof(['a','b'],[{'held_cells':['a']}],[[1.]])
        with self.assertRaises(ValueError):assemble_oof(['a','b'],[{'held_cells':['a']},{'held_cells':['a']}],[[1.],[2.]])
    def test_residual_uses_oof_not_full_fit(self):
        y=np.array([3.,4.,5.]);oof=np.array([1.,1.,2.]);t,mu,std=residual_target(y,oof)
        np.testing.assert_allclose(t*std+mu,[2.,3.,3.])
        # Full-FIT predictions are deliberately absent from target API.
    def test_parameter_matching_and_BC_equivalence(self):
        torch.set_num_threads(1)
        counts=[sum(p.numel() for p in net(a).parameters()) for a in ARMS]
        self.assertLess(max(counts)/min(counts),1.05)
        torch.manual_seed(42);b=net(ARMS[1]);torch.manual_seed(42);c=net(ARMS[2])
        w=torch.randn(2,4,3,300);s=torch.randn(2,242);m=torch.ones(2,4,dtype=torch.bool)
        with torch.no_grad():torch.testing.assert_close(b(w,s,m),c(w,s,m),rtol=0,atol=0)

if __name__=='__main__':unittest.main(verbosity=2)
