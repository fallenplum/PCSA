"""Synthetic coverage and algebra checks, no production data required."""
import unittest
import numpy as np
import torch
import fusion as f


class Checks(unittest.TestCase):
    def test_switch(self):
        h=np.array([1,200,201,500,501,1000,1001])
        w=f.gates(h,.1)
        np.testing.assert_array_equal(w[3]+w[4],np.ones(len(h)))
        np.testing.assert_array_equal(w[5:8],h[None]<=np.array([200,500,1000])[:,None])
        np.testing.assert_allclose(w[3,[0,1,5,6]],[1,1,0,0])
        np.testing.assert_allclose(f.optimum(np.array([1.,0.,2.,1.])),[0,1])

    def test_curve(self):
        valid=torch.ones(2,1200,dtype=torch.bool)
        valid[1,49]=False
        data=dict(labels=dict(soh_target=torch.ones(2,1200),soh_label_valid=valid,
                              eol_cycle_number=torch.tensor([1199,300])))
        x=np.zeros((2,4,5,3,1200))
        x[:,:,:,0]=.003
        x[:,:,:,1]=.001
        x[:,:,:,2]=-.001
        r=f.evaluate(data,x,np.array([.25,.5]))
        self.assertTrue(np.isfinite(r["same"][0]).all())
        self.assertTrue(np.isnan(r["same"][1]).all())
        self.assertFalse(r["coverage"][1,2].any())
        np.testing.assert_allclose(r["score"][0,:,f.INDEX("A0_oracle")],0,atol=1e-10)
        np.testing.assert_allclose(r["curve"][0,:,f.INDEX("A0_H500"),4],.004)
        np.testing.assert_allclose(r["curve"][0,:,f.INDEX("A0_H500"),7],.004)
        self.assertTrue(np.isnan(r["curve"][1,:,0,4]).all())

    def test_sampling(self):
        groups=np.array([1,1,2])
        x=np.broadcast_to(np.array([1.,3.,8.])[:,None,None],(3,5,1))
        weights=np.array([[2,0],[1,1],[0,2]])
        m,n=f.group_draws(x,groups,weights,np.ones((3,5))/5)
        np.testing.assert_allclose(m[:,0],[2,4,8])
        np.testing.assert_array_equal(n,[4,3,2])


if __name__=="__main__":
    unittest.main()
