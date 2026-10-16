"""Synthetic tests only; no project data, model or checkpoint access."""
from contextlib import ExitStack
import io
import unittest
import zipfile
import numpy as np
from audit_support import Rows,summarize

class AuditTests(unittest.TestCase):
    def test_selected_row_and_scalar_alignment(self):
        a=np.arange(24,dtype=np.float32).reshape(4,6);buf=io.BytesIO()
        np.savez_compressed(buf,a=a,e=np.array([11.,22.,33.,44.],dtype=np.float32));buf.seek(0)
        with ExitStack() as stack:
            z=stack.enter_context(zipfile.ZipFile(buf));r=Rows(z,'a',stack);e=Rows(z,'e',stack)
            np.testing.assert_array_equal(r.row(1),a[1]);np.testing.assert_array_equal(r.row(3),a[3]);self.assertEqual(float(e.row(2)),33.)
    def test_fortran_order_rejected(self):
        buf=io.BytesIO();np.savez_compressed(buf,a=np.asfortranarray(np.arange(12).reshape(3,4)));buf.seek(0)
        with ExitStack() as stack:
            z=stack.enter_context(zipfile.ZipFile(buf))
            with self.assertRaises(ValueError):Rows(z,'a',stack)
    def test_fixed_point_intersection_differs_from_complete_interval(self):
        records={}
        for i,end in enumerate([200,500]):
            m=np.zeros(5000,dtype=bool);m[100:end]=True
            if i:m[150]=False
            target=np.zeros(5000,dtype=np.float32);target[:end]=.5
            records[str(i)]={'domain':'synthetic','trajectory_mask':m,'soh_trajectory':target,'eol_index':np.array(float(end)),
                             'soh_input':target[:100].copy(),'cycle_attn_mask':np.ones(100,dtype=bool),'exposure_roles':{'train'}}
        support,endpoint,patterns,exposure=summarize(records)
        r=next(r for r in support if r['physical_cycle']==200)
        self.assertEqual(r['evaluation_supported'],2)
        self.assertEqual(r['same_records_all_fixed_horizons_through_H'],2)
        self.assertEqual(r['same_records_every_cycle_101_through_H'],1)
    def test_zero_encoded_tail_is_not_evaluation_support(self):
        m=np.zeros(5000,dtype=bool);m[100:201]=True;t=np.zeros(5000,dtype=np.float32)
        r={'domain':'synthetic','trajectory_mask':m,'soh_trajectory':t,'eol_index':np.array(201.),
           'soh_input':t[:100].copy(),'cycle_attn_mask':np.ones(100,dtype=bool),'exposure_roles':{'inner'}}
        support,_,_,_=summarize({'synthetic_record':r})
        self.assertEqual(next(x for x in support if x['physical_cycle']==5000)['evaluation_supported'],0)
        self.assertEqual(next(x for x in support if x['physical_cycle']==200)['evaluation_supported'],1)

if __name__=='__main__':unittest.main(verbosity=2)
