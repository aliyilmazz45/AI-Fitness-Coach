import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.features.bag_statistics import latent_statistics,fit_statistics_scaler,probe_inputs


class BagStatisticsTests(unittest.TestCase):
    def test_variability_preserves_information_lost_by_mean(self):
        steady=np.array([[2.,2.],[2.,2.]],np.float32)
        changing=np.array([[0.,1.],[4.,3.]],np.float32)
        a,b=latent_statistics(steady),latent_statistics(changing)
        np.testing.assert_array_equal(a[:2],b[:2])
        self.assertFalse(np.array_equal(a[2:],b[2:]))
        np.testing.assert_allclose(b,latent_statistics(changing[::-1]))
        np.testing.assert_allclose(b,latent_statistics(np.tile(changing,(3,1))))
        np.testing.assert_array_equal(latent_statistics(changing[:1])[2:4],0)

    def test_training_only_scaler_and_same_mean_channels_in_control(self):
        x=np.array([[1,2,0,1,3,4],[3,4,2,3,5,6]],np.float32)
        with self.assertRaises(ValueError):fit_statistics_scaler(x,partition='validation')
        scaler=fit_statistics_scaler(x,partition='train')
        before=dict(scaler)
        control=probe_inputs(x,scaler,'mean_only');rich=probe_inputs(x,scaler,'mean_std_max')
        np.testing.assert_array_equal(control[:,:2],rich[:,:2])
        np.testing.assert_array_equal(control[:,2:],0)
        self.assertEqual(scaler,before)
        for value in [np.empty((0,2)),np.array([[np.nan,1]])]:
            with self.assertRaises(ValueError):latent_statistics(value)
        with self.assertRaises(ValueError):probe_inputs(x,scaler,'unknown')
        with self.assertRaises(ValueError):probe_inputs(x,{**scaler,'std':[0]*6},'mean_only')
