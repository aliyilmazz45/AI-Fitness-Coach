from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from ai_fitness_coach.features.invariant_form import encode_invariant_form,reset_window_derivative,InvariantFormScaler


class InvariantFormFeatureTests(unittest.TestCase):
    def source(self):
        rng=np.random.default_rng(42);x=np.zeros((45,314),np.float32);x[:,:99]=rng.normal(size=(45,99));x[:,132:165]=1;x[:,313]=1
        return x

    def test_invariant_under_rigid_rotation_translation_and_scale(self):
        x=self.source();y=x.copy();theta=.73
        r=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
        y[:,:99]=(x[:,:99].reshape(-1,33,3)@r.T*3.2+[7,-4,2]).reshape(-1,99)
        a=encode_invariant_form(x,np.arange(45)/20);b=encode_invariant_form(y,np.arange(45)/20)
        np.testing.assert_allclose(a,b,atol=3e-5,rtol=3e-5)

    def test_missing_and_degenerate_geometry_stays_masked(self):
        x=self.source();x[:,132:165]=0
        self.assertFalse(encode_invariant_form(x,np.arange(45)/20).any())
        x=self.source();x[:,:99]=0
        self.assertFalse(encode_invariant_form(x,np.arange(45)/20).any())
        with self.assertRaises(ValueError):encode_invariant_form(x,np.zeros(45))

    def test_window_reset_removes_previous_feature_dependency(self):
        x=self.source();y=x.copy();y[0,:99]+=np.arange(99)*10
        a=reset_window_derivative(encode_invariant_form(x,np.arange(45)/20)[1:41])
        b=reset_window_derivative(encode_invariant_form(y,np.arange(45)/20)[1:41])
        np.testing.assert_array_equal(a,b);self.assertFalse(a[0,22:44].any());self.assertFalse(a[0,66:88].any())

    def test_scaler_uses_observed_train_values_and_roundtrips(self):
        x=encode_invariant_form(self.source(),np.arange(45)/20);scaler=InvariantFormScaler()
        with self.assertRaises(ValueError):scaler.fit_recording(x,partition='validation')
        scaler.fit_recording(x,partition='train');scaler.freeze();output=scaler.transform(x)
        self.assertFalse(output[0,22:44].any());np.testing.assert_array_equal(output[:,44:],x[:,44:])
        restored=InvariantFormScaler.from_dict(scaler.to_dict());np.testing.assert_array_equal(output,restored.transform(x))
        with self.assertRaises(ValueError):scaler.fit_recording(x,partition='train')


if __name__=='__main__':unittest.main()
