from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.features.world import encode_sequence
from ai_fitness_coach.features.batch import encode_sequence_batch
from ai_fitness_coach.features.scaling import MaskedStandardizer


class TrainingFeatureTests(unittest.TestCase):
    def poses(self):
        rng=np.random.default_rng(42)
        p=rng.normal(size=(32,33,4)).astype(np.float32);p[:,:,3]=1
        p[3,23,3]=0;p[5,11,3]=0;p[7,:,:]=np.nan
        p[9,12,:3]=p[9,24,:3];p[9,11,:3]=p[9,23,:3]
        p[15:18,14,3]=.1
        return p

    def test_vectorized_features_match_live_encoder_on_gaps_masks_and_realistic_geometry(self):
        p=self.poses();t=np.arange(len(p))/30;t[20:]+=1
        actual=encode_sequence_batch(p,t,coordinate_space='world_xyz')
        expected=encode_sequence(p,t,coordinate_space='world_xyz')
        np.testing.assert_allclose(actual,expected,rtol=5e-5,atol=2e-5)
        for a,b in [(99,165),(264,297),(305,314)]:np.testing.assert_array_equal(actual[:,a:b],expected[:,a:b])
        with self.assertRaises(ValueError):encode_sequence_batch(p,t,coordinate_space='image_pixel_xy')
        with self.assertRaises(ValueError):encode_sequence_batch(p,t[::-1],coordinate_space='world_xyz')

    def test_batch_is_prefix_causal_and_does_not_share_state_between_recordings(self):
        p=self.poses();t=np.arange(len(p))/30
        a=encode_sequence_batch(p,t,coordinate_space='world_xyz')
        p[20:,:,:3]+=10
        b=encode_sequence_batch(p,t,coordinate_space='world_xyz')
        np.testing.assert_array_equal(a[:20],b[:20])
        np.testing.assert_array_equal(a[0,165:297],0)

    def test_scaler_only_fits_train_and_preserves_missing_zero_and_mask_channels(self):
        x=encode_sequence_batch(self.poses(),np.arange(32)/30,coordinate_space='world_xyz')
        s=MaskedStandardizer()
        with self.assertRaises(ValueError):s.fit_recording(x,partition='validation')
        s.fit_recording(x,partition='train');s.freeze();y=s.transform(x)
        np.testing.assert_array_equal(y[:,99:165],x[:,99:165])
        np.testing.assert_array_equal(y[:,264:297],x[:,264:297])
        np.testing.assert_array_equal(y[7,:99],0)
        np.testing.assert_array_equal(y[7,165:264],0)
        self.assertTrue(np.isfinite(y).all())
        frozen=s.to_dict();s.transform(x*0)
        self.assertEqual(s.to_dict(),frozen)
        np.testing.assert_array_equal(MaskedStandardizer.from_dict(frozen).transform(x),y)
        with self.assertRaises(ValueError):s.fit_recording(x,partition='train')
