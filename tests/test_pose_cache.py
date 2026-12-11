"""Resume/atomicity contracts without bundled videos or MediaPipe weights."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_fitness_coach.data.pose_cache import (
    CacheInvalid, ExtractionStopped, cache_key, cache_lock, extract_video, sha256, validate_cache,
)


class FakeCapture:
    def __init__(self, count=3):
        self.count = count
        self.current = 0
        self.closed = False

    def isOpened(self): return True
    def get(self, prop): return 30.0 if prop == cv2.CAP_PROP_FPS else 0
    def read(self):
        if self.current >= self.count: return False, None
        self.current += 1
        return True, np.zeros((6, 8, 3), np.uint8)
    def release(self): self.closed = True


class FakeEstimator:
    def __init__(self): self.calls = 0; self.closed = False
    def predict(self, frame, timestamp_ms):
        self.calls += 1
        if self.calls == 1: return None, None
        image = np.full((33, 4), 0.5, np.float32); image[:, 3] = 1
        world = image.copy(); world[:, :3] = 0
        return image, world
    def close(self): self.closed = True


class PoseCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.mp4'; self.source.write_bytes(b'unit-test-source')
        self.row = dict(frames='3',fps='30',width='8',height='6',bytes=str(self.source.stat().st_size),sha256=sha256(self.source))
        self.spec = dict(model_sha256='fake-bundle',mediapipe_version='test')
        self.key = cache_key(self.row['sha256'],self.spec)
        self.target = self.root / (self.key+'.npz')

    def tearDown(self): self.temp.cleanup()

    def extract(self, **kwargs):
        return extract_video(self.source,self.row,self.target,self.spec,kwargs.pop('estimator_factory',FakeEstimator),
                             capture_factory=kwargs.pop('capture_factory',lambda _:FakeCapture()),reserve_bytes=0,**kwargs)

    def test_complete_cache_roundtrip_and_skip_without_inference(self):
        est = FakeEstimator(); cap = FakeCapture()
        result = self.extract(estimator_factory=lambda:est,capture_factory=lambda _:cap)
        self.assertEqual(result['status'],'extracted')
        self.assertEqual(result['pose_detected_frames'],2)
        self.assertTrue(est.closed and cap.closed)
        self.assertFalse(self.target.with_suffix('.partial').exists())
        before = self.target.stat().st_mtime_ns
        def forbidden(): raise AssertionError('Valid resume must not construct another pose model')
        result = self.extract(estimator_factory=forbidden)
        self.assertEqual(result['status'],'reused')
        self.assertEqual(self.target.stat().st_mtime_ns,before)
        with np.load(self.target,allow_pickle=False) as data:
            self.assertFalse(data['pose_detected'][0])
            self.assertFalse(data['world_landmarks'][0].any())
            self.assertEqual(data['image_landmarks'][1,0,0],0.5)
            self.assertEqual(data['world_landmarks'][1,0,0],0)
        validate_cache(self.target,self.key,self.row,self.spec)

    def test_interruption_and_short_decode_never_mark_complete(self):
        calls = [0]
        def stop(): calls[0]+=1; return calls[0]>1
        with self.assertRaises(ExtractionStopped):self.extract(should_stop=stop)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.target.with_suffix('.partial').exists())
        # An unsuccessful rebuild must not overwrite an existing artifact.
        self.target.write_bytes(b'old-invalid-artifact')
        with self.assertRaises(ValueError):self.extract(capture_factory=lambda _:FakeCapture(count=2))
        self.assertEqual(self.target.read_bytes(),b'old-invalid-artifact')

    def test_corrupt_completed_cache_is_rebuilt_atomically(self):
        self.target.write_bytes(b'not-a-valid-zip')
        result=self.extract()
        self.assertEqual(result['status'],'extracted')
        self.assertIsNotNone(result['previous_invalid_cache'])
        validate_cache(self.target,self.key,self.row,self.spec)

    def test_changed_source_and_changed_model_invalidate_reuse(self):
        self.extract()
        self.assertNotEqual(self.key,cache_key(self.row['sha256'],dict(self.spec,model_sha256='other')))
        self.assertEqual(self.key,cache_key(self.row['sha256'],dict(reversed(list(self.spec.items())))))
        self.source.write_bytes(b'changed-source')
        with self.assertRaises(ValueError):self.extract()

    def test_bad_metadata_nonfinite_and_frame_order_are_rejected(self):
        self.extract()
        with np.load(self.target,allow_pickle=False) as data: values={k:data[k] for k in data.files}
        original=values['world_landmarks'].copy();values['world_landmarks'][1,0,0]=np.nan
        np.savez_compressed(self.target,**values)
        with self.assertRaises(CacheInvalid):validate_cache(self.target,self.key,self.row,self.spec)
        values['world_landmarks']=original;values['frame_indices']=np.array([0,2,1],np.int64)
        np.savez_compressed(self.target,**values)
        with self.assertRaises(CacheInvalid):validate_cache(self.target,self.key,self.row,self.spec)

    def test_disk_reserve_stops_before_inference_and_lock_releases(self):
        with patch('ai_fitness_coach.data.pose_cache.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
            with self.assertRaises(OSError):self.extract()
        with cache_lock(self.root / 'locked'):
            with self.assertRaises(RuntimeError):
                with cache_lock(self.root / 'locked'): pass
        with cache_lock(self.root / 'locked'): pass


if __name__=='__main__': unittest.main()
