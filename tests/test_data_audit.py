"""Guard source recording identities and repetition boundary handling."""
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from audit_training_data import parse_rehab24_filename,interval_status


class DataAuditTests(unittest.TestCase):
    def test_suffixed_recordings_remain_distinct_and_camera_is_preserved(self):
        a=parse_rehab24_filename("PM_117a-Camera17-30fps")
        b=parse_rehab24_filename("PM_117b-Camera18-30fps-transposed")
        self.assertEqual(a[:2],("PM_117a","17"))
        self.assertEqual(b[:2],("PM_117b","18"))
        self.assertNotEqual(a[0],b[0])

    def test_inclusive_last_frame_at_length_is_rejected_without_clipping(self):
        self.assertEqual(interval_status(0,99,100),"in_bounds")
        self.assertEqual(interval_status(0,100,100),"out_of_bounds")
        self.assertEqual(interval_status(-1,80,100),"invalid_interval")
        self.assertEqual(interval_status(5,4,100),"invalid_interval")
        self.assertEqual(interval_status(0,10,0),"missing_or_unreadable_asset")


if __name__=="__main__":
    unittest.main(verbosity=2)
