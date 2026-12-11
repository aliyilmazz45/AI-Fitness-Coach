from pathlib import Path
import sys
import unittest
import hashlib,tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from check_project import has_obsolete_scope,file_checksum


class ProjectContractTests(unittest.TestCase):
    def test_measured_repetitions_do_not_trigger_obsolete_exercise_scope(self):
        self.assertFalse(has_obsolete_scope('| +45° | 20/20; %100 | 15/20; %100 |'))
        for text in ['20 hareket','20/20 egzersiz','20/20 kabul','H20','plank']:
            self.assertTrue(has_obsolete_scope(text))

    def test_archive_checksum_matches_bytes_across_stream_chunk_boundaries(self):
        data=b'archive checksum fixture\x00'*100000
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'archive.bin';path.write_bytes(data)
            for algorithm in ['sha256','md5']:
                size,digest=file_checksum(path,algorithm)
                self.assertEqual(size,len(data))
                self.assertEqual(digest,hashlib.new(algorithm,data).hexdigest())
