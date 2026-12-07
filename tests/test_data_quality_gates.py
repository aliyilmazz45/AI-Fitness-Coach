"""Identical contradictory videos must never silently become training examples."""
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_audited_candidates import classify_duplicates,conservative_subject_groups


class QualityGateTests(unittest.TestCase):
    def row(self,path,exercise,form,subject):
        return dict(local_path=path,sha256="same-bytes",exercise_id=exercise,form_label=form,subject_id=subject)

    def test_conflict_quarantines_every_copy_without_choosing_a_label(self):
        rows=[self.row("a","E01","correct","s1"),self.row("b","E01","incorrect","s1")]
        self.assertEqual(set(classify_duplicates(rows).values()),{"conflicting_form"})
        rows[1]["exercise_id"]="E02"
        self.assertEqual(set(classify_duplicates(rows).values()),{"conflicting_exercise_and_form"})

    def test_cross_id_copy_stays_in_one_split_constraint_and_deduplicates(self):
        rows=[self.row("a","E01","correct","s1"),self.row("b","E01","correct","s2")]
        statuses=classify_duplicates(rows)
        self.assertEqual(statuses,{"a":"source_candidate","b":"redundant_exact_copy"})
        groups,links=conservative_subject_groups(rows)
        self.assertEqual(groups["s1"],groups["s2"])
        self.assertEqual(len(links),1)


if __name__=="__main__":
    unittest.main(verbosity=2)
