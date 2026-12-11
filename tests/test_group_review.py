import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_fitness_coach.data.groups import connected_groups, propose_partitions, require_approved_split, propose_covered_partitions


class GroupReviewTests(unittest.TestCase):
    def test_transitive_family_duplicate_and_near_edges_keep_one_group(self):
        groups=connected_groups(['original','augment','bridge','near','other'],
                                [('original','augment'),('augment','bridge'),('bridge','near')])
        self.assertEqual(len({groups[k] for k in ['original','augment','bridge','near']}),1)
        self.assertNotEqual(groups['original'],groups['other'])
        again=connected_groups(['other','near','bridge','augment','original'],
                               [('near','bridge'),('bridge','augment'),('augment','original')])
        self.assertEqual(groups,again)
        with self.assertRaises(ValueError):connected_groups(['a'],[('a','unknown')])

    def test_small_group_allocation_and_order_independence(self):
        keys=[f'g{i}' for i in range(5)]
        split=propose_partitions(keys)
        self.assertEqual(split,propose_partitions(list(reversed(keys))+keys))
        self.assertEqual(set(split.values()),{'train','validation','test'})
        self.assertEqual(sum(v=='train' for v in split.values()),3)
        with self.assertRaises(ValueError):propose_partitions(['a','b'])
        with self.assertRaises(ValueError):propose_partitions(keys,ratios=(0.8,0.2,0.2))

    def test_drafts_and_unknown_identity_fail_closed(self):
        for manifest in ({},{'status':'diagnostic_proposal_not_training'},
                         {'status':'approved_for_training','person_independence_verified':False,'group_leakage_checks_passed':True}):
            with self.assertRaises(ValueError):require_approved_split(manifest)
        require_approved_split({'status':'approved_for_training','person_independence_verified':True,'group_leakage_checks_passed':True})

    def test_coverage_search_preserves_people_and_reports_impossible_class(self):
        rows=[dict(group_id=f'g{i}',class_id=c) for i in range(8) for c in ['a','b']]
        rows += [dict(group_id='partial_person',class_id='a')]
        assignment,info=propose_covered_partitions(rows)
        self.assertTrue(info['coverage_complete'])
        self.assertEqual((assignment,info),propose_covered_partitions(list(reversed(rows))))
        rows += [dict(group_id='unique',class_id='only_one_person')]
        _,info=propose_covered_partitions(rows,attempts=8)
        self.assertFalse(info['coverage_complete'])
        self.assertGreaterEqual(info['missing_class_partition_pairs'],2)


if __name__=='__main__':unittest.main()
