from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_fitness_coach.data.joint_research import potential_alias_crossings,validate_joint_research


class JointResearchDataTests(unittest.TestCase):
    def test_unknown_aliases_are_not_identity_assertions(self):
        rows=[dict(source_id='rehab24',group_id='rehab24:1',proposed_partition='train'),
              dict(source_id='rehab26',group_id='rehab26:A',proposed_partition='validation')]
        pairs=potential_alias_crossings(rows)
        self.assertEqual(len(pairs),1);self.assertTrue(pairs[0]['cross_partition_if_same_person'])
        self.assertEqual(pairs[0]['identity_status'],'unresolved_possible_pair_not_asserted')
        rows.append(dict(source_id='rehab24',group_id='rehab24:1',proposed_partition='test'))
        with self.assertRaises(ValueError):potential_alias_crossings(rows)

    def test_final_or_live_approval_not_allowed_by_research_schema(self):
        with self.assertRaises(ValueError):validate_joint_research(dict(schema='full_13_bags',runtime_activation_allowed=True))


if __name__=='__main__':unittest.main()
