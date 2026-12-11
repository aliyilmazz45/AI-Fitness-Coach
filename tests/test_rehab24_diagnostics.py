from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from ai_fitness_coach.data.rehab24_diagnostics import camera_orientation,source_side_chain,observation_summary,form_errors,first_source_pairs


class Rehab24DiagnosticTests(unittest.TestCase):
    def test_camera_views_preserve_source_semantics(self):
        self.assertEqual(camera_orientation('front','camera18'),'side')
        self.assertEqual(camera_orientation('profile','camera18'),'front')
        self.assertEqual(camera_orientation('half-profile','camera17'),'half-profile')
        with self.assertRaises(ValueError):camera_orientation('unknown','camera17')

    def test_annotated_side_and_bilateral_evidence_are_distinct(self):
        x=np.ones((40,314),np.float32);x[:,132+26]=0
        profile={'measurement_joint_sets':{'bilateral':['left_ankle','right_knee']}}
        bag=dict(partition='train',exercise_id='E09',source_subtype='front leg left',windows=[dict(window_start=0,window_stop=40)])
        result=observation_summary(x,profile,bag)
        self.assertFalse(result['has_eligible_window']);self.assertTrue(result['annotated_side_has_evidence'])
        self.assertIsNone(source_side_chain('E09','unknown'))
        bag['partition']='validation'
        with self.assertRaises(ValueError):observation_summary(x,profile,bag)

    def test_unknown_stays_in_full_error_denominator(self):
        result=form_errors([dict(truth_form=0,pred=0),dict(truth_form=1,pred=2),dict(truth_form=1,pred=0)],'pred')
        self.assertEqual(result['accuracy'],1/3);self.assertEqual(result['unknown'],1);self.assertEqual(result['false_correct'],1)

    def test_visual_pairs_never_cross_recording_or_subtype(self):
        def row(path,label,first,subtype='left leg'):
            return dict(partition='train',exercise_id='E09',source_camera_view='camera17',source_path=path,
                        source_orientation='front',source_subtype=subtype,form_target=label,source_first_frame=first,
                        bag_id=path+str(first),core={'status':'conditional_common_core'})
        rows=[row('a',0,1),row('b',1,2),row('a',1,3,'right leg')]
        self.assertIsNone(first_source_pairs(rows,'E09','camera17'))
        rows.append(row('a',1,4));pair=first_source_pairs(rows,'E09','camera17')
        self.assertEqual([r['source_first_frame'] for r in pair],[1,4])


if __name__=='__main__':unittest.main()
