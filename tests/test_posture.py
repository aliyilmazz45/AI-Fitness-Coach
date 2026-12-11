import json,hashlib,tempfile
from pathlib import Path
import sys,unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.analysis.posture import posture_geometry,PostureClassifier,PostureMonitor,PostureGeometry,load_posture_classifier


def side_pose():
    p=np.zeros((33,4),np.float32)
    for j,xy in {0:(.64,.20),7:(.59,.20),11:(.55,.38),23:(.52,.68)}.items():
        p[j,:2]=xy;p[j,3]=1
    return p


class FixedClassifier:
    label='suitable'
    def predict(self,geometry):return (self.label,1.) if geometry.valid else ('unknown',0.)


class PostureTests(unittest.TestCase):
    def test_geometry_mirror_and_aspect_ratio_invariance(self):
        p=side_pose();a=posture_geometry(p,(640,480));self.assertTrue(a.valid)
        mirror=p.copy();mirror[:,0]=1-mirror[:,0]
        b=posture_geometry(mirror,(640,480))
        self.assertAlmostEqual(a.torso_lean_deg,b.torso_lean_deg,places=4)
        self.assertAlmostEqual(a.head_lean_deg,b.head_lean_deg,places=4)
        wide=p.copy();wide[:,0]/=2
        c=posture_geometry(wide,(1280,480))
        self.assertAlmostEqual(a.torso_lean_deg,c.torso_lean_deg,places=4)

    def test_missing_head_hips_and_frontal_view_do_not_receive_verdict(self):
        p=side_pose();p[23,3]=.2
        self.assertFalse(posture_geometry(p,(640,480)).valid)
        p=side_pose();p[12,:2]=[.85,.38];p[12,3]=1
        self.assertFalse(posture_geometry(p,(640,480)).valid)
        self.assertEqual(posture_geometry(None,(640,480)).reason,'no_person')
        with self.assertRaises(ValueError):posture_geometry(p,(0,480))

    def test_classifier_abstains_outside_train_domain_and_ambiguous_boundary(self):
        artifact=dict(schema='posture_geometry_centroids_v1',labels=['suitable','forward_lean','backward_lean'],
                      centroids=[[0,0],[30,30],[-30,-30]],scale=[10,10],radii=[2,2,2],minimum_margin=.1)
        model=PostureClassifier(artifact)
        self.assertEqual(model.predict(PostureGeometry(True,'fixture','left',0,0))[0],'suitable')
        self.assertEqual(model.predict(PostureGeometry(True,'fixture','left',15,15))[0],'unknown')
        self.assertEqual(model.predict(PostureGeometry(True,'fixture','left',70,70))[0],'unknown')

    def test_temporal_filter_time_conservation_gap_and_missing(self):
        model=FixedClassifier();monitor=PostureMonitor(model,stable_s=.2)
        p=side_pose()
        for t in [0,.1,.25,.4]:s=monitor.update(p,t,(640,480))
        self.assertEqual(s['state'],'suitable')
        self.assertAlmostEqual(sum(s['durations'].values()),.4)
        s=monitor.update(None,1.4,(640,480))
        self.assertEqual(s['state'],'unmeasurable')
        self.assertAlmostEqual(s['durations']['unmeasurable'],1.25)
        self.assertAlmostEqual(sum(s['durations'].values()),1.4)
        s=monitor.update(p,1.5,(640,480),paused=True)
        s=monitor.update(p,1.7,(640,480),paused=True)
        self.assertAlmostEqual(s['durations']['paused'],.2)
        self.assertAlmostEqual(sum(s['durations'].values()),1.7)
        with self.assertRaises(ValueError):monitor.update(p,1.7,(640,480))

    def test_alert_persistence_and_cooldown_reset_on_loss(self):
        model=FixedClassifier();model.label='forward_lean'
        monitor=PostureMonitor(model,stable_s=0,alert_after_s=.5,cooldown_s=1)
        p=side_pose();alerts=[]
        for t in np.arange(0,2,.1):
            if monitor.update(p,float(t),(640,480))['alert']:alerts.append(t)
        self.assertEqual(len(alerts),2)
        self.assertGreaterEqual(alerts[1]-alerts[0],1)
        monitor.update(None,2.1,(640,480));self.assertIsNone(monitor.bad_since)

    def test_unavailable_classifier_never_labels_visible_pose_good(self):
        monitor=PostureMonitor()
        monitor.update(side_pose(),0,(640,480));s=monitor.update(side_pose(),.2,(640,480))
        self.assertEqual(s['state'],'unmeasurable');self.assertEqual(s['durations']['suitable'],0)

    def test_position_jump_requires_new_temporal_stability(self):
        monitor=PostureMonitor(FixedClassifier(),stable_s=.1)
        p=side_pose()
        monitor.update(p,0,(640,480));monitor.update(p,.2,(640,480))
        self.assertEqual(monitor.state,'suitable')
        shifted=p.copy();shifted[:,0]-=.31
        result=monitor.update(shifted,.3,(640,480))
        self.assertTrue(result['geometry']['valid'])
        self.assertEqual(result['state'],'unmeasurable')

    def test_wrong_pose_bundle_cannot_load_source_calibrated_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs').mkdir();(root/'models').mkdir()
            (root/'configs/posture.json').write_text(json.dumps(dict(geometry_rules_calibrated=True,trained_classifier_available=True)))
            (root/'models/pose_landmarker_full.task').write_bytes(b'different bundle')
            artifact=dict(source_validation_passed=True,pose_spec=dict(model_sha256='incorrect'),
                provenance_sha256={'src/ai_fitness_coach/analysis/posture.py':hashlib.sha256((ROOT/'src/ai_fitness_coach/analysis/posture.py').read_bytes()).hexdigest()})
            (root/'models/posture_geometry.json').write_text(json.dumps(artifact))
            self.assertIsNone(load_posture_classifier(root))
