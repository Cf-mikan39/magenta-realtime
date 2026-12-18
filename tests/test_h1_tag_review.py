"""Artificial predictions only: split isolation, proxy definitions and Audit gates."""
import tempfile
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from evaluation.h1.common import atomic, digest
from evaluation.h1.tag_review import data, pipeline
from evaluation.h1.tag_review.statistics import individual, target, projected, analyze


class SplitAndMetrics(unittest.TestCase):
    def test_group_stratification_pilot_isolation_and_reproducibility(self):
        rows=[{'id':f'{g}-{j}','group_id':str(g),'genre':'a' if g<10 else 'b'} for g in range(20) for j in range(2)]
        a=data.split_groups(rows,{'0','11'})
        self.assertEqual(a,data.split_groups(rows,{'0','11'}))
        for g in range(20):
            self.assertEqual(a[f'{g}-0'],a[f'{g}-1'])
        self.assertEqual(a['0-0'],'calibration')
        self.assertEqual(a['11-1'],'calibration')
        self.assertEqual(sum(v=='audit' for v in a.values()),16)

    def test_any_hit_is_not_multilabel_recall(self):
        s=np.linspace(.9,.1,12)
        r=individual(s,[0,10])
        self.assertEqual(r['any_hit@5'],1)
        self.assertEqual(r['recall@5'],.5)
        self.assertFalse(individual(s,[])['supported'])

    def test_strict_names_and_families_are_separate(self):
        m=data.mapping('instrument')
        r={'lead_instruments':['Electric piano'],'supporting_instruments':['Piano']}
        p,_=target(r,'instrument',m,'strict')
        self.assertEqual(len(p),2)
        family,_=target(r,'instrument',m,'family')
        self.assertEqual(len(family),1)
        scores=np.zeros(40);scores[m['native_classes'].index('piano')]=.7
        self.assertAlmostEqual(projected(scores,m,'family')[family[0]],.7)
        self.assertNotEqual(m['strict']['mappings']['Piano']['labels'],m['strict']['mappings']['Electric piano']['labels'])

    def test_genre_alias_not_false_broader_synonym(self):
        m=data.mapping('genre')
        self.assertEqual(m['strict']['mappings']['Drum & Bass']['labels'],['drumnbass'])
        self.assertEqual(m['strict']['mappings']['Nu-Jazz']['labels'],[])
        self.assertEqual(m['family']['mappings']['Nu-Jazz']['labels'],['jazz'])
        self.assertEqual(m['strict']['mappings']['Drone']['labels'],[])

    def test_signed_manifest_and_immutable_candidate(self):
        value=data.signed({'x':1})
        self.assertEqual(data.verify_signed(value),value)
        with self.assertRaises(ValueError):data.verify_signed(value|{'x':2})
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'candidate.json'
            data.immutable(p,value);data.immutable(p,value)
            with self.assertRaises(ValueError):data.immutable(p,data.signed({'x':2}))

    def test_sensitivity_windows_are_global_rules_not_best_score_selection(self):
        c={'preprocessing':{'seconds':20,'start_seconds':0,'gain':.125}}
        row={'seconds':100}
        self.assertEqual(pipeline.condition(row,'middle20',c)['start_seconds'],40)
        self.assertEqual(pipeline.condition(row,'end20',c)['start_seconds'],80)
        self.assertEqual(pipeline.condition(row,'first60',c)['seconds'],60)
        self.assertEqual(pipeline.condition(row,'gain_025',c)['gain'],.25)
        with self.assertRaises(ValueError):pipeline.condition(row,'best',c)

    def test_test_path_guard_before_decode(self):
        with self.assertRaises(ValueError):
            pipeline.validate_audio({'path':'/tmp/test.wav','split':'test'})

    def test_full_saved_prediction_aggregation_coverage_and_partial_labels(self):
        names=[str(i) for i in range(12)]
        taxonomy={'native_classes':names,'strict':{'classes':names,'mappings':{s:{'labels':[s]} for s in names}}}
        rows=[{'id':str(i),'group_id':str(i),'genre':str(i),'partition':'calibration',
               'lead_instruments':[str(i)],'supporting_instruments':[str(i+10)]} for i in range(2)]
        scores=np.linspace(.9,.1,12)
        features={str(i):{'genre_scores':np.roll(scores,i),'instrument_scores':np.roll(scores,i)} for i in range(2)}
        result=analyze(rows,features,{'genre':taxonomy,'instrument':taxonomy},definitions=('strict',))
        stat=result['summary']['instrument/strict']
        self.assertEqual(stat['metrics']['any_hit@5']['mean'],1.)
        self.assertEqual(stat['micro']['recall@5'],.5)
        self.assertEqual(stat['mapped_positive_occurrences'],4)
        self.assertIn('unannotated_predictions_on_supported_rows',stat['thresholds'][0])
        self.assertNotIn('false_positive',stat['thresholds'][0])
        json.dumps(result,allow_nan=False)


class AuditGate(unittest.TestCase):
    def test_calibration_closed_after_audit_begins(self):
        with tempfile.TemporaryDirectory() as td,patch.object(pipeline,'OUT',Path(td)),patch.object(pipeline,'plan',return_value={}):
            atomic(Path(td)/'audit/started.json',{'candidate_sha':'x'})
            with self.assertRaises(ValueError):pipeline.run_calibration()
            with self.assertRaises(ValueError):pipeline.run_sensitivity()

    def test_completed_audit_verifies_seal_without_new_inference(self):
        with tempfile.TemporaryDirectory() as td,patch.object(pipeline,'OUT',Path(td)),patch.object(pipeline,'plan',return_value={}):
            out=Path(td)
            atomic(out/'reports/calibration_baseline.json',{})
            atomic(out/'reports/sensitivity.json',{})
            candidate=data.signed({'calibration_summary_sha':digest(out/'reports/calibration_baseline.json'),'sensitivity_summary_sha':digest(out/'reports/sensitivity.json')})
            atomic(out/'label_mapping/candidate_protocol.json',candidate)
            atomic(out/'audit/metrics.json',{'mock':True})
            atomic(out/'audit/complete.json',{'candidate_sha':candidate['sha256'],'files':{'audit/metrics.json':digest(out/'audit/metrics.json')}})
            with patch.object(pipeline,'predict',side_effect=AssertionError('must not infer')):
                self.assertEqual(pipeline.audit()['status'],'already_complete')
            atomic(out/'audit/metrics.json',{'mock':False})
            with self.assertRaises(ValueError):pipeline.audit()


if __name__=='__main__':unittest.main()
