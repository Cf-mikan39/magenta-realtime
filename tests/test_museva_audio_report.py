"""Synthetic numerical report/plot integration, in the plotting environment."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np

from projection.direct_text_data import save,read,digest,identity,POLICY as TEXT_POLICY,SCHEMA as TEXT_SCHEMA
from projection.direct_text_metrics import embedding_metrics
from projection.museva_audio_metrics import retrieval,token_metrics,describe_embeddings
from scripts.museva_direct_audio_report import comparison,report


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.base=Path(tmp.name)
        root=self.base/'audio';phase1=self.base/'text';self.root=root;self.phase1=phase1
        for p in ('evaluation/embedding','evaluation/rvq','audit/decode','comparison','clip','imagebind'):(root/p).mkdir(parents=True)
        for p in ('evaluation/text','evaluation/mapper','dataset_audit'):(phase1/p).mkdir(parents=True)
        rng=np.random.RandomState(4);y=rng.normal(size=(4,768)).astype(np.float32);mean=y[:2].mean(0)
        rows=[{'id':str(i),'split':'train' if i<2 else 'val','group_id':str(i),'audio_key':str(i)} for i in range(4)]
        td={'schema':TEXT_SCHEMA,'policy':TEXT_POLICY,'rows':rows};td['fingerprint']=identity(td)
        save(phase1/'dataset_audit/dataset.json',td);save(root/'evaluation/embedding/val_rows.json',rows[2:])
        allmetrics={};allrvq={};codes=np.tile(np.arange(12,dtype=np.int32),(2,1))
        for split,idx in (('train',[0,1]),('val',[2,3])):
            oracle=y[idx];pred=oracle*.8+.2*mean;baseline=np.broadcast_to(mean,oracle.shape)
            predictions={'oracle':oracle,'mean_audio':baseline,'clip':pred,'imagebind':pred}
            if split=='val':predictions.update(old_clip=pred*.9,old_imagebind=pred*.9,clip_shuffled=pred[::-1],imagebind_shuffled=pred[::-1])
            allmetrics[split]={k:{'embedding':embedding_metrics(v,oracle,mean),'distribution':describe_embeddings(v),
                                  'retrieval':retrieval(v,oracle,[rows[i] for i in idx])} for k,v in predictions.items()}
            allrvq[split]={k:token_metrics(codes,codes) for k in predictions}
        audio={'space':'musiccoca_audio','splits':allmetrics};save(root/'evaluation/embedding/metrics.json',audio)
        save(root/'evaluation/rvq/metrics.json',{'splits':allrvq})
        text=deepcopy(audio);text.pop('space');text.update(output_space='musiccoca_text_raw',dataset_fingerprint=td['fingerprint'])
        for split in text['splits']:text['splits'][split]['mean_text']=text['splits'][split].pop('mean_audio')
        save(phase1/'evaluation/text/text_metrics.json',text)
        save(phase1/'evaluation/mapper/mapper_metrics.json',{'conditions':{},'dataset_fingerprint':td['fingerprint'],
            'text_metrics_sha256':digest(phase1/'evaluation/text/text_metrics.json')})
        summary={k:{'median':1.,'p95':2.} for k in ('encoder_ms','projection_ms','rvq_ms','total_ms')}
        save(root/'evaluation/latency.json',{'models':{k:{'summary':summary} for k in ('clip','imagebind')}})
        save(phase1/'evaluation/latency.json',{'models':{k:{'warm':{'image_to_rvq':{'median_seconds':.03}}} for k in ('clip','imagebind')}})
        save(root/'audit/static.json',{'counts':{'train':2,'val':2}})
        save(root/'audit/dataset.json',{'excluded_rows':[]})
        dup={'duplicate_excess':0,'cross_split_groups':0,'groups':[]}
        save(root/'audit/decode/full.json',{'status':'passed','very_quiet_count':0,'overrange_count':0,'byte_duplicates':dup,'pcm_duplicates':dup})
        for kind in ('clip','imagebind'):
            save(root/kind/'history.json',[{'epoch':1,'train_loss':2.,'val_loss':3.},{'epoch':2,'train_loss':1.,'val_loss':2.}])
            save(root/kind/'summary.json',{'best_epoch':2,'last_epoch':2,'best_val_loss':2.,'epoch_seconds':.1,'best_sha256':'synthetic'})
        self.config={'phase1':str(phase1)}

    def test_report_and_scientific_plot_from_separate_spaces(self):
        x=comparison(self.config,self.root)
        self.assertEqual(x['counts']['audio_train'],2)
        self.assertIn('no absolute Audio/Text',x['comparison_policy'])
        self.assertTrue((self.root/'comparison/learning_and_mean.png').exists())
        path=self.base/'report.md';report(self.config,self.root,path)
        text=path.read_text();self.assertIn('Q6',text);self.assertIn('未評価',text);self.assertIn('Raw Audio',text)
        self.assertIn('strict_pair',text)

    def test_mixed_space_prevents_comparison(self):
        path=self.root/'evaluation/embedding/metrics.json';a=read(path);a['space']='musiccoca_text_raw'
        import json
        path.write_text(json.dumps(a))
        with self.assertRaisesRegex(ValueError,'space'):comparison(self.config,self.root)
        self.assertFalse((self.root/'comparison/comparison.json').exists())


if __name__=='__main__':unittest.main()
