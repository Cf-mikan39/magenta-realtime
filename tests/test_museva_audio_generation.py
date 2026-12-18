"""Original JAX API source with synthetic sampler; no model construction."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from PIL import Image

from test_museva_phase2_pilot import original_api_mock
from projection.pilot_inputs import GENERATION
from projection.direct_text_data import read,digest,save,array
from projection.museva_audio_generation import generate_audio_clips,package_comparison,generate,TEXT_LABELS


class GenerationTests(unittest.TestCase):
    def test_separate_smoke_command_from_sealed_best_predictions(self):
        from scripts.museva_direct_audio import DEFAULT
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);training=base/'numeric';textroot=base/'text';textroot.mkdir()
            for folder in ('evaluation/embedding','evaluation/rvq'):(training/folder).mkdir(parents=True)
            image=base/'image.png';Image.new('RGB',(4,4),'blue').save(image)
            row={'id':'fixed-val-image','split':'val','image_path':str(image),'image_sha256':digest(image),'audio_key':'source-audio'}
            save(training/'evaluation/embedding/val_rows.json',[row])
            cp=training/'best.pt';cp.write_bytes(b'ARTIFICIAL CHECKPOINT; never loaded into a model')
            metadata={'space':'musiccoca_audio','normalization':'raw','checkpoints':{'clip':{'path':str(cp),'sha256':digest(cp)}},'splits':{'val':{}}}
            rvq={'splits':{'val':{}}}
            codes=np.arange(12,dtype=np.int32)
            for kind in ('oracle','clip'):
                for folder,obj,values in (('embedding',metadata,np.full((1,768),3.,np.float32)),('rvq',rvq,codes[None])):
                    p=training/'evaluation'/folder/(kind+'.npy');array(p,values)
                    obj['splits']['val'][kind]={'array':p.name,'array_sha256':digest(p)}
            save(training/'evaluation/embedding/metrics.json',metadata);save(training/'evaluation/rvq/metrics.json',rvq)
            wave=textroot/'source.wav';sf.write(wave,np.full((3840,2),.2,np.float32),48000,subtype='FLOAT')
            references=[{'method':kind,'image_id':row['id'],'wav':wave.name,'files':{wave.name:digest(wave)}} for kind in TEXT_LABELS]
            c=read(DEFAULT);c.update(output=str(training),phase2=str(textroot),smoke_output=str(base/'smoke'),smoke_report=str(base/'report.md'))
            sealed={'config':c,'signature':'synthetic-sealed','sources':{}}
            p18={'selected':[row],'frames':500,'config':{'generation':GENERATION}}
            with patch('scripts.museva_direct_audio.verify_training',return_value=sealed),\
                 patch('scripts.museva_direct_text_phase2_pilot.verify_complete_run',return_value=(p18,references,{})),\
                 patch('projection.pilot_runtime.real_models',return_value=(SimpleNamespace(tokenize=lambda _:codes),original_api_mock(),6,{'synthetic':True})):
                generate(c,smoke=True)
            summary=read(base/'smoke/summary.json');self.assertEqual(summary['status'],'complete');self.assertEqual(summary['clip_count'],2)
            self.assertEqual(summary['perceptual_scores'],'unrated');self.assertTrue((base/'report.md').exists())
            self.assertIn('接続確認用2秒',(base/'report.md').read_text())
            self.assertEqual(len(read(base/'smoke/evaluation/blind_key.json')['clips']),8)

    def test_raw_scale_fresh_state_tail_mask_and_common_blind_gain(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for p in ('embeddings','rvq','audio','logs','evaluation'):(root/p).mkdir()
            image=root/'sample.png';Image.new('RGB',(4,4),'red').save(image)
            row={'id':'test-image','audio_key':'original-audio-sha','image_path':str(image),'image_sha256':digest(image)}
            plan={'selected':[row],'methods':['oracle','clip'],'signature':'mock','frames':2,'checkpoints':{},'generation':GENERATION,'model_sources':{}}
            raw={k:np.full((1,768),3+i,dtype=np.float32) for i,k in enumerate(plan['methods'])}
            codes={k:np.arange(12,dtype=np.int32)[None] for k in raw}
            seen=[]
            def tokenize(values):
                seen.append(values.copy());self.assertGreater(np.linalg.norm(values),10)
                return np.arange(12,dtype=np.int32)
            mrt=original_api_mock();mrt._style_model.tokenize=tokenize;mrt.tokenize_style=tokenize
            clips=generate_audio_clips(root,plan,raw,codes,SimpleNamespace(tokenize=tokenize),mrt,6)
            self.assertEqual(mrt.total_inits,2)
            self.assertEqual(clips[0]['actual_conditioning']['style_before_offset'],list(range(6))+[-1]*6)
            self.assertTrue(all(c['normalization']=='raw' and not c['mapper'] for c in clips))
            # Independent Text reference amplitude2 demonstrates one gain for all.
            text=root/'text_original.wav';sf.write(text,np.full((3840,2),2.,np.float32),48000,subtype='FLOAT')
            sources=[{'image_id':row['id'],'label':'AUDIO '+c['method'],'method':c['method'],'family':'audio','source':str(root/c['wav']),'sha256':c['files'][c['wav']]} for c in clips]
            sources.append({'image_id':row['id'],'label':'TEXT SECRET LABEL','method':'text','family':'text','source':str(text),'sha256':digest(text)})
            original={c['source']:digest(c['source']) for c in sources}
            key=package_comparison(root,[row],sources,42)
            self.assertAlmostEqual(key['gain_policy']['gain'],.475)
            blind=(root/'listening/blind/index.html').read_text()
            self.assertNotIn('SECRET',blind);self.assertNotIn('test-image',blind);self.assertNotIn('oracle',blind)
            self.assertIn('SECRET',(root/'listening/named/index.html').read_text())
            for f,sha in original.items():self.assertEqual(digest(f),sha)
            for clip in key['clips'].values():
                path=next((root/'listening/blind/assets').glob('*.wav'))
                self.assertTrue(path.exists())
            with self.assertRaises(FileExistsError):package_comparison(root,[row],sources,42)

    def test_nonfinite_output_fails_without_success_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for p in ('embeddings','rvq','audio','logs'):(root/p).mkdir()
            mrt=original_api_mock();old=mrt._jit_streaming_step
            def bad(*args):
                wave,state,extra=old(*args);wave.values.fill(np.nan);return wave,state,extra
            mrt._jit_streaming_step=bad
            plan={'selected':[{'id':'bad','audio_key':'sha'}],'methods':['oracle'],'signature':'mock','frames':2}
            codes=np.arange(12,dtype=np.int32)
            with self.assertRaisesRegex(ValueError,'Nonfinite'):
                generate_audio_clips(root,plan,{'oracle':np.ones((1,768),np.float32)},{'oracle':codes[None]},SimpleNamespace(tokenize=lambda _:codes),mrt,6)
            self.assertEqual(list((root/'audio').iterdir()),[])
            self.assertTrue((root/'logs/bad_oracle_seed0_diagnostics.json').exists())


if __name__=='__main__':unittest.main()
