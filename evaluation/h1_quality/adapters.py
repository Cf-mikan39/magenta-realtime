"""Adapters for pinned official implementations, offline/local weights only."""
import sys
import numpy as np
from .common import absolute


class MuQEvaluator:
    def __init__(self, spec, device):
        import torch
        from omegaconf import OmegaConf
        sys.path.insert(0,str(absolute(spec['source_directory'])))
        from src.model import MusicQualityModel
        cfg = OmegaConf.merge(OmegaConf.load(absolute(spec['base_config'])),
                              OmegaConf.load(absolute(spec['model_config'])))
        if (cfg.model.tuning_mode != 'frozen' or cfg.loss.type != 'mse' or
            cfg.model.pooling != 'attention' or cfg.training.gradient_checkpointing):
            raise ValueError('Expected MuQ-Eval A1 frozen attention/MLP/MSE')
        cfg.model.encoder_id = str(absolute(spec['encoder_directory']))
        self.model = MusicQualityModel(cfg)
        # Official A1 checkpoint also serializes its OmegaConf training config.
        # It is the pinned official file, SHA-verified before model loading.
        checkpoint = torch.load(absolute(spec['checkpoint']),map_location='cpu',weights_only=False)
        self.model.load_state_dict(checkpoint['model_state'],strict=True)
        if self.model.head_names != ['MI','TA']:
            raise ValueError('Unexpected MuQ-Eval heads')
        self.model.to(device).float().eval().requires_grad_(False)
        self.torch, self.device = torch, device
        self.use_amp = device.startswith('cuda') and cfg.training.mixed_precision == 'bf16'

    def predict(self, prepared):
        # Every source contributes two exact, already-resampled 10s windows.
        if any(len(item)!=2 or any(len(w)!=240000 for w in item) for item in prepared):
            raise ValueError('MuQ requires two explicit 240000-sample windows')
        wave = self.torch.from_numpy(np.stack([w for item in prepared for w in item])).to(self.device)
        with self.torch.inference_mode(), self.torch.autocast(
                device_type='cuda',dtype=self.torch.bfloat16,enabled=self.use_amp):
            self.model(wave)
            scores = {k:v.detach().cpu().float().numpy().reshape(len(prepared),2)
                      for k,v in self.model._last_expected_scores.items()}
        result=[]
        for index in range(len(prepared)):
            item={}
            for name, values in scores.items():
                a,b = map(float,values[index])
                item[name+'_window1'],item[name+'_window2'] = a,b
                item[name]=(a+b)/2
            item['MI_second_minus_first']=item['MI_window2']-item['MI_window1']
            result.append(item)
        return result


class AudioboxEvaluator:
    def __init__(self, spec, device):
        import torch
        from audiobox_aesthetics.infer import AesPredictor, AXES_NAME
        from audiobox_aesthetics.model.aes import AesMultiOutput, Normalize
        directory = str(absolute(spec['model_directory']))

        class LocalPredictor(AesPredictor):
            def setup_model(instance):
                instance.device=torch.device(device)
                instance.model=AesMultiOutput.from_pretrained(directory,local_files_only=True)
                instance.model.to(instance.device).eval().requires_grad_(False)
                instance.target_transform={axis:Normalize(**instance.model.target_transform[axis])
                                           for axis in AXES_NAME}

        self.predictor=LocalPredictor(checkpoint_pth=None)
        if self.predictor.model.wavlm_model.cfg.normalize:
            raise ValueError('Unexpected per-waveform normalization in Audiobox')
        self.torch=torch

    def predict(self, prepared):
        if any(len(item)!=1 or len(item[0])!=320000 for item in prepared):
            raise ValueError('Audiobox requires exactly 20s at 16kHz')
        batch=[{'path':self.torch.from_numpy(item[0]).unsqueeze(0),'sample_rate':16000}
               for item in prepared]
        # Original forward: resample(same SR => identity), 10s hop/window,
        # valid-sample masks, duration-weighted mean, inverse score transform.
        return self.predictor.forward(batch)


def load_model(backend, spec, device):
    return (MuQEvaluator if backend == 'muq' else AudioboxEvaluator)(spec,device)
