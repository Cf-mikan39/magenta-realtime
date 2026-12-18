"""Lazy model adapters. Constructed ONLY by explicit user evaluation workers.

No hub URL loads, no checkpoint patch-in-place, no automatic fallback models.
All paths and assets are verified by pipeline before construction.
"""
import importlib
import sys
from pathlib import Path
import numpy as np
from evaluation.h1.common import absolute, read
from .numerics import finite, unit, softmax


def predict_mean(model, x, dimension):
    patches = finite(model(x))
    if patches.ndim != 2 or patches.shape[1] != dimension:
        raise ValueError('Unexpected Essentia patch output shape')
    return patches, patches.mean(axis=0)


class EssentiaTags:
    def __init__(self, spec, device):
        from essentia.standard import TensorflowPredictEffnetDiscogs, TensorflowPredict2D
        self.embed = TensorflowPredictEffnetDiscogs(graphFilename=str(absolute(spec['assets']['effnet']['path'])), output='PartitionedCall:1')
        self.heads = {name: TensorflowPredict2D(graphFilename=str(absolute(spec['assets'][name]['path'])),
                     input='model/Placeholder', output='model/Sigmoid') for name in ('genre', 'instrument', 'mood')}
        self.classes = {name: read(absolute(spec['metadata'][name]))['classes'] for name in self.heads}

    def __call__(self, wave, texts):
        features = np.asarray(self.embed(wave))
        result = {}
        for name, head in self.heads.items():
            patches, mean = predict_mean(head, features, len(self.classes[name]))
            result[name + '_patch_scores'] = patches
            result[name + '_scores'] = mean
        return result


class EssentiaVA:
    def __init__(self, spec, device):
        from essentia.standard import TensorflowPredictMusiCNN, TensorflowPredict2D
        self.embed = TensorflowPredictMusiCNN(graphFilename=str(absolute(spec['assets']['musicnn']['path'])), output='model/dense/BiasAdd')
        self.head = TensorflowPredict2D(graphFilename=str(absolute(spec['assets']['va']['path'])), input='model/Placeholder', output='model/Identity')

    def __call__(self, wave, texts):
        patches, mean = predict_mean(self.head, np.asarray(self.embed(wave)), 2)
        return {'va_patch_predictions': patches, 'va': mean}


class VGGish:
    def __init__(self, spec, device):
        import torch
        # FADtk defaults: postprocess=False, remove final activation.
        self.torch = torch
        self.model = torch.hub.load(str(absolute(spec['source_directory'])), 'vggish', source='local',
                                    pretrained=False, postprocess=False, device=device)
        self.model.load_state_dict(torch.load(absolute(spec['assets']['checkpoint']['path']), map_location='cpu'), strict=True)
        self.model.embeddings = torch.nn.Sequential(*list(self.model.embeddings.children())[:-1])
        self.model.eval().to(device)

    def __call__(self, wave, texts):
        with self.torch.no_grad():
            features = self.model(wave, 16000).detach().cpu().numpy()
        return {'fad_vggish_features': finite(features)}


class CLAPMusic:
    def __init__(self, spec, device):
        import torch
        from transformers import RobertaModel, RobertaConfig, RobertaTokenizer, BertTokenizer, BartTokenizer
        from unittest.mock import patch
        from contextlib import ExitStack
        self.torch, self.device = torch, device
        local = str(absolute(spec['tokenizer_directory']))
        tokenizers = [(RobertaTokenizer, local)] + [(kind, str(absolute(spec['auxiliary_tokenizers'][name]['directory'])))
                     for name, kind in [('bert', BertTokenizer), ('bart', BartTokenizer)]]
        loaders = [(kind, kind.from_pretrained, directory) for kind, directory in tokenizers]
        def local_loader(original, directory):
            return lambda *a, **k: original(directory, local_files_only=True)
        # The full CLAP checkpoint includes the text tower. Construct it from
        # LOCAL config without downloading redundant RoBERTa initialization.
        with ExitStack() as context:
            for kind, original, directory in loaders:
                context.enter_context(patch.object(kind, 'from_pretrained', side_effect=local_loader(original, directory)))
            context.enter_context(patch.object(RobertaModel, 'from_pretrained', side_effect=lambda *a, **k: RobertaModel(RobertaConfig.from_pretrained(local, local_files_only=True))))
            import laion_clap
            self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-base', device=device)
        self.model.load_ckpt(ckpt=str(absolute(spec['assets']['checkpoint']['path'])), verbose=False)
        self.model.model.eval().to(device)

    def __call__(self, wave, texts):
        torch = self.torch
        # Exact FADtk CLAP-Music frontend: int16 roundtrip once, 10s
        # windows with 1s hop, zero-pad tail. Input clipping was forbidden
        # BEFORE this conversion by the shared range guard.
        quantized = ((wave * 32767).astype(np.int16) / 32767.).astype(np.float32)
        features = []
        for start in range(0, len(quantized), 48000):
            chunk = quantized[start:start + 480000]
            chunk = np.pad(chunk, (0, 480000 - len(chunk)))
            with torch.no_grad():
                output = self.model.get_audio_embedding_from_data(torch.as_tensor(chunk[None], device=self.device), use_tensor=True)
            features.append(output.detach().cpu().numpy()[0])
        patches = finite(features)
        result = {'fad_clap_features': patches, 'clap_audio_embedding': unit(unit(patches).mean(axis=0))}
        for field, text in texts.items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Missing common reference text: ' + field)
            with torch.no_grad():
                emb = self.model.get_text_embedding([text], use_tensor=True)
            result['clap_text_' + field] = unit(emb.detach().cpu().numpy()[0])
        return result


class PaSST:
    def __init__(self, spec, device):
        import torch
        from hear21passt.models.passt import get_model
        from hear21passt.models.preprocess import AugmentMelSTFT
        from hear21passt.wrapper import PasstBasicWrapper
        self.torch, self.device = torch, device
        mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320, n_fft=1024,
                            freqm=48, timem=192, htk=False, fmin=0., fmax=None, norm=1,
                            fmin_aug_range=10, fmax_aug_range=2000)
        net = get_model(arch='passt_s_swa_p16_128_ap476', pretrained=False)
        state = torch.load(absolute(spec['assets']['checkpoint']['path']), map_location='cpu')
        net.load_state_dict(state, strict=True)
        self.model = PasstBasicWrapper(mel=mel, net=net, mode='logits').eval().to(device)

    def __call__(self, wave, texts):
        from functools import partial
        from unittest.mock import patch
        torch = self.torch
        logits = []
        # PaSST's legacy STFT requires return_complex=False, as in AudioCraft.
        with torch.no_grad(), patch.object(torch, 'stft', partial(torch.stft, return_complex=False)):
            for start in range(0, len(wave), 320000):
                segment = wave[start:start + 320000]
                if len(segment) <= 4800:
                    continue
                output = self.model(torch.as_tensor(segment[None], device=self.device))
                logits.append(output.detach().cpu().numpy()[0])
        logits = finite(logits)
        if logits.ndim != 2 or logits.shape[1] != 527:
            raise ValueError('Expected 527 AudioSet PaSST logits')
        return {'passt_logits': logits, 'passt_segment_probs': softmax(logits),
                'passt_probs': softmax(logits).mean(axis=0)}


def create(name, spec, device):
    return {'vggish': VGGish, 'essentia_tags': EssentiaTags, 'essentia_va': EssentiaVA,
            'clap_music': CLAPMusic, 'passt': PaSST}[name](spec, device)
