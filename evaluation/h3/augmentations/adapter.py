import functools
import hashlib
import importlib.util
import inspect
import io
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageFont
from evaluation.h3.common import absolute, digest, identity

ALIASES = {'gaussian_noise': 'add_gaussian_noise', 'salt_pepper': 'add_salt_pepper_noise',
           'brightness': 'adjust_brightness', 'brightness_up': 'adjust_brightness',
           'contrast': 'adjust_contrast', 'contrast_up': 'adjust_contrast',
           'saturation': 'adjust_saturation', 'saturation_up': 'adjust_saturation',
           'gamma': 'adjust_gamma', 'gamma_up': 'adjust_gamma',
           'flip_h': 'flip_horizontal', 'flip_v': 'flip_vertical', 'grayscale': 'grayscale_with_color_hint'}
PAPER_OVERRIDES = {'elastic_transform': {1: 30, 3: 80, 5: 180}, 'upsample': {5: 6.0}}


@functools.lru_cache(maxsize=4)
def upstream(directory):
    path = Path(directory) / 'code/aug.py'
    spec = importlib.util.spec_from_file_location('h3_pinned_vlm_augmentations', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if len(module.SEVERITY_PARAMS) != 42 or len(module.BINARY_AUGMENTATIONS) != 7:
        raise ValueError('Expected upstream 42 severity-based and 7 binary transforms')
    return module


def derived_seed(global_seed, image_id, name, severity):
    return int(identity([global_seed, image_id, name, severity])[:16], 16) % 2**32


def conditions(c, group='all', names=None, severities=None, include_clean=True):
    u = upstream(str(absolute(c['upstream'])))
    selected = names or (list(u.SEVERITY_PARAMS) + sorted(u.BINARY_AUGMENTATIONS) if group == 'all'
                         else c['primary'] if group == 'primary' else c['auxiliary'] if group == 'auxiliary'
                         else c['primary'] + c['auxiliary'] if group == 'adopted' else [])
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Invalid/duplicate augmentation selection')
    result = [('clean', 0)] if include_clean else []
    for name in selected:
        if name not in u.SEVERITY_PARAMS and name not in u.BINARY_AUGMENTATIONS:
            raise ValueError('Unknown augmentation: ' + name)
        result += [(name, 0)] if name in u.BINARY_AUGMENTATIONS else [(name, s) for s in (severities or c['severities'])]
    if any(s not in (0, 1, 3, 5) for _, s in result):
        raise ValueError('Use severities 1,3,5 (binary/clean use 0)')
    return result


def canonical(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def png_bytes(image):
    output = io.BytesIO()
    image.save(output, format='PNG', compress_level=6, optimize=False)
    return output.getvalue()


def parameters(c, name, severity, seed, size):
    if name == 'clean': return {}, None
    u = upstream(str(absolute(c['upstream'])))
    fn = getattr(u, ALIASES.get(name, name))
    params = {k: v.default for k, v in inspect.signature(fn).parameters.items()
              if k != 'img' and v.default is not inspect.Parameter.empty}
    if name in u.SEVERITY_PARAMS:
        if severity not in (1, 3, 5): raise ValueError('Severity must be 1,3,5')
        value = PAPER_OVERRIDES.get(name, {}).get(severity, u.get_severity_param(name, severity))
        key = u.PARAM_NAMES[name]
        if name == 'color_jitter':
            params.update(brightness=value, contrast=value, saturation=value)
        else:
            params[key] = value
    if 'seed' in inspect.signature(fn).parameters: params['seed'] = seed
    if name in ('text_overlay', 'watermark'):
        # Upstream's first font lookup must succeed: no platform fallback.
        if c['font'] != '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf' or not Path(c['font']).is_file():
            raise ValueError('Pinned upstream DejaVu font required')
    return params, fn


def transform(c, path, image_id, name, severity):
    im = canonical(path)
    seed = derived_seed(c['seed'], image_id, name, severity)
    params, fn = parameters(c, name, severity, seed, im.size)
    result = im.copy() if fn is None else fn(im.copy(), **params)
    meta = {'augmentation': name, 'severity': severity, 'seed': seed, 'parameters': params,
            'source_size': list(im.size), 'output_size': list(result.size),
            'canonicalization': 'EXIF transpose then RGB conversion (alpha discarded); no common resize',
            'storage': 'PNG compress_level6 optimizeFalse; no metadata',
            'parameter_source': c['parameter_source']}
    if name in ('text_overlay', 'watermark'):
        font = ImageFont.truetype(c['font'], params['font_size'])
        meta['font'] = {'path': c['font'], 'sha256': digest(c['font'])}
        if name == 'text_overlay':
            bbox = font.getbbox(params['text'])
            rng = random.Random(seed)
            meta['realized_position_xy'] = [rng.randint(0, max(0, im.width-(bbox[2]-bbox[0]))),
                                            rng.randint(0, max(0, im.height-(bbox[3]-bbox[1])))]
    if name == 'color_jitter':
        rng = random.Random(seed); order = ['brightness', 'contrast', 'saturation']; rng.shuffle(order)
        meta['realized_operations'] = [[k, rng.uniform(max(0, 1-params[k]), 1+params[k])] for k in order]
    data = png_bytes(result)
    return data, meta | {'pixel_sha256': hashlib.sha256(np.asarray(result.convert('RGB')).tobytes()).hexdigest()}
