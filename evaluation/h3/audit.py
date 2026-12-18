"""Native Validation image transform audit; no Test images or neural models."""
import hashlib
import shutil
from pathlib import Path
from PIL import Image, ImageDraw
from .common import *
from .augmentations.adapter import transform, conditions, upstream
from .images import generate, gallery


def augmentation_audit(c):
    r=h1(c); row=r['dataset']['sets']['pilot'][0]
    root=absolute(c['output'])/'augmentation_audit'
    records=generate(c,[row],conditions(c,'all'),root)
    checks=[]
    stochastic={'gaussian_noise','shot_noise','speckle_noise','salt_pepper','glass_blur','fog','frost','snow','rain',
                'spatter','elastic_transform','perspective_transform','color_jitter','random_occlusion','grid_mask','text_overlay'}
    for rec in records:
        name,severity=rec['augmentation'],rec['severity']
        data,_=transform(c,row['image_path'],row['id'],name,severity)
        if hashlib.sha256(data).hexdigest()!=rec['image_sha256']:
            raise ValueError('Byte reproducibility failed: '+name)
        diff=None
        tested=[]
        if name in stochastic:
            # Perspective samples one of only four directions; different seeds
            # can legitimately select the same direction/output.
            for offset in range(1,17):
                other,_=transform(c|{'seed':c['seed']+offset},row['image_path'],row['id'],name,severity)
                diff=hashlib.sha256(other).hexdigest()!=rec['image_sha256']
                tested.append({'global_seed':c['seed']+offset,'output_changed':diff})
                if diff: break
            if not diff: raise ValueError('No observed seeded variation on Validation: '+name)
        with Image.open(rec['path']) as im:
            im.load()
            if list(im.size)!=rec['metadata']['output_size'] or im.mode!='RGB': raise ValueError('Invalid generated image')
        checks.append({'augmentation':name,'severity':severity,'same_seed_sha_equal':True,'other_seed_changes_image':diff,'other_seed_trials':tested})
    u=upstream(str(absolute(c['upstream'])))
    table=[]
    for name in u.SEVERITY_PARAMS:
        code=[u.get_severity_param(name,s) for s in [1,3,5]]
        from .augmentations.adapter import PAPER_OVERRIDES
        paper=[PAPER_OVERRIDES.get(name,{}).get(s,v) for s,v in zip([1,3,5],code)]
        table.append({'augmentation':name,'code_low_mid_high':code,'adopted_paper_low_mid_high':paper,'different':code!=paper})
    result={'status':'complete','source_image':row,'image_conditions':len(records),'corrupted_conditions':len(records)-1,
            'augmentation_types':49,'checks':checks,'parameter_comparison':table,
            'upstream_commit':c['upstream_commit'],'upstream_files':{n:digest(absolute(c['upstream'])/n) for n in ['README.md','code/aug.py','code/demo_aug.py']},
            'repairs':['Call real signatures instead of inconsistent demo lambdas (shear, affine, color_jitter, random_occlusion)',
                       'Pass explicit derived seed to stochastic functions',
                       'Use Table29 alpha30/80/180 for elastic; code10/50/120',
                       'Use Table29 upsample high6; code5',
                       'Pin Linux DejaVuSans font; no platform fallback'],
            'upstream_license':'No LICENSE file found in pinned upstream checkout; preserve attribution; no license inferred',
            'semantics':['upsample enlarges then center-crops, not resolution-only',
                         'rotate expands canvas, affine retains canvas and default scale=(1,1)',
                         'grayscale preserves 10% color by upstream default',
                         'watermark seed parameter unused upstream; deterministic tiled text',
                         'motion blur angle0 degrees; downsample bilinear down and up'],
            'model_inference':False,'test_images_decoded':0,'versions':versions()}
    for file,name in [('/tmp/h3-saxena26b.pdf','saxena26b.pdf'),('/tmp/h3-saxena26b.txt','saxena26b.txt')]:
        if Path(file).exists():
            target=root/name
            if target.exists() and digest(target)!=digest(file): raise ValueError('Paper snapshot changed')
            if not target.exists(): shutil.copyfile(file,target)
            result.setdefault('paper_files',{})[name]=digest(target)
    publish(root/'audit.json',result)
    gallery(records,root/'index.html')
    cell_w,cell_h=256,205
    sheet=Image.new('RGB',(cell_w*4,cell_h*7),'white'); draw=ImageDraw.Draw(sheet)
    by={(v['augmentation'],v['severity']):v for v in records}
    for y,name in enumerate(c['primary']):
        for x,(aug,severity) in enumerate([('clean',0)]+[(name,s) for s in [1,3,5]]):
            with Image.open(by[aug,severity]['path']) as im:
                im.thumbnail((cell_w,cell_h-30)); sheet.paste(im,(x*cell_w,y*cell_h+30))
            draw.text((x*cell_w+3,y*cell_h+5),aug+' / '+str(severity),fill='black')
    sheet.save(root/'primary_contact_sheet.png')
    return result
