import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from model.cave_centers import CaveStyleCenters
from model.restyle import ReStyleGenerator
from model.style_reference import FrozenStyleEncoder
from util.checkpoint import load_bundle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default=str(Path(__file__).resolve().parents[1]/'checkpoints/epoch_040_training.pth'))
    p.add_argument('--image',required=True)
    p.add_argument('--mask',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--weights',default=str(Path(__file__).resolve().parents[1]/'external/weights'))
    p.add_argument('--bank',type=Path)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--tile-batch-size',type=int,default=2)
    p.add_argument('--save-g',action='store_true',help='Also save full generator prediction g.png and explicit composite out.png')
    a=p.parse_args();torch.set_num_threads(4)
    output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    if a.tile_batch_size < 1:raise ValueError('Invalid tile batch size')
    state=load_bundle(a.checkpoint,mmap=True)
    paper=state.get('architecture')=='restyledh-paper-v1'
    removed_si=state['generator_config'].get('remove_si',False)
    if not paper and state['generator_config'].get('style_mode') not in ('cave_center_global','none'):
        raise ValueError('Expected a cave-center/global SI checkpoint')
    if paper:
        from model.paper import PaperGenerator
        model=PaperGenerator(**state['generator_config']).to(a.device)
    else:
        model=ReStyleGenerator(**state['generator_config'],activation_checkpointing=False,
                               tile_batch_size=a.tile_batch_size).to(a.device)
    model.load_state_dict(state['G'],strict=True);model.requires_grad_(False).eval()
    if removed_si:
        encoder=bank=None;temperature=None
    else:
        if paper:
            from model.paper_style import PaperStyleEncoder
            encoder=PaperStyleEncoder(a.weights).to(a.device)
        elif state['style_signature']['encoder']=='ade20k-resnet50dilated':
            from model.legacy_style import ADEStyleEncoder
            encoder=ADEStyleEncoder(a.weights).to(a.device)
        else:
            encoder=FrozenStyleEncoder(a.weights).to(a.device)
        if encoder.signature!=state['style_signature']:raise ValueError('Wrong style encoder')
        bank=CaveStyleCenters(a.bank or state['style_center_bank'],encoder.signature).to(a.device)
        if paper and bank.metadata.get('prototype_type')!='spherical':
            raise ValueError('Paper models require spherical prototypes')
        temperature=state['training_config']['cave_center_style']['temperature']
        if bank.aggregation_divisor!=state['training_config']['cave_center_style'].get('aggregation_divisor',1.):
            raise ValueError('Checkpoint center aggregation settings differ')
    with Image.open(a.image) as image:original=np.array(image.convert('RGB'))
    h,w=original.shape[:2]
    with Image.open(a.mask) as source:
        hole=np.asarray(source.convert('RGB').resize((w,h),Image.Resampling.NEAREST)).any(axis=2)
    pad_h,pad_w=-h%256,-w%256
    padded=np.pad(original,((0,pad_h),(0,pad_w),(0,0)),mode='reflect')
    mask=np.pad(hole,((0,pad_h),(0,pad_w)),mode='reflect')
    rgb=torch.from_numpy(padded.copy()).permute(2,0,1)[None].float().div_(255).to(a.device)
    valid=torch.from_numpy((~mask).astype(np.float32))[None,None].expand(-1,3,-1,-1).contiguous().to(a.device)
    masked=(rgb*2-1)*valid
    with torch.inference_mode():
        if removed_si:
            style=weights=None
        else:
            style,weights=bank(encoder.global_features(masked),temperature)
        prediction,_=model(masked,valid,style)
    if not torch.isfinite(prediction).all():raise FloatingPointError('Nonfinite prediction')
    prediction=((prediction[0,:,:h,:w]+1)/2).clamp(0,1).permute(1,2,0).cpu().numpy()
    generated=(prediction*255).round().astype(np.uint8)
    result=original.copy();result[hole]=generated[hole]
    assert np.array_equal(result[~hole],original[~hole])
    output.mkdir(parents=True,exist_ok=False)
    Image.fromarray(result).save(output/'result.png')
    if a.save_g:
        Image.fromarray(generated).save(output/'g.png')
        Image.fromarray(result).save(output/'out.png')
    Image.fromarray(hole.astype(np.uint8)*255).save(output/'mask.png')
    info=dict(checkpoint=a.checkpoint,epoch=state['epoch'],global_step=state['global_step'],
        checkpoint_epoch=state['epoch']+int(state['sample_offset']>0),sample_offset=state['sample_offset'],
        input_image=a.image,input_mask=a.mask,
        original_size_wh=[w,h],padded_size_wh=[w+pad_w,h+pad_h],
        architecture=state.get('architecture','legacy'),style_signature=state['style_signature'],
        teacher_loaded=False,style_bank_from_checkpoint=bank is not None and not a.bank,si_removed=removed_si,
        external_bank=str(a.bank) if a.bank else None,
        centers_per_cave=bank.clusters_per_cave if bank is not None else 0,total_centers=len(bank.center_names) if bank is not None else 0,
        center_aggregation_divisor=bank.aggregation_divisor if bank is not None else None,
        full_generator_output_saved=a.save_g,full_generator_output='g.png' if a.save_g else None,
        composited_output='out.png' if a.save_g else 'result.png',
        known_pixels_preserved_in_out=True,output_size_wh=[w,h],
        cgi_grid=list(model.cgi.last_grid),
        cgi_neighbors=getattr(model.cgi,'last_neighbor_counts',None),
        center_weights={name:float(value) for name,value in zip(bank.center_names,weights[0])} if bank is not None else {},
        cave_weights={name:float(value) for name,value in zip(bank.caves,bank.cave_weights(weights)[0])} if bank is not None else {})
    (output/'inference.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2),flush=True)


if __name__=='__main__':main()
