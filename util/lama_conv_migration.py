import copy
from pathlib import Path

import torch
from model.restyle import ReStyleGenerator

REMOVED = ('encoder.patch_embed.proj.', 'encoder_stage_ffc_bridges.',
           'decoder.layers_up.3.upsample.', 'decoder.up_x2.', 'decoder.output.')
ADDED = ('encoder.patch_embed.', 'decoder.output.')


def _training_transition(previous, current):
    if previous != current:
        raise ValueError('Convolutional IO migration cannot change unrelated training/loss settings')
    kd=current.get('dual_ffc_kd',{})
    if kd.get('decoder_distillation')!='structure_relation' or kd.get('teacher_blocks')!=[0,1,16,17]:
        raise ValueError('Both encoder feature KD and Decoder structural KD must be retained')


def migrate_lama_conv(state, target, source_path):
    previous, current = state['generator_config'], target.generator_config
    changed = {'io_architecture', 'remove_encoder_ffc', 'encoder_stage_ffc', 'encoder_stage_ffc_dims'}
    if previous.get('io_architecture', 'patchify') != 'patchify' or not previous.get('encoder_stage_ffc'):
        raise ValueError('Source must be the preceding patchify/all-encoder-FFC student')
    if (current.get('io_architecture') != 'lama_conv' or current.get('remove_encoder_ffc',False)
            or current.get('encoder_stage_ffc', False)):
        raise ValueError('Target must enable LaMa conv IO, retain encoder bridge and remove only stage FFCs')
    if ({k:v for k,v in previous.items() if k not in changed}
            != {k:v for k,v in current.items() if k not in changed}):
        raise ValueError('Only IO architecture and encoder FFC presence may change')
    training = target._training_config()
    _training_transition(state['training_config'], training)
    if state['style_signature'] != target.style_encoder.signature or state['teacher_hash'] != target.teacher_hash:
        raise ValueError('Frozen teacher/style encoder differs from source')
    if state['style_center_bank']['caves'] != target.style_centers.caves or not torch.equal(
            state['style_center_bank']['centers'].cpu(), target.style_centers.centers.cpu()):
        raise ValueError('Frozen style center bank differs')
    if len(state['optimizers']) != 2 or len(state['schedulers']) != 2:
        raise ValueError('Full G/D optimizer and scheduler state is required')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        old = ReStyleGenerator(**previous)
        old.load_state_dict(state['G'], strict=True)
        old_names = [name for name, _ in old.named_parameters()]
        del old
    old_G, new_G = state['G'], target.net_G.state_dict()
    shared = set(old_G) & set(new_G)
    removed, added = set(old_G)-set(new_G), set(new_G)-set(old_G)
    if any(not name.startswith(REMOVED) for name in removed) or any(not name.startswith(ADDED) for name in added):
        raise ValueError('Unexpected state changes outside the convolutional IO and removed encoder FFCs')
    for name in shared:
        if old_G[name].shape != new_G[name].shape:
            raise ValueError('Shared state shape changed: '+name)
        new_G[name] = old_G[name]
    groups = state['optimizers'][0]['param_groups']
    if [g.get('name') for g in groups] != ['student', 'encoder_kd_adapters'] or len(groups[0]['params']) != len(old_names):
        raise ValueError('Cannot map source student/encoder-adapter optimizer groups')
    target_kd=target.frequency_module.state_dict()
    if target_kd.keys()!=state['frequency_module'].keys() or any(
            target_kd[name].shape!=value.shape for name,value in state['frequency_module'].items()):
        raise ValueError('Encoder KD adapters changed')
    if any(not name.startswith('encoder_adapters.') for name in target_kd):
        raise ValueError('Source contains unexpected trainable KD state')
    if len(list(target.frequency_module.parameters()))!=len(groups[1]['params']):
        raise ValueError('Encoder KD adapter optimizer mapping changed')
    all_ids = [identifier for group in groups for identifier in group['params']]
    if len(all_ids) != len(set(all_ids)) or not set(state['optimizers'][0]['state']).issubset(all_ids):
        raise ValueError('Source optimizer contains duplicate or orphaned parameter ids')
    old_ids = dict(zip(old_names, groups[0]['params']))
    new_names = [name for name, _ in target.net_G.named_parameters()]
    next_id = max(all_ids, default=-1)+1
    new_ids, kept_states = [], {}
    for name in new_names:
        if name in old_ids:
            identifier = old_ids[name]
            if identifier in state['optimizers'][0]['state']:
                kept_states[identifier] = state['optimizers'][0]['state'][identifier]
        else:
            identifier = next_id; next_id += 1
        new_ids.append(identifier)
    student_group = dict(groups[0], params=new_ids)
    if 'param_names' in student_group:student_group['param_names'] = new_names
    for identifier in groups[1]['params']:
        if identifier in state['optimizers'][0]['state']:
            kept_states[identifier]=state['optimizers'][0]['state'][identifier]
    optimizer = dict(state['optimizers'][0], state=kept_states, param_groups=[student_group,groups[1]])
    info = copy.deepcopy(state.get('initialization_info') or {})
    info['architecture_changes'] = list(info.get('architecture_changes', []))+[dict(
        action='whole_image_lama_conv_io_keep_bottleneck_ffc_native_decoder', source=str(Path(source_path).resolve()),
        step=state['global_step'], previous=copy.deepcopy(previous), current=copy.deepcopy(current),
        stem_initialization=getattr(target, 'stem_initialization', None),
        decoder_initialization=getattr(target, 'decoder_initialization', None),
        shared_state_keys=len(shared), removed_state_keys=sorted(removed), new_state_keys=sorted(added),
        retained_adam_states=len(kept_states), new_adam_states=0,
        removed_optimizer_groups=[],retained_encoder_ffcs=2,retained_decoder_ffcs=2)]
    return dict(state, generator_config=copy.deepcopy(current), G=new_G,
                optimizers=[optimizer, state['optimizers'][1]],initialization_info=info)
