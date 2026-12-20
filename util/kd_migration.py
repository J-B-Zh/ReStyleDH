def validate_encoder_only_kd(previous,current):
    if previous.get('version')!=2 or previous.get('decoder_distillation')!='feature':
        raise ValueError('Encoder-only migration requires the previous direct-feature KD objective')
    if current.get('version')!=3 or current.get('decoder_distillation')!='none' or current.get('lambda_dec_feature')!=0:
        raise ValueError('Target must disable decoder KD')
    changed={'version','decoder_distillation','teacher_blocks','teacher_signature','lambda_dec_feature'}
    if {k:v for k,v in previous.items() if k not in changed}!={k:v for k,v in current.items() if k not in changed}:
        raise ValueError('Encoder distillation settings changed during decoder removal')
    if previous['teacher_blocks']!=[0,1,16,17] or current['teacher_blocks']!=[0,1]:
        raise ValueError('Unexpected teacher FFC selection')
    old_teacher=previous['teacher_signature'];new_teacher=current['teacher_signature']
    expected=dict(old_teacher,ffc_indices=old_teacher['ffc_indices'][:2])
    if new_teacher!=expected:raise ValueError('Teacher checkpoint/encoder layers changed')


def encoder_only_resume_state(state,current_config,checkpoint):
    previous=state['training_config']
    if {k:v for k,v in previous.items() if k!='dual_ffc_kd'}!={k:v for k,v in current_config.items() if k!='dual_ffc_kd'}:
        raise ValueError('Only decoder KD may change during this resume migration')
    validate_encoder_only_kd(previous['dual_ffc_kd'],current_config['dual_ffc_kd'])
    auxiliary=state['frequency_module']
    if any(not key.startswith(('encoder_adapters.','decoder_adapters.')) for key in auxiliary):
        raise ValueError('Unexpected distillation module state')
    optimizer=state['optimizers'][0]
    if [group.get('name') for group in optimizer['param_groups']]!=['student','encoder_kd_adapters','decoder_kd_adapters']:
        raise ValueError('Cannot identify optimizer groups safely')
    retained=optimizer['param_groups'][:2]
    identifiers={identifier for group in retained for identifier in group['params']}
    migrated=dict(state)
    migrated['frequency_module']={k:v for k,v in auxiliary.items() if k.startswith('encoder_adapters.')}
    migrated['optimizers']=[dict(state={k:v for k,v in optimizer['state'].items() if k in identifiers},
                                  param_groups=retained),state['optimizers'][1]]
    scheduler=dict(state['schedulers'][0])
    for key in ('base_lrs','_last_lr'):
        if key in scheduler:scheduler[key]=scheduler[key][:2]
    migrated['schedulers']=[scheduler,state['schedulers'][1]]
    migrated['training_config']=current_config
    info=dict(state.get('initialization_info') or {})
    info['objective_changes']=list(info.get('objective_changes',[]))+[dict(
        action='remove_decoder_ffc_distillation',source=str(checkpoint),step=state['global_step'],
        removed=['decoder feature loss','decoder alignment heads','decoder adapter optimizer state'],
        preserved=['G including decoder FFCs','D','encoder alignment heads','G/D shared optimizer states',
                   'schedulers','epoch/cursor','per-rank RNG','four-centers-per-cave bank'])]
    migrated['initialization_info']=info
    return migrated
