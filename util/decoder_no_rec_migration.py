def migrate_decoder_no_rec(state, controller, checkpoint):
    target=controller._training_config()
    previous=state['training_config']
    frozen=previous.get('frozen_encoder_decoder',{})
    if previous.get('lambda_rec',0)<=0 or frozen.get('encoder') is not True or frozen.get('decoder') is not True:
        raise ValueError('Source must have positive reconstruction loss and frozen encoder/decoder')
    if target.get('lambda_rec')!=0 or not controller.net_G.decoder_trainable:
        raise ValueError('Target requires zero reconstruction and a trainable decoder')
    expected=dict(previous,lambda_rec=0.,frozen_encoder_decoder=dict(frozen,
        version=2,decoder=False,mode='encoder_eval_decoder_train',
        trainable_generator=list(frozen['trainable_generator'])+['decoder']))
    if target!=expected or controller.generator_config!=state['generator_config']:
        raise ValueError('Only decoder trainability and removal of reconstruction may change')
    names={id(p):'G.'+name for name,p in controller.net_G.named_parameters()}
    if controller.frequency_module is not None:
        names.update({id(p):'KD.'+name for name,p in controller.frequency_module.named_parameters()})
    source=state['optimizers'][0]
    destination=controller.optimizer_G.state_dict()
    if len(source['param_groups'])!=len(destination['param_groups']):
        raise ValueError('Unexpected optimizer group count change')
    updated_groups=[];updated_state={};new_decoder_ids=[];transferred=0
    for live,old,new in zip(controller.optimizer_G.param_groups,source['param_groups'],destination['param_groups']):
        if old.get('name')!=new.get('name'):
            raise ValueError('Optimizer group identities differ')
        target_names=[names[id(p)] for p in live['params']]
        old_names=[name for name in target_names if not name.startswith('G.decoder.')]
        if len(old_names)!=len(old['params']):
            raise ValueError('Cannot map shared optimizer states to their original parameter names')
        new_ids=dict(zip(target_names,new['params']))
        live_parameters=dict(zip(target_names,live['params']))
        for name,old_id in zip(old_names,old['params']):
            if old_id not in source['state']:continue
            moments=source['state'][old_id]
            for key in ('exp_avg','exp_avg_sq'):
                if key in moments and moments[key].shape!=live_parameters[name].shape:
                    raise ValueError('Optimizer tensor shape mismatch for '+name)
            updated_state[new_ids[name]]=moments;transferred+=1
        new_decoder_ids.extend(new_ids[name] for name in target_names if name.startswith('G.decoder.'))
        updated_groups.append(dict(old,params=new['params']))
    if set(source['state'])-{i for group in source['param_groups'] for i in group['params']}:
        raise ValueError('Source contains orphan optimizer states')
    if transferred!=len(source['state']) or not new_decoder_ids or any(i in updated_state for i in new_decoder_ids):
        raise ValueError('Shared optimizer states were lost or decoder moments were inherited')
    migrated=dict(state,training_config=target,
        optimizers=[dict(source,state=updated_state,param_groups=updated_groups),state['optimizers'][1]])
    info=dict(state.get('initialization_info') or {})
    info['objective_trainability_changes']=list(info.get('objective_trainability_changes',[]))+[dict(
        action='remove_pixel_reconstruction_unfreeze_complete_decoder',source=str(checkpoint),
        step=state['global_step'],completed_epochs=state['epoch'],sample_offset=state['sample_offset'],
        transferred_shared_Adam_states=transferred,new_decoder_parameter_tensors=len(new_decoder_ids),
        decoder_moments_initially_empty=True,
        preserved=['all G/D/KD weights','all shared G/D/KD optimizer moments',
                   'optimizer groups and current learning rates','schedulers','epoch/cursor/step',
                   'per-rank RNG','CGI/SI and FFC skips','style centers and mask filtering'])]
    migrated['initialization_info']=info
    for key in ('G','D','frequency_module','schedulers','rng','epoch','sample_offset','global_step','distributed'):
        if key in state:assert migrated[key] is state[key],key
    return migrated
