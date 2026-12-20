import json
import hashlib
import os
import signal
import sys
from datetime import timedelta
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from dataloader.data_loader import CreateDataset
from model import create_model
from options.train_options import TrainOptions
from train import dataset_fingerprint
from util.checkpoint import seed_everything, random_state
from util.distributed_training import prepare_joint_trainables, set_ddp_train_mode, ShardedEpochSampler, WeightedDataset
from util.visualizer import Visualizer


def reduced_metrics(values, valid, count, device):
    result = {}
    for key in sorted(values):
        op = dist.ReduceOp.SUM
        value = float(values[key])*valid
        if key == 'selection_min':
            value = float(values[key]) if valid else float('inf');op=dist.ReduceOp.MIN
        elif key in ('selection_max','collapse_extreme'):
            value = float(values[key]) if valid else float('-inf');op=dist.ReduceOp.MAX
        tensor=torch.tensor(value,device=device,dtype=torch.float64)
        dist.all_reduce(tensor,op=op)
        result[key]=tensor.item()/(count if op==dist.ReduceOp.SUM else 1)
    return result


def save_checkpoint(model, label, rank, world):
    rngs=[None]*world if rank==0 else None
    dist.gather_object(random_state(model.device),rngs,dst=0)
    if rank==0:
        model.distributed_checkpoint=dict(version=1,world_size=world,per_rank_batch_size=1,
            global_batch_size=world,rng_per_rank=rngs,cursor='global_unique_samples',
            normalization='sync_batchnorm_trainables',partial_batch_normalization='running_stats')
        model.save_networks(label)
        print(f'Saved {model.save_dir}/{label}_training.pth at step {model.global_step}',flush=True)
    dist.barrier()


def main():
    local=int(os.environ['LOCAL_RANK']);rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',timeout=timedelta(minutes=5))
    try:
        sys.argv += ['--gpu_ids',str(local)]
        opt=TrainOptions().parse()
        if opt.batchSize!=1 or opt.micro_batch_size!=1:
            raise ValueError('This DDP entry requires batchSize=micro_batch_size=1 per GPU')
        seed_everything(opt.seed)
        dataset=CreateDataset(opt)
        if rank == 0 and dataset.mask_filter_config is not None:
            print(f'Training mask filter: {len(dataset.training_mask_paths)}/{len(dataset.mask_paths)} masks; '
                  f'policy={dataset.mask_filter_config["policy"]}', flush=True)
        fingerprint=dataset_fingerprint(dataset)
        model=create_model(opt)
        if opt.verify_ddp and opt.remove_si:
            def forbidden_style_query(*args, **kwargs):
                raise AssertionError('SI-removed training attempted to extract a retrieval/style query')
            model.style_encoder.global_features = forbidden_style_query
        if opt.verify_ddp and opt.no_distillation and model.lama_teacher is not None:
            def forbidden_teacher_features(*args, **kwargs):
                raise AssertionError('No-KD training attempted to extract teacher features')
            model.lama_teacher.forward_ffc_layers = forbidden_teacher_features
            model.lama_teacher.forward_ffc = forbidden_teacher_features
            model.lama_teacher.forward = forbidden_teacher_features
        if model.data_fingerprint is not None and model.data_fingerprint!=fingerprint:
            raise ValueError('Dataset/masks changed since checkpoint')
        model.data_fingerprint=fingerprint
        if opt.fresh_start:
            from util.selective_initialization import record_fresh_initialization
            record_fresh_initialization(model, opt)
        joint=prepare_joint_trainables(model)
        ddp=DistributedDataParallel(joint,device_ids=[local],output_device=local,
            broadcast_buffers=False,find_unused_parameters=True)
        if not getattr(model,'loaded_distributed_state',None) and rank:
            seed_everything(opt.seed+model.global_step+rank)
        if opt.fresh_start:
            save_checkpoint(model,'initial',rank,world)
        if opt.migrate_decoder_no_rec:
            save_checkpoint(model,'transition',rank,world)
        if (getattr(model,'loaded_distributed_state',None) is None or opt.drop_decoder_kd or opt.migrate_dense_cgi
                or opt.migrate_cgi_policy or opt.migrate_spatial_cgi or opt.migrate_lama_conv or opt.migrate_decoder_no_rec):
            save_checkpoint(model,'latest',rank,world)
        visualizer=Visualizer(opt) if rank==0 else None
        if rank==0:
            print(f'DDP ready: world_size={world}, per-GPU batch=1, global batch={world}; '
                  f'images={len(dataset)}, resumed epoch={model.start_epoch+1}, '
                  f'global step={model.global_step}, sample offset={model.sample_offset}',flush=True)
        stopping=[False]
        def request_stop(signum,frame): stopping[0]=True
        signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
        if opt.max_steps and model.global_step>=opt.max_steps:return
        for epoch in range(model.start_epoch,opt.epochs):
            dataset.epoch=epoch
            sampler=ShardedEpochSampler(dataset,opt.seed,not opt.no_shuffle,epoch,model.sample_offset,rank,world)
            loader=DataLoader(WeightedDataset(dataset),batch_size=1,sampler=sampler,num_workers=opt.nThreads,
                pin_memory=True,generator=torch.Generator().manual_seed(opt.seed+epoch+rank))
            if not 0<=model.sample_offset<len(dataset):raise ValueError('Invalid global sample cursor')
            if rank==0:print(f'Epoch {epoch+1}/{opt.epochs}, global resume sample {model.sample_offset}',flush=True)
            for data in loader:
                start=time.perf_counter();valid=int(data.pop('ddp_valid').item())
                count=torch.tensor(valid,device=model.device,dtype=torch.int64);dist.all_reduce(count)
                real_count=int(count.item())
                for optimizer in model.optimizers:optimizer.zero_grad(set_to_none=True)
                set_ddp_train_mode(ddp,real_count,world)
                if opt.verify_ddp:
                    batch_counters=[(module,module.num_batches_tracked.clone()) for module in joint.modules()
                        if isinstance(module,torch.nn.SyncBatchNorm)]
                losses=ddp(data)
                ((losses['total']+losses['img_d'])*(world*valid/real_count)).backward()
                bad=torch.tensor(int(any(p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in joint.parameters())),device=model.device)
                dist.all_reduce(bad,op=dist.ReduceOp.MAX)
                if bad.item():raise FloatingPointError('DDP non-finite gradients; update cancelled')
                model.optimizer_D.step();model.optimizer_G.step()
                if opt.verify_ddp:
                    if opt.freeze_encoder_decoder:
                        frozen_parts=(model.net_G.encoder,) if opt.train_decoder else (model.net_G.encoder,model.net_G.decoder)
                        for part in frozen_parts:
                            assert not any(module.training for module in part.modules())
                            assert all(not p.requires_grad and p.grad is None for p in part.parameters())
                        optimized = {id(p) for group in model.optimizer_G.param_groups for p in group['params']}
                        assert all(id(p) not in optimized for part in frozen_parts
                                   for p in part.parameters())
                        if opt.train_decoder:
                            assert model.net_G.decoder.training
                            assert all(id(p) in optimized for p in model.net_G.decoder.parameters() if p.requires_grad)
                            assert sum(float(p.grad.abs().sum()) for p in model.net_G.decoder.parameters()
                                       if p.grad is not None)>0
                        for name in ('encoder_ffc_bridge','cgi','si','decoder_ffc_bridge'):
                            if not hasattr(model.net_G, name):
                                continue
                            gradients = [p.grad for p in getattr(model.net_G, name).parameters() if p.grad is not None]
                            assert gradients and sum(float(g.abs().sum()) for g in gradients)>0, name
                    for module,before in batch_counters:
                        expected=1 if real_count==world else 0
                        if int((module.num_batches_tracked-before).item())!=expected:
                            raise AssertionError('Unexpected SyncBatchNorm statistics update count')
                    digest=hashlib.sha256()
                    for name,value in joint.state_dict().items():
                        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
                    signatures=[None]*world
                    dist.all_gather_object(signatures,digest.hexdigest())
                    if len(set(signatures))!=1:raise AssertionError(f'DDP state mismatch: {signatures}')
                    if model.lama_teacher is not None:
                        assert all(not p.requires_grad and p.grad is None for p in model.lama_teacher.parameters())
                    if opt.no_distillation:
                        assert set(losses) == ({'rec'} if opt.lambda_rec>0 else set())|{'adv','style','img_d','total'}
                        assert model.frequency_module is None and not model.frequency_enabled
                        assert not model.semantic_kd and not model.feature_kd
                        assert len(model.optimizer_G.param_groups) == 1
                        assert model.lama_teacher is None or model.lama_teacher_display_only
                    if opt.lambda_rec==0:
                        assert 'rec' not in losses and 'rec' not in model.loss_names
                    if opt.remove_si:
                        assert not hasattr(model.net_G, 'si')
                        assert not any(name.startswith('si.') for name in model.net_G.state_dict())
                        assert not model.center_style and model.retriever is None and model.style_centers is None
                    if model.center_style:
                        assert not model.style_centers.centers.requires_grad and model.style_centers.centers.grad is None
                        assert torch.allclose(model.center_weights.sum(1),torch.ones(len(model.center_weights),device=model.device))
                        gradient=model.net_G.si.style_scale_projection.weight.grad
                        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum()>0
                    if opt.dual_ffc and opt.decoder_distillation=='feature' and model.frequency_enabled:
                        assert {'enc_feature','dec_feature'}.issubset(losses)
                        assert model.lama_teacher.ffc_block_numbers==(0,1,16,17)
                        assert not hasattr(model.frequency_module,'frequency')
                        assert set(model.frequency_module.last_shapes)=={'encoder_1','encoder_2','decoder_1','decoder_2'}
                        for name in ('encoder_adapters','decoder_adapters'):
                            assert sum(float(p.grad.abs().sum()) for p in getattr(model.frequency_module,name).parameters()
                                       if p.grad is not None)>0
                        for item in model.frequency_module.last_shapes.values():
                            assert item['aligned']==item['teacher']
                            assert item['teacher']==[1,512,opt.fineSize[0]//8,opt.fineSize[1]//8]
                    if opt.decoder_distillation=='none' and model.frequency_enabled:
                        assert 'dec_feature' not in losses and not hasattr(model.frequency_module,'decoder_adapters')
                        assert 'dec_structure' not in losses and 'dec_relation' not in losses
                        assert not hasattr(model.frequency_module, 'decoder_structure')
                        assert model.lama_teacher.ffc_block_numbers==(0,1)
                        assert sum(float(p.grad.abs().sum()) for p in model.net_G.decoder_ffc_bridge.parameters()
                                   if p.grad is not None)>0
                    if opt.decoder_distillation == 'structure_relation':
                        assert {'dec_structure', 'dec_relation'}.issubset(losses)
                        assert ('enc_feature' in losses) == model.encoder_distillation
                        assert 'dec_feature' not in losses and not hasattr(model.frequency_module, 'decoder_adapters')
                        assert model.lama_teacher.ffc_block_numbers == ((0, 1, 16, 17) if model.encoder_distillation else (16, 17))
                        assert sum(float(p.grad.abs().sum()) for p in model.net_G.decoder_ffc_bridge.parameters()
                                   if p.grad is not None) > 0
                    if opt.graph_node_size==32:
                        expected=tuple(model.img_m.shape[-2+i]//32 for i in range(2))
                        assert model.net_G.cgi.node_size==1 and model.net_G.cgi.last_grid==expected
                        if any(c['damaged'] and c['context'] for c in model.net_G.cgi.last_node_counts):
                            assert model.net_G.cgi.edge_affine.weight.grad is not None
                    if opt.graph_node_representation == 'spatial_patch':
                        graph = model.net_G.cgi
                        assert graph.node_size == 8 and graph.node_representation == 'spatial_patch'
                        assert graph.last_grid == tuple(n // 256 for n in model.img_m.shape[-2:])
                        assert graph.last_node_shape == (opt.base_channels * 8, 8, 8)
                        assert graph.last_descriptor_dim == opt.base_channels * 8 * 64
                    if opt.graph_node_representation == 'conv_node':
                        graph = model.net_G.cgi
                        assert graph.last_grid == tuple(n // 256 for n in model.img_m.shape[-2:])
                        assert graph.last_node_shape == (opt.base_channels * 8, 1, 1)
                        assert graph.last_descriptor_dim == opt.base_channels * 8
                        assert len(graph.last_compression_shapes) == len(graph.last_upsample_shapes) == 4
                        assert graph.last_upsample_shapes[-1] == graph.last_compression_shapes[0]
                        assert all(not p.requires_grad and p.grad is None
                                   for name,p in graph.named_parameters() if name.endswith(('weight_u','weight_v')))
                    if rank==0:print(f'DDP verified: identical G/D/KD state on {world} ranks, valid samples={real_count}',flush=True)
                model.global_step+=1;model.sample_offset+=real_count
                complete=model.sample_offset==len(dataset)
                model.start_epoch=epoch+1 if complete else epoch
                if complete:model.update_learning_rate();model.sample_offset=0
                step=model.global_step
                log_now=opt.print_freq>0 and step%opt.print_freq==0
                stats=reduced_metrics(model.frequency_stats,valid,real_count,model.device) if model.frequency_stats else {}
                if rank==0 and stats:
                    with (Path(model.save_dir)/model.kd_metrics_filename).open('a') as stream:
                        stream.write(json.dumps(dict(step=step,epoch=epoch+1,**stats))+'\n')
                if log_now:
                    errors=reduced_metrics({k:v.detach().item() for k,v in losses.items()},valid,real_count,model.device)
                    if rank==0:
                        visualizer.print_current_errors(epoch+1,step,errors,time.perf_counter()-start)
                        if opt.display_id>0:
                            visualizer.plot_current_errors(step,errors)
                            if stats:
                                if model.feature_only_kd:visualizer.plot_feature_metrics(step,stats)
                                else:visualizer.plot_frequency_metrics(step,stats)
                model.img_g=model.img_g.detach();model.semantic=model.semantic.detach();model.kd_features=None
                del losses
                if rank==0 and opt.display_freq>0 and step%opt.display_freq==0:
                    visualizer.display_current_results(model.get_current_visuals(),epoch+1,step=step,
                                                       metadata=model.visualization_metadata())
                stop=torch.tensor(int(stopping[0] or (opt.max_steps>0 and step>=opt.max_steps)),device=model.device)
                dist.all_reduce(stop,op=dist.ReduceOp.MAX)
                if opt.save_latest_freq>0 and step%opt.save_latest_freq==0:
                    save_checkpoint(model,'latest',rank,world)
                if complete and opt.save_epoch_freq>0 and (epoch+1)%opt.save_epoch_freq==0:
                    save_checkpoint(model,f'epoch_{epoch+1:03d}',rank,world)
                if stop.item():
                    save_checkpoint(model,'latest',rank,world)
                    return
            save_checkpoint(model,'latest',rank,world)
        if rank==0:print(f'DDP training finished at global step {model.global_step}',flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':main()
