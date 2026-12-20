import torch
from torch import nn
from torch.nn import functional as F
from .frequency_kd import FrequencyDistillation, spatial_normalize


class TeacherResolutionAdapter(nn.Module):
    def __init__(self,in_channels=128,out_channels=512):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels,out_channels//2,1,bias=False)
        self.conv2=nn.Conv2d(out_channels//2,out_channels,1,bias=False)

    def forward(self,x):
        x=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
        x=F.gelu(self.conv1(x))
        x=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
        return self.conv2(x)


class DualFFCDistillation(nn.Module):
    def __init__(self,student_channels=128,teacher_channels=512,frequency_dim=128,
                 decoder_distillation='frequency',decoder_structure_boundary=32,
                 decoder_relation_grid=16,decoder_relation_temperature=.1,encoder_distillation=True,**frequency_kwargs):
        super().__init__()
        if decoder_distillation not in ('frequency','feature','none','structure_relation'):
            raise ValueError('Unknown decoder distillation objective')
        self.decoder_distillation=decoder_distillation
        self.encoder_distillation=encoder_distillation
        if not encoder_distillation and decoder_distillation == 'none':
            raise ValueError('At least one FFC distillation branch is required')
        if encoder_distillation:
            self.encoder_adapters=nn.ModuleList([TeacherResolutionAdapter(student_channels,teacher_channels) for _ in range(2)])
        if decoder_distillation in ('frequency','feature'):
            self.decoder_adapters=nn.ModuleList([TeacherResolutionAdapter(student_channels,teacher_channels) for _ in range(2)])
        if decoder_distillation=='structure_relation':
            from .decoder_structure_kd import DecoderFFCStructureKD
            self.decoder_structure=DecoderFFCStructureKD(decoder_structure_boundary,
                decoder_relation_grid,decoder_relation_temperature)
        if decoder_distillation=='frequency':
            self.frequency=nn.ModuleList([FrequencyDistillation(teacher_channels,teacher_channels,
                dim=frequency_dim,**frequency_kwargs) for _ in range(2)])
        self.last_stats={};self.last_shapes={}

    def parameter_groups(self):
        return ([{'params':self.encoder_adapters.parameters(),'name':'encoder_kd_adapters'}]
                if self.encoder_distillation else [])+([
                {'params':self.decoder_adapters.parameters(),'name':'decoder_kd_adapters'}]
                if self.decoder_distillation in ('frequency','feature') else [])+([
            {'params':module.parameters(),'name':f'decoder_frequency_{i+1}'} for i,module in enumerate(self.frequency)]
            if self.decoder_distillation=='frequency' else [])

    def forward(self,teacher_features,student_features,truth,valid):
        expected=(2 if self.encoder_distillation else 0)+(0 if self.decoder_distillation=='none' else 2)
        if len(teacher_features)!=expected:
            raise ValueError(f'Expected {expected} selected LaMa FFC features')
        encoder=student_features.get('encoder_ffc', [])
        if len(encoder)!=(2 if self.encoder_distillation else 0):
            raise ValueError('Student encoder FFCs do not match the enabled distillation branches')
        with torch.autocast(device_type=truth.device.type,enabled=False):
            feature_terms=[];frequency_terms=[];stats={};shapes={}
            adapters = self.encoder_adapters if self.encoder_distillation else []
            for i,(source,target,adapter) in enumerate(zip(encoder,teacher_features[:2],adapters),1):
                aligned=adapter(source.float());target=target.detach().float()
                if aligned.shape!=target.shape:
                    raise ValueError(f'Encoder FFC {i}: adapter {aligned.shape} != teacher {target.shape}')
                term=F.smooth_l1_loss(spatial_normalize(aligned),spatial_normalize(target))
                feature_terms.append(term);stats[f'encoder/feature_{i}']=float(term.detach())
                shapes[f'encoder_{i}']=dict(student=list(source.shape),aligned=list(aligned.shape),teacher=list(target.shape))
            if self.decoder_distillation=='none':
                loss=torch.stack(feature_terms).mean()
                stats['enc_feature']=float(loss.detach())
                self.last_stats,self.last_shapes=stats,shapes
                return {'enc_feature':loss}
            decoder=student_features['decoder_ffc']
            if len(decoder)!=2:raise ValueError('Two decoder student FFCs required')
            if self.decoder_distillation=='structure_relation':
                decoder_targets=teacher_features[2:] if self.encoder_distillation else teacher_features
                losses={'enc_feature':torch.stack(feature_terms).mean()} if self.encoder_distillation else {}
                losses.update(self.decoder_structure(decoder,decoder_targets,valid))
                stats.update(self.decoder_structure.last_stats)
                if self.encoder_distillation:stats['enc_feature']=float(losses['enc_feature'].detach())
                shapes.update(self.decoder_structure.last_shapes)
                self.last_stats,self.last_shapes=stats,shapes
                return losses
            decoder_targets=teacher_features[2:] if self.encoder_distillation else teacher_features
            for i,(source,target,adapter) in enumerate(zip(decoder,decoder_targets,self.decoder_adapters),1):
                aligned=adapter(source.float());target=target.detach().float()
                if aligned.shape!=target.shape:
                    raise ValueError(f'Decoder FFC {i}: adapter {aligned.shape} != teacher {target.shape}')
                shapes[f'decoder_{i}']=dict(student=list(source.shape),aligned=list(aligned.shape),teacher=list(target.shape))
                if self.decoder_distillation=='feature':
                    term=F.smooth_l1_loss(spatial_normalize(aligned),spatial_normalize(target))
                    frequency_terms.append(term)
                    stats[f'decoder/feature_{i}']=float(term.detach())
                else:
                    module=self.frequency[i-1]
                    frequency_terms.append(module(target,aligned,truth,valid))
                    for key,value in module.last_stats.items():
                        stats[f'decoder{i}/{key}']=float(value)
            losses={'enc_feature':torch.stack(feature_terms).mean()} if self.encoder_distillation else {}
            if self.decoder_distillation=='feature':
                losses['dec_feature']=torch.stack(frequency_terms).mean()
                stats.update({k:float(v.detach()) for k,v in losses.items()})
                self.last_stats,self.last_shapes=stats,shapes
                return losses
            for key in frequency_terms[0]:losses[key]=torch.stack([v[key] for v in frequency_terms]).mean()
            for key in self.frequency[0].last_stats:
                values=[float(m.last_stats[key]) for m in self.frequency]
                stats[key]=min(values) if key=='selection_min' else max(values) if key in ('selection_max','collapse_extreme') else sum(values)/2
            if self.encoder_distillation:stats['enc_feature']=float(losses['enc_feature'].detach())
            self.last_stats,self.last_shapes=stats,shapes
            return losses
