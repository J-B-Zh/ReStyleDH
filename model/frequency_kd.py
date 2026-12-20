import math
import warnings
import torch
from torch import nn
from torch.nn import functional as F


def spatial_normalize(x):
    return (x - x.mean((-2, -1), keepdim=True)) / (x.var((-2, -1), correction=0, keepdim=True)+1e-5).sqrt()


class HaarDWT(nn.Module):
    def __init__(self, levels=2, min_coarse_size=4):
        super().__init__()
        if levels < 1 or min_coarse_size < 1:
            raise ValueError('Positive DWT levels/minimum coarse size required')
        self.levels, self.min_coarse_size = levels, min_coarse_size
        self._warned = set()

    def effective_levels(self, size):
        h,w=size;count=0
        while count < self.levels and min(h,w) >= 2 and min((h+1)//2,(w+1)//2) >= self.min_coarse_size:
            count+=1;h,w=(h+1)//2,(w+1)//2
        if not count:
            raise ValueError(f'Grid {tuple(size)} too small for reliable DWT (min coarse={self.min_coarse_size})')
        if count != self.levels and tuple(size) not in self._warned:
            warnings.warn(f'DWT levels reduced from {self.levels} to {count} for actual grid {tuple(size)}')
            self._warned.add(tuple(size))
        return count

    def forward(self, x, levels=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x=x.float();levels=self.effective_levels(x.shape[-2:]) if levels is None else levels
            bands={};padding=[]
            for level in range(1,levels+1):
                h,w=x.shape[-2:];pad=(0,w%2,0,h%2);padding.append({'input':[h,w],'pad':list(pad)})
                if h%2 or w%2:x=F.pad(x,pad,mode='replicate')
                a,b,c,d=x[...,::2,::2],x[...,::2,1::2],x[...,1::2,::2],x[...,1::2,1::2]
                bands[f'L{level}_LH']=(a-b+c-d)*.5
                bands[f'L{level}_HL']=(a+b-c-d)*.5
                bands[f'L{level}_HH']=(a-b-c+d)*.5
                x=(a+b+c+d)*.5
            bands[f'L{levels}_LL']=x
            return bands,padding

    @staticmethod
    def mask_bands(support,padding):
        result={};x=support.float()
        for level,meta in enumerate(padding,1):
            if list(x.shape[-2:]) != meta['input']:raise ValueError('Mask/DWT grid mismatch')
            if any(meta['pad']):x=F.pad(x,tuple(meta['pad']),mode='replicate')
            x=F.avg_pool2d(x,2,2)
            for name in ('LH','HL','HH'):result[f'L{level}_{name}']=x
        result[f'L{len(padding)}_LL']=x
        return result


class FrequencyPrompt(nn.Module):
    def __init__(self,dim,levels=2,num_prompts=1,ratio=.4,temperature=.5):
        super().__init__()
        if dim<1 or num_prompts<1 or not 0<ratio<1 or temperature<=0:
            raise ValueError('Invalid prompt dimensions/ratio/temperature')
        self.temperature=temperature
        names=[f'L{j}_{b}' for j in range(1,levels+1) for b in ('LL','LH','HL','HH')]
        self.vectors=nn.ParameterDict({n:nn.Parameter(torch.randn(num_prompts,dim)*.02) for n in names})
        self.bias=nn.ParameterDict({n:nn.Parameter(torch.full((num_prompts,),math.log(ratio/(1-ratio)))) for n in names})

    def forward(self,name,coefficients):
        z=F.normalize(coefficients.detach(),dim=1,eps=1e-6)
        p=F.normalize(self.vectors[name],dim=-1,eps=1e-6)
        logits=torch.einsum('kd,bdhw->bkhw',p,z)/self.temperature+self.bias[name][None,:,None,None]
        masks=logits.sigmoid()
        return masks.mean(1,keepdim=True),masks


def gt_structure(truth,size):
    image=((truth.detach().float()+1)*.5)
    gray=(image*image.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    gray=F.adaptive_avg_pool2d(gray,size)
    gray=F.avg_pool2d(F.pad(gray,(1,1,1,1),mode='replicate'),3,1)
    kernel=gray.new_tensor([[-1,0,1],[-2,0,2],[-1,0,1]])[None,None]/8
    x=F.pad(gray,(1,1,1,1),mode='replicate')
    edges=torch.cat([F.conv2d(x,kernel),F.conv2d(x,kernel.transpose(-1,-2))],1)
    return edges/(edges.square().mean((1,2,3),keepdim=True)+1e-6).sqrt()


class FrequencyDistillation(nn.Module):
    def __init__(self,teacher_channels,student_channels,dim=128,levels=2,num_prompts=1,
                 mode='prompt',fixed_bands=('LL',),detach_prompt=True,ratio=.4,
                 distance='smooth_l1',boundary=5):
        super().__init__()
        if mode not in ('prompt','uniform','fixed') or distance not in ('l1','smooth_l1'):
            raise ValueError('Unknown frequency mode/distance')
        if boundary<0:raise ValueError('boundary must be nonnegative')
        if not fixed_bands or any(b not in ('LL','LH','HL','HH') for b in fixed_bands):
            raise ValueError('fixed bands must be LL/LH/HL/HH')
        self.mode,self.fixed_bands,self.detach_prompt=mode,tuple(fixed_bands),detach_prompt
        self.ratio,self.distance,self.boundary=ratio,distance,boundary
        self.teacher_projection=nn.Conv2d(teacher_channels,dim,1,bias=False)
        self.student_projection=nn.Conv2d(student_channels,dim,1,bias=False)
        self.dwt=HaarDWT(levels)
        self.prompt=FrequencyPrompt(dim,levels,num_prompts,ratio)
        self.heads=nn.ModuleDict({f'L{j}_{b}':nn.Conv2d(dim,2,1,bias=False)
                                for j in range(1,levels+1) for b in ('LL','LH','HL','HH')})

    def parameter_groups(self):
        return [{'params':module.parameters(),'name':name} for name,module in
                [('teacher_projection',self.teacher_projection),('student_projection',self.student_projection),
                 ('frequency_prompt',self.prompt),('structure_heads',self.heads)]]

    def error(self,a,b):
        return (a-b).abs() if self.distance=='l1' else F.smooth_l1_loss(a,b,reduction='none')

    def forward(self,teacher,student,truth,valid):
        with torch.autocast(device_type=student.device.type,enabled=False):
            return self._forward(teacher.float(),student.float(),truth,valid)

    def _forward(self,teacher,student,truth,valid):
        size=student.shape[-2:]
        if any(t<s for t,s in zip(teacher.shape[-2:],size)):
            raise ValueError('Teacher alignment must downsample, not invent spatial detail by upsampling')
        zt=spatial_normalize(self.teacher_projection(F.adaptive_avg_pool2d(teacher.detach(),size)))
        zs=spatial_normalize(self.student_projection(student))
        rt,padding=self.dwt(zt);rs,_=self.dwt(zs,levels=len(padding))
        rgt,_=self.dwt(gt_structure(truth,size),levels=len(padding))
        support=F.max_pool2d(1-valid[:,:1].float(),2*self.boundary+1,1,self.boundary)
        support=F.adaptive_avg_pool2d(support,size)
        masks=self.dwt.mask_bands(support,padding)
        kd_terms=[];structure_terms=[];diversity=[];stats={};weight_sum=student.new_zeros(());count=0
        minimum=1.;maximum=0.;mask_sq=student.new_zeros(())
        for name,t in rt.items():
            scale=t.detach().square().mean((1,2,3),keepdim=True).clamp_min(1e-8).sqrt()
            tn=t/scale;sn=rs[name]/scale
            if self.mode=='prompt':a,all_masks=self.prompt(name,tn)
            else:
                selected=self.mode=='uniform' or name.split('_')[1] in self.fixed_bands
                a=torch.full_like(tn[:,:1],float(selected));all_masks=a
            weight_sum=weight_sum+a.sum();mask_sq=mask_sq+a.square().sum();count+=a.numel()
            minimum=min(minimum,float(a.detach().min()));maximum=max(maximum,float(a.detach().max()))
            stats[f'select/{name}']=float(a.detach().mean())
            w=masks[name]*(a.detach() if self.detach_prompt else a)
            error=self.error(sn,tn.detach()).mean(1,keepdim=True)
            kd=((error*w).sum((1,2,3))/w.sum((1,2,3)).clamp_min(1e-6)).mean()
            if self.mode!='fixed' or name.split('_')[1] in self.fixed_bands:kd_terms.append(kd)
            stats[f'kd/{name}']=float(kd.detach())
            target=rgt[name].detach()
            target=target/target.square().mean((1,2,3),keepdim=True).clamp_min(1e-8).sqrt()
            pred=self.heads[name](a*tn)
            error=self.error(pred,target).mean(1,keepdim=True)
            structure_terms.append(((error*masks[name]).sum((1,2,3))/masks[name].sum((1,2,3)).clamp_min(1e-6)).mean())
            if all_masks.shape[1]>1:
                flat=F.normalize(all_masks.flatten(2),dim=-1,eps=1e-6)
                gram=flat@flat.transpose(1,2)
                off=~torch.eye(flat.shape[1],device=flat.device,dtype=torch.bool)
                diversity.append(gram[:,off].square().mean())
        ratio=weight_sum/max(count,1)
        budget=(ratio-self.ratio).square() if self.mode=='prompt' else student.sum()*0.
        stats.update(selection_ratio=float(ratio.detach()),selection_min=minimum,selection_max=maximum,
                     selection_std=float((mask_sq/max(count,1)-ratio.square()).clamp_min(0).sqrt().detach()),
                     hole_fraction=float((1-valid[:,:1]).mean()),effective_levels=len(padding),
                     collapse_extreme=bool(maximum<.01 or minimum>.99))
        losses=dict(freq_kd=torch.stack(kd_terms).mean(),freq_structure=torch.stack(structure_terms).mean(),
                    freq_budget=budget,freq_diversity=torch.stack(diversity).mean() if diversity else student.sum()*0.)
        stats.update({k:float(v.detach()) for k,v in losses.items()})
        self.last_stats,self.last_padding=stats,padding
        return losses
