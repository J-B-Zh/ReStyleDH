from pathlib import Path
import sys
import torch
from torch import nn


class FFCBridge(nn.Module):
    def __init__(self, channels, dim=128, num_blocks=2):
        super().__init__()
        if dim < 8 or dim % 8:
            raise ValueError('FFC bridge width must be a positive multiple of 8')
        if not isinstance(num_blocks, int) or num_blocks < 1:
            raise ValueError('FFC bridge must contain a positive number of residual blocks')
        for parent in Path(__file__).resolve().parents:
            if (parent/'saicinpainting').is_dir():
                sys.path.insert(0,str(parent));break
        from saicinpainting.training.modules.ffc import FFCResnetBlock
        self.input_projection=nn.Conv2d(channels,dim,1,bias=False)
        self.blocks=nn.ModuleList([FFCResnetBlock(dim,padding_type='reflect',norm_layer=nn.BatchNorm2d,
            inline=True,ratio_gin=.75,ratio_gout=.75,enable_lfu=False) for _ in range(num_blocks)])
        self.output_projection=nn.Conv2d(dim,channels,1,bias=False)
        nn.init.normal_(self.output_projection.weight,std=1e-3)

    def forward(self, features, skip_features=None):
        with torch.autocast(device_type=features.device.type,enabled=False):
            x=self.input_projection(features.float());intermediate=[]
            if skip_features is not None and len(skip_features)!=len(self.blocks):
                raise ValueError('Provide one matching skip feature for each FFC block')
            for index,block in enumerate(self.blocks):
                x=block(x)
                if skip_features is not None:
                    skip=skip_features[index]
                    if skip.shape!=x.shape:
                        raise ValueError(f'FFC skip {index}: {skip.shape} does not match {x.shape}')
                    x=x+skip.float()
                intermediate.append(x)
            return features+self.output_projection(x),intermediate
