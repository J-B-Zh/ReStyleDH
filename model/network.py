import torch
from torch import nn
from einops import rearrange
from .base_function import (
    get_norm_layer, get_nonlinearity_layer, ResBlock, ResBlockDecoder,
    ResBlockEncoderOptimized, Output, Auto_Attn,
)
from .external_function import SpectralNorm
from .swin import SwinTransformerBlock
from .swin_encoder import FusionNet


class SwinDecoder(nn.Module):
    def __init__(self, in_resolution, in_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24], io_architecture='patchify'):
        super().__init__()
        self.num_layers = len(depths)
        self.crop_size = 256
        self.io_architecture = io_architecture
        drop_path_rate = 0.1
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            up = LayerUp(dim=int(in_dim * 2 ** (self.num_layers - i_layer)), dim_scale=4,
                         input_resolution=(in_resolution // (2 ** (self.num_layers - 1 - i_layer)),
                                           in_resolution // (2 ** (self.num_layers - 1 - i_layer))),
                         num_heads=num_heads[(self.num_layers - 1 - i_layer)],
                         depth=depths[(self.num_layers - 1 - i_layer)],
                         drop_path=dpr[sum(depths[:(self.num_layers - 1 - i_layer)]):sum(
                             depths[:(self.num_layers - 1 - i_layer) + 1])],
                         window_size=8,
                         upsample=None if io_architecture == 'lama_conv' and i_layer == self.num_layers-1 else True,
                         original_fusion=io_architecture == 'original')
            self.layers_up.append(up)
        if io_architecture == 'lama_conv':
            from .lama_conv_io import LamaConvRGBHead
            self.up_x2 = None
            self.output = LamaConvRGBHead(2 * in_dim)
        else:
            self.up_x2 = PatchExpandConv(2 * in_resolution, in_dim // 2, dim_scale=4,
                                         original_fusion=io_architecture == 'original')
            self.output = Output(in_dim // 8, 3, 3, None)

    def forward(self, x, fm_list, H_n_regions, W_n_regions, mask, feature_stages=()):
        x = rearrange(x, "N C (HP HC) (WP WC)-> (N HP WP) (HC WC) C", HP=H_n_regions, WP=W_n_regions)
        fm_list = [rearrange(fm, "N C (HP HC) (WP WC)-> (N HP WP) (HC WC) C",
                             HP=H_n_regions, WP=W_n_regions) for fm in fm_list]
        captured = []
        for j in range(self.num_layers):
            x = self.layers_up[j](torch.cat([x, fm_list[self.num_layers - 1 - j]], dim=-1),
                                  H_n_regions, W_n_regions, mask)
            if j in feature_stages:
                height, width = (n * 2 for n in self.layers_up[j].input_resolution)
                captured.append(rearrange(x, "b (h w) c -> b c h w", h=height, w=width))

        if self.io_architecture == 'lama_conv':
            size = self.layers_up[-1].input_resolution[0]
        else:
            x = self.up_x2(x, H_n_regions, W_n_regions, mask=None)
            size = self.crop_size
        x = rearrange(x, "n (HC WC) C -> n C HC WC", HC=size, WC=size)
        x = rearrange(x, "(N HP WP) C HC WC -> N C (HP HC) (WP WC)", HP=H_n_regions, WP=W_n_regions)
        x = self.output(x)
        return (x, *captured) if feature_stages else x


class PatchExpandConv(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=4, norm='instance', activation='LeakyReLU', original_fusion=False):
        super().__init__()
        if isinstance(input_resolution, int):
            self.input_resolution = (input_resolution, input_resolution)
        elif isinstance(input_resolution, tuple):
            self.input_resolution = input_resolution
        else:
            raise TypeError("input_resolution should be tuple or int.")
        self.dim = dim
        norm_layer = get_norm_layer(norm_type=norm)
        nonlinearity = get_nonlinearity_layer(activation_type=activation)
        if original_fusion:
            self.nor = FusionNet(in_channels=dim, norm_channel=dim)
        self.expand = ResBlockDecoder(dim, int(dim // dim_scale), norm_layer=norm_layer, nonlinearity= nonlinearity)

    def forward(self, x, H_n_regions, W_n_regions, mask):
        h, w = self.input_resolution
        x = rearrange(x, "n (h w) c -> n c h w", h=h, w=w)
        x = rearrange(x, "(N HP WP) C HC WC -> N C (HP HC) (WP WC)", HP = H_n_regions, WP = W_n_regions)
        if mask is not None and hasattr(self, 'nor'):
            x = self.nor(x, mask) + x
        x = self.expand(x)
        x = rearrange(x, "N C (HP HC) (WP WC)-> (N HP WP) C HC WC", HP=H_n_regions, WP=W_n_regions)
        x = rearrange(x, "n c h w -> n (h w) c")
        return x


class LayerUp(nn.Module):

    def __init__(self, dim, input_resolution, depth, num_heads, window_size, dim_scale=4,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, upsample=None, original_fusion=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        if upsample is not None:
            self.upsample = PatchExpandConv(input_resolution, dim=dim, dim_scale=dim_scale,
                                            original_fusion=original_fusion)
        else:
            self.upsample = None

    def forward(self, x, H_n_regions, W_n_regions, mask):
        for blk in self.blocks:
            x = blk(x)
        if self.upsample is not None:
            x = self.upsample(x, H_n_regions, W_n_regions, mask)
        return x


class ResDiscriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, img_f=1024, layers=6, norm='none', activation='LeakyReLU', use_spect=True,
                 use_coord=False, use_attn=True):
        super(ResDiscriminator, self).__init__()

        self.layers = layers
        self.use_attn = use_attn

        norm_layer = get_norm_layer(norm_type=norm)
        nonlinearity = get_nonlinearity_layer(activation_type=activation)
        self.nonlinearity = nonlinearity

        self.block0 = ResBlockEncoderOptimized(input_nc, ndf,norm_layer, nonlinearity, use_spect, use_coord)

        mult = 1
        for i in range(layers - 1):
            mult_prev = mult
            mult = min(2 ** (i + 1), img_f // ndf)
            if i == 2 and use_attn:
                attn = Auto_Attn(ndf * mult_prev, norm_layer)
                setattr(self, 'attn' + str(i), attn)
            block = ResBlock(ndf * mult_prev, ndf * mult, ndf * mult_prev, norm_layer, nonlinearity, 'down', use_spect, use_coord)
            setattr(self, 'encoder' + str(i), block)

        self.block1 = ResBlock(ndf * mult, ndf * mult, ndf * mult, norm_layer, nonlinearity, 'none', use_spect, use_coord)
        self.conv = SpectralNorm(nn.Conv2d(ndf * mult, 1, 3))

    def forward(self, x):
        out = self.block0(x)
        for i in range(self.layers - 1):
            if i == 2 and self.use_attn:
                attn = getattr(self, 'attn' + str(i))
                out, attention = attn(out)
            model = getattr(self, 'encoder' + str(i))
            out = model(out)
        out = self.block1(out)
        out = self.conv(self.nonlinearity(out))
        return out
