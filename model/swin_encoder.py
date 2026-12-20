import torch
import torch.nn as nn
from einops import rearrange
from .swin import SwinTransformerBlock
from .base_function import get_norm_layer, get_nonlinearity_layer, ResBlock
import torch.nn.functional as F

class PatchEmbed(nn.Module):
    def __init__(self, img_size=256, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size,
                              stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.norm(x)
        return x


class SwinEncoder(nn.Module):
    def __init__(self, in_resolution=256, in_dim=96,
                 depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24]):
        pass
        super().__init__()
        self.num_layers = len(depths)
        self.in_resolution = in_resolution
        self.in_dim = in_dim
        drop_path_rate = 0.1
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.patch_embed = PatchEmbed(img_size=in_resolution,
                                      patch_size=4,
                                      in_chans=3,
                                      embed_dim=in_dim)

        self.layers_down = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = LayerDown(
                dim=int(in_dim * 2 ** i_layer),
                input_resolution=(in_resolution // (2 ** (i_layer + 2)),
                                  in_resolution // (2 ** (i_layer + 2))),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=16 if i_layer == 0 else 8,
                mlp_ratio=4.,
                qkv_bias=True,
                drop=0.,
                attn_drop=0.,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                downsample=True if (i_layer < self.num_layers - 1) else None
            )
            self.layers_down.append(layer)

    def forward(self, x, H_n_regions, W_n_regions, mask):
        stage_features = []
        block_features = []
        x = self.patch_embed(x)
        for i, layer in enumerate(self.layers_down):
            x, blk_outs = layer(x, H_n_regions, W_n_regions, mask)
            stage_features.append(x)
            block_features.append(blk_outs[-1])
        return stage_features, block_features


class LayerDown(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, downsample=None):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, input_resolution=input_resolution,
                num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer
            )
            for i in range(depth)
        ])

        if downsample:
            self.downsample = PatchMergingConv(input_resolution, dim=dim, outdim=dim*2)
        else:
            self.downsample = None

    def forward(self, x, H_n_regions, W_n_regions, mask):
        H, W = self.input_resolution

        block_outputs = []
        for blk in self.blocks:
            x = blk(x)
            x_wh = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)
            block_outputs.append(x_wh)
        if self.downsample is not None:
            x = self.downsample(x, H_n_regions, W_n_regions, mask)
        return x, block_outputs


class PatchMergingConv(nn.Module):
    def __init__(self, input_resolution, dim, outdim, norm='instance', activation='LeakyReLU', sample_type='down'):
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

        self.nor = FusionNet(in_channels=dim, norm_channel=dim)
        self.merge = ResBlock(dim, outdim,
                              norm_layer=norm_layer,
                              nonlinearity=nonlinearity,
                              sample_type=sample_type)

    def forward(self, x, H_n_regions, W_n_regions, mask):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        x = rearrange(x, "b (h w) c -> b c h w", h=H, w=W)

        if H_n_regions is not None and W_n_regions is not None:
            x = rearrange(x, "(N HP WP) C HC WC -> N C (HP HC) (WP WC)", HP=H_n_regions, WP=W_n_regions)
            if mask is not None:
                x = self.nor(x, mask)
            x = self.merge(x)
            x = rearrange(x, "N C (HP HC) (WP WC)-> (N HP WP) C HC WC", HP=H_n_regions, WP=W_n_regions)
        else:
            x = self.merge(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        return x

def PositionalNorm2d(x, epsilon=1e-5):
    mean = x.mean(dim=1, keepdim=True)
    std = x.var(dim=1, keepdim=True).add(epsilon).sqrt()
    output = (x - mean) / std
    return output


class DilatedBlock(nn.Module):
    def __init__(self, in_channels, norm_channel, dilation):
        super(DilatedBlock, self).__init__()
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, norm_channel, kernel_size=1), nn.LeakyReLU(0.1)
        )

        self.dilated_conv = nn.Conv2d(norm_channel, norm_channel, kernel_size=3,
                                      dilation=dilation, padding=dilation)
        self.mlp_gamma = nn.Conv2d(norm_channel, norm_channel, kernel_size=1)
        self.mlp_beta = nn.Conv2d(norm_channel, norm_channel, kernel_size=1)

    def forward(self, x):
        out_1x1 = self.conv1x1(x)
        out_dilated = self.dilated_conv(out_1x1)
        normed = PositionalNorm2d(out_1x1)
        gamma = self.mlp_gamma(out_dilated)
        beta = self.mlp_beta(out_dilated)
        out = gamma * normed + beta
        return out


class FusionNet(nn.Module):
    def __init__(self, in_channels, norm_channel):
        super(FusionNet, self).__init__()
        self.blocks = nn.ModuleList([
            DilatedBlock(in_channels, norm_channel, d) for d in [1, 2, 4, 8]
        ])
        self.mask_conv = nn.Conv2d(1, 4, kernel_size=1)

    def forward(self, x, mask):
        B, C, H, W = x.shape

        features = [block(x) for block in self.blocks]

        mask_single = mask[:, 0:1, :, :]

        mask_resized = F.interpolate(mask_single, size=(H, W), mode='bilinear', align_corners=False)

        mask_weights = self.mask_conv(mask_resized)
        mask_weights = F.softmax(mask_weights, dim=1)

        out = 0
        for i in range(4):
            wi = mask_weights[:, i:i+1, :, :]
            out = out + wi * features[i]

        return out
