import torch
from torch import nn


class LamaConvStem(nn.Module):
    def __init__(self, embed_dim=96):
        super().__init__()
        self.pad = nn.ReflectionPad2d(3)
        self.conv7 = nn.Conv2d(4, 64, 7, padding_mode='reflect', bias=False)
        self.bn7 = nn.BatchNorm2d(64)
        self.down1 = nn.Conv2d(64, 128, 3, stride=2, padding=1, padding_mode='reflect', bias=False)
        self.bn1 = nn.BatchNorm2d(128)
        self.down2 = nn.Conv2d(128, 256, 3, stride=2, padding=1, padding_mode='reflect', bias=False)
        self.bn2 = nn.BatchNorm2d(256)
        self.projection = nn.Conv2d(256, embed_dim, 1)
        self.norm = nn.LayerNorm(embed_dim)
        self.relu = nn.ReLU(inplace=True)

    @staticmethod
    def teacher_input(image, valid):
        known = valid[:, :1].to(dtype=image.dtype)
        return torch.cat((((image + 1) * .5) * known, 1 - known), dim=1)

    def forward(self, image, valid):
        x = self.teacher_input(image, valid)
        x = self.relu(self.bn7(self.conv7(self.pad(x))))
        x = self.relu(self.bn1(self.down1(x)))
        x = self.relu(self.bn2(self.down2(x)))
        x = self.projection(x)
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def initialize_from_lama(self, generator):
        layers = list(generator.model)
        mappings = [(self.conv7, self.bn7, 1), (self.down1, self.bn1, 2), (self.down2, self.bn2, 3)]
        copied = []
        for convolution, normalization, index in mappings:
            layer = layers[index]
            source = getattr(getattr(layer, 'ffc', None), 'convl2l', None)
            bn = getattr(layer, 'bn_l', None)
            if (not isinstance(source, nn.Conv2d) or not isinstance(bn, nn.BatchNorm2d)
                    or source.weight.shape != convolution.weight.shape
                    or source.stride != convolution.stride or source.padding != convolution.padding
                    or source.padding_mode != convolution.padding_mode
                    or not isinstance(layer.bn_g, nn.Identity)):
                raise ValueError(f'LaMa layer {index} is not the verified local-only encoder Conv/BN')
            convolution.load_state_dict(source.state_dict(), strict=True)
            normalization.load_state_dict(bn.state_dict(), strict=True)
            assert convolution.weight.data_ptr() != source.weight.data_ptr()
            copied.append(index)
        return dict(teacher_layers=copied, weights_copied=True, shared_parameters=False,
                    new_projection=True, input='RGB01_masked_plus_hole_mask')


class LamaConvRGBHead(nn.Module):
    def __init__(self, in_channels=192):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, 256, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(256)
        self.up1 = nn.ConvTranspose2d(256,128,3,stride=2,padding=1,output_padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.up2 = nn.ConvTranspose2d(128,64,3,stride=2,padding=1,output_padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pad = nn.ReflectionPad2d(3)
        self.rgb = nn.Conv2d(64, 3, 7)
        self.relu = nn.ReLU(inplace=True)
        self.activation = nn.Sigmoid()

    def forward(self, feature):
        x = self.relu(self.bn0(self.projection(feature)))
        x = self.relu(self.bn1(self.up1(x)))
        x = self.relu(self.bn2(self.up2(x)))
        return self.activation(self.rgb(self.pad(x))) * 2 - 1

    @torch.no_grad()
    def initialize_from_lama(self, generator):
        layers = list(generator.model)
        indices = [index for index, layer in enumerate(layers) if isinstance(layer,nn.ConvTranspose2d)]
        if len(indices)<2:
            raise ValueError('LaMa decoder must contain the two matching native upsample layers')
        selected=indices[-2:]
        for conv,bn,index in [(self.up1,self.bn1,selected[0]),(self.up2,self.bn2,selected[1])]:
            source=layers[index]
            if (source.weight.shape!=conv.weight.shape or source.stride!=conv.stride
                    or source.padding!=conv.padding or source.output_padding!=conv.output_padding
                    or not isinstance(layers[index+1],nn.BatchNorm2d)
                    or not isinstance(layers[index+2],nn.ReLU)):
                raise ValueError(f'LaMa decoder layer {index} does not match the student upsample Conv/BN')
            conv.load_state_dict(source.state_dict(),strict=True)
            bn.load_state_dict(layers[index+1].state_dict(),strict=True)
            assert conv.weight.data_ptr()!=source.weight.data_ptr()
        rgb_indices=[index for index,layer in enumerate(layers)
                     if isinstance(layer,nn.Conv2d) and layer.out_channels==3 and index>selected[-1]]
        if len(rgb_indices)!=1 or not isinstance(layers[-1],nn.Sigmoid):
            raise ValueError('Expected the verified Big-LaMa RGB convolution and sigmoid output')
        rgb_index=rgb_indices[0]
        if (layers[rgb_index].weight.shape!=self.rgb.weight.shape
                or not isinstance(layers[rgb_index-1],nn.ReflectionPad2d)
                or layers[rgb_index-1].padding!=self.pad.padding):
            raise ValueError('LaMa RGB output convolution/padding differs')
        self.rgb.load_state_dict(layers[rgb_index].state_dict(),strict=True)
        assert self.rgb.weight.data_ptr()!=layers[rgb_index].weight.data_ptr()
        return dict(teacher_upsample_layers=selected,teacher_rgb_layer=rgb_index,
            weights_copied=True,shared_parameters=False,new_input_adapter=True,
            output='native_sigmoid_then_RGB01_to_minus1_plus1')
