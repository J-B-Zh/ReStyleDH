from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torchvision.models import inception_v3


def gram_style_loss(prediction, target):
    def gram(x):
        channels = x.flatten(2)
        return channels @ channels.transpose(1, 2)

    return sum(torch.linalg.matrix_norm(gram(p) - gram(t.detach()), ord='fro').mean()
               for p, t in zip(prediction, target, strict=True))


def style_predictor():
    model = inception_v3(weights=None, aux_logits=False, init_weights=False)
    for name in ('Mixed_7a', 'Mixed_7b', 'Mixed_7c'):
        delattr(model, name)
    model.fc = nn.Linear(768, 100)
    return model


class PaperStyleEncoder(nn.Module):
    def __init__(self, root):
        super().__init__()
        path = Path(root)
        if not path.is_file():
            path = path / 'styleaug' / 'checkpoint_stylepredictor.pth'
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.encoder = style_predictor()
        self.encoder.load_state_dict(state['state_dict_stylepredictor'], strict=True)
        self.signature = dict(encoder='jackson_style_predictor', weights_sha256=sha256(path.read_bytes()).hexdigest(),
                              preprocess='styleaug_rgb', pool='mixed_6e_mean_fc100')
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, image):
        net = self.encoder
        blue = (image[:, 2:3] + .188) * (.225 / .255) - .188
        x = torch.cat((image[:, :2], blue), 1)
        x = net.Conv2d_2b_3x3(net.Conv2d_2a_3x3(net.Conv2d_1a_3x3(x)))
        low = net.Conv2d_4a_3x3(net.Conv2d_3b_1x1(net.maxpool1(x)))
        mid = net.Mixed_5d(net.Mixed_5c(net.Mixed_5b(net.maxpool2(low))))
        high = net.Mixed_6e(net.Mixed_6d(net.Mixed_6c(net.Mixed_6b(net.Mixed_6a(mid)))))
        return low, mid, high

    @torch.no_grad()
    def global_features(self, image):
        return self.encoder.fc(self(image)[-1].mean(dim=3).mean(dim=2))
