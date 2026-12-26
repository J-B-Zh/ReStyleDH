import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model.paper_style import PaperStyleEncoder, style_predictor
from saicinpainting.training.modules.ffc import FFCResNetGenerator
from tools.paper_bank import build_bank
from tools.predict_center import main as predict
from train_paper import train


def test_pipeline(tmp_path, monkeypatch):
    torch.manual_seed(11)
    root = tmp_path
    teacher_dir = root / 'teacher'
    (teacher_dir / 'models').mkdir(parents=True)
    settings = dict(ratio_gin=0., ratio_gout=0., enable_lfu=False)
    params = dict(input_nc=4, output_nc=3, ngf=8, n_downsampling=3, n_blocks=1,
                  init_conv_kwargs=settings, downsample_conv_kwargs=settings, add_out_act='sigmoid',
                  resnet_conv_kwargs=dict(ratio_gin=.75, ratio_gout=.75, enable_lfu=False))
    (teacher_dir / 'config.yaml').write_text(json.dumps(dict(generator=dict(kind='ffc_resnet', **params))))
    weights = FFCResNetGenerator(**params).state_dict()
    torch.save(dict(state_dict={'generator.' + k: v for k, v in weights.items()}), teacher_dir / 'models/best.ckpt')
    path = root / 'style.pth'
    torch.save(dict(state_dict_stylepredictor=style_predictor().state_dict()), path)
    encoder = PaperStyleEncoder(path)
    images, masks, exclude = [root / s for s in ('images', 'masks', 'exclude')]
    for folder in (images, masks, exclude):
        folder.mkdir()
    rng = np.random.default_rng(12)
    image = images / 'a.png'
    Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(image)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[50:123, 90:154] = 255
    Image.fromarray(mask).save(masks / 'mask.png')
    bank = root / 'bank.pt'
    torch.save(build_bank(encoder, [image], 'cpu', 1, False, 2026), bank)
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/paper.json').read_text())
    config.update(images=str(images), masks=str(masks), exclude=str(exclude), bank=str(bank), output=str(root),
                  weights=str(path), teacher=str(teacher_dir), epochs=2, prompt_epochs=1, batch_size=1, workers=0,
                  seen_caves=None, clusters_per_cave=1, generator=dict(base_channels=24, depths=[1, 1, 1, 1]))
    for stage in ('prompt', 'restore'):
        train(config, stage, torch.device('cpu'), 0, 1)
    output = root / 'prediction'
    monkeypatch.setattr(sys, 'argv', ['predict_center', '--checkpoint', str(root / 'paper_002.pth'),
        '--image', str(image), '--mask', str(masks / 'mask.png'), '--device', 'cpu',
        '--weights', str(path), '--bank', str(bank), '--output', str(output)])
    predict()
    assert json.loads((output / 'inference.json').read_text())['architecture'] == 'restyledh-paper-v1'
    original, result = np.asarray(Image.open(image)), np.asarray(Image.open(output / 'result.png'))
    assert np.array_equal(original[mask == 0], result[mask == 0])
    assert np.any(original[mask > 0] != result[mask > 0])
