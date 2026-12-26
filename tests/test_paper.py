import torch
from torch import nn
from torch.nn import functional as F

from model.causal_graph import CausalGraphInference
from model.paper import PaperGenerator
from model.paper_distillation import WaveletPrompt, StructureProjection, inverse_haar, prompt_losses, soft_overlap
from model.cave_centers import CaveStyleCenters
from tools.paper_bank import build_bank, reference_paths


def test_graph():
    layer = CausalGraphInference(8, context_candidates='all', neighbor_ratio=.5)
    query, keys = torch.randn(3, 8), torch.randn(10, 8)
    actual, logits, indices = layer._aggregate(query, keys, 5)
    weights = logits.softmax(-1).unsqueeze(-1)
    edges = (1 - weights) * query[:, None] + weights * keys[indices]
    a, b = layer.edge_affine(edges.transpose(1, 2)).transpose(1, 2).chunk(2, -1)
    expected = layer.output((a * layer.norm(query)[:, None] + b).sum(1))
    torch.testing.assert_close(actual, expected)


def test_style_loss():
    from model.paper_style import gram_style_loss
    x = torch.tensor([[[[1., 2.]], [[3., 4.]]]], requires_grad=True)
    y = torch.zeros_like(x)
    expected = 2 * torch.tensor(5. ** 2 + 2 * 11. ** 2 + 25. ** 2).sqrt()
    loss = gram_style_loss((x, x), (y, y))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert x.grad.abs().sum() > 0


def test_prompt():
    prompt = WaveletPrompt(8)
    x = torch.randn(2, 8, 17, 22)
    bands, padding = prompt.dwt(x)
    torch.testing.assert_close(inverse_haar(bands, padding), x)
    assert len(bands) == 7
    assert soft_overlap(torch.tensor([[[[0., 1.]], [[1., 0.]]]])).item() == 0
    assert soft_overlap(torch.ones(1, 2, 2, 2)).item() == 1
    filtered, overlap = prompt(x)
    (filtered.abs().mean() + .1 * overlap).backward()
    assert all(p.grad.abs().sum() > 0 for p in prompt.parameters())
    prompt.zero_grad(set_to_none=True)
    prompt.requires_grad_(False)
    align = StructureProjection(12, 8)
    student = torch.randn(2, 12, 5, 6, requires_grad=True)
    loss = prompt.structural_loss(align(student, x), x)
    loss.backward()
    assert student.grad.abs().sum() > 0
    assert all(p.grad is None for p in prompt.parameters())


def test_teacher_decoder():
    from model.feature_structure_kd import LamaFeatureTeacher
    from saicinpainting.training.modules.ffc import FFCResNetGenerator, FFCResnetBlock
    teacher = LamaFeatureTeacher.__new__(LamaFeatureTeacher)
    nn.Module.__init__(teacher)
    settings = dict(ratio_gin=0., ratio_gout=0., enable_lfu=False)
    teacher.generator = FFCResNetGenerator(4, 3, ngf=8, n_blocks=1, n_downsampling=3,
        init_conv_kwargs=settings, downsample_conv_kwargs=settings, add_out_act='sigmoid',
        resnet_conv_kwargs=dict(ratio_gin=.75, ratio_gout=.75, enable_lfu=False))
    teacher.ffc_indices = [i for i, layer in enumerate(teacher.generator.model) if isinstance(layer, FFCResnetBlock)]
    teacher.eval().requires_grad_(False)
    prompt = WaveletPrompt(teacher.ffc_channels)
    x = torch.rand(2, 3, 128, 128) * 2 - 1
    valid = torch.ones_like(x)
    valid[:, :, 40:70] = 0
    aux, overlap = prompt_losses(teacher, prompt, x, valid)
    aux.backward()
    assert torch.isfinite(overlap) and any(p.grad.abs().sum() > 0 for p in prompt.parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_network():
    model = PaperGenerator(24, (2, 1, 1, 1))
    x = torch.randn(1, 3, 256, 256)
    valid = torch.ones_like(x)
    valid[:, :, 64:128] = 0
    style = torch.randn(1, 100, 1, 1)
    out, f = model(x * valid, valid, style)
    assert out.shape == x.shape and f.shape == (1, 192, 8, 8)
    assert model.cgi.last_neighbor_counts[0]['selected'] == 32
    (out.abs().mean() + f.abs().mean()).backward()
    assert model.cgi.edge_affine.weight.grad.abs().sum() > 0
    assert model.si.mean.weight.grad.abs().sum() > 0
    with torch.no_grad():
        out, _ = model.eval()(x.repeat(1,1,1,2), valid.repeat(1,1,1,2), style)
        assert out.shape[-2:] == (256, 512) and torch.isfinite(out).all()


def test_bank(tmp_path):
    from PIL import Image

    class Encoder:
        signature = {'encoder': 'test'}

        def global_features(self, x):
            return torch.cat((x.mean((-2,-1)), torch.ones(1, 2045)), 1)

    for i in range(2):
        folder = tmp_path / 'input' / str(i)
        folder.mkdir(parents=True)
        for j in range(4):
            Image.new('RGB', (16, 16), (60 * j, 50 * i, 10)).save(folder / f'{j}.png')
    test = tmp_path / 'heldout'
    test.mkdir()
    (test / 'duplicate.png').write_bytes((tmp_path / 'input/0/0.png').read_bytes())
    paths = reference_paths(tmp_path / 'input', test)
    assert len(paths) == 7
    for pooled, count in [(True, 2), (False, 4)]:
        bank = CaveStyleCenters(build_bank(Encoder(), paths, 'cpu', 2, pooled, 2026))
        query = torch.randn(3, 2048)
        style, weights = bank(query)
        centers = bank.centers.flatten(0, 1)
        assert len(centers) == count
        torch.testing.assert_close(centers.norm(dim=1), torch.ones(count))
        torch.testing.assert_close(weights, (F.normalize(query) @ centers.T / .07).softmax(1))
        torch.testing.assert_close(style.flatten(1), weights @ centers)


def test_training_split(tmp_path):
    import pytest
    from PIL import Image
    from train_paper import PaperDataset
    for name in ('images/Cave 9', 'images/14', 'images/45', 'images/112', 'images/85', 'test', 'masks'):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        if name != 'test':
            Image.new('RGB', (16, 16), (10, 30, 90)).save(folder / 'mural.png')
    config = dict(images=tmp_path / 'images', exclude=tmp_path / 'test', masks=tmp_path / 'masks',
                  seen_caves=[9, 14, 45, 112])
    with pytest.raises(ValueError, match='Expected training caves'):
        PaperDataset(config)
    (tmp_path / 'images/85/mural.png').unlink()
    assert len(PaperDataset(config)) == 4
