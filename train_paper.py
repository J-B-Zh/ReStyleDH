import argparse
import json
import os
import re
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms

from dataloader.image_folder import make_dataset
from model.cave_centers import CaveStyleCenters
from model.feature_structure_kd import LamaFeatureTeacher
from model.network import ResDiscriminator
from model.paper import PaperGenerator
from model.paper_distillation import StructureProjection, WaveletPrompt, prompt_losses
from model.paper_style import PaperStyleEncoder, gram_style_loss
from model.style_reference import image_key
from tools.paper_bank import reference_paths
from util.checkpoint import SCHEMA, atomic_save, seed_everything


class PaperDataset(Dataset):
    def __init__(self, config):
        self.paths = reference_paths(config['images'], config['exclude'])
        expected = config.get('seen_caves')
        if expected is not None:
            folders = {Path(p).parent.name for p in self.paths}
            ids = [re.fullmatch(r'(?:cave[ _-]*)?#?(\d+)', name, re.I) for name in folders]
            if any(m is None for m in ids) or sorted(int(m[1]) for m in ids) != sorted(expected):
                raise ValueError(f'Expected training caves {expected}, found {sorted(folders)}')
        self.masks = make_dataset(str(config['masks']))[0]
        if not self.masks:
            raise ValueError('No masks found')
        self.crop = transforms.Compose([transforms.RandomCrop(1024), transforms.RandomCrop(256),
                                        transforms.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
            if min(image.size) < 1024:
                image = transforms.functional.resize(image, 1024, transforms.InterpolationMode.BICUBIC)
            truth = self.crop(image) * 2 - 1
        mask = self.masks[torch.randint(len(self.masks), ()).item()]
        with Image.open(mask) as src:
            pixels = transforms.functional.pil_to_tensor(src.convert('RGB').resize((256, 256), Image.Resampling.NEAREST))
        valid = (~pixels.bool().any(0, keepdim=True)).float()
        if valid.min() == valid.max():
            raise ValueError(f'Empty or full hole mask: {mask}')
        return truth, valid


class Student(nn.Module):
    def __init__(self, generator, teacher_channels):
        super().__init__()
        self.generator = PaperGenerator(**generator)
        self.align = StructureProjection(self.generator.channels, teacher_channels)

    def forward(self, masked, valid, style, target):
        output, semantic = self.generator(masked, valid, style)
        return output, self.align(semantic, target)


def train_restoration(student, discriminator, teacher, prompt, encoder, bank, temperature,
                      truth, valid, optimizer, disc_optimizer):
    masked = truth * valid
    with torch.no_grad():
        target = teacher.forward_ffc(truth, valid)
        style, _ = bank(encoder.global_features(masked), temperature)
        target_style = encoder(truth)
    optimizer.zero_grad(set_to_none=True)
    output, aligned = student(masked, valid, style, target)
    disc_optimizer.zero_grad(set_to_none=True)
    scores = discriminator(torch.cat((truth, output.detach())))
    real, fake = scores.chunk(2)
    disc_loss = .5 * ((real - 1).square().mean() + fake.square().mean())
    disc_loss.backward()
    disc_optimizer.step()
    critic = unwrap(discriminator)
    trainable = [p for p in critic.parameters() if p.requires_grad]
    for p in trainable:
        p.requires_grad_(False)
    try:
        losses = dict(rec=(output - truth).abs().flatten(1).sum(1).mean(), adv=(critic(output) - 1).square().mean(),
                      style=gram_style_loss(encoder(output), target_style),
                      structure=prompt.structural_loss(aligned, target))
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise FloatingPointError('Non-finite restoration loss')
        total.backward()
        optimizer.step()
    finally:
        for p in trainable:
            p.requires_grad_(True)
    return dict(**losses, total=total, discriminator=disc_loss)


def unwrap(module):
    return module.module if isinstance(module, DistributedDataParallel) else module


def parallel(module, device):
    if not dist.is_initialized():
        return module
    return DistributedDataParallel(module, device_ids=[device.index] if device.type == 'cuda' else None,
                                   find_unused_parameters=isinstance(module, ResDiscriminator))


def make_optimizer(module, config):
    return torch.optim.AdamW((p for p in module.parameters() if p.requires_grad),
                             lr=config['learning_rate'], betas=(.9, .999))


def train(config, stage, device, rank, world):
    seed_everything(config['seed'])
    root = Path(config['output'])
    dataset = PaperDataset(config)
    if config['batch_size'] % world:
        raise ValueError('Global batch size must be divisible by world size')
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=config['seed'])
    loader = DataLoader(dataset, sampler=sampler, batch_size=config['batch_size'] // world,
                        num_workers=config['workers'], pin_memory=device.type == 'cuda')
    teacher = LamaFeatureTeacher(config['teacher'], (-1,), (0,)).to(device)
    prompt = WaveletPrompt(teacher.ffc_channels, config['levels'], config['prompts']).to(device)
    if stage == 'prompt':
        epochs = config['prompt_epochs']
        network = parallel(prompt, device)
        optimizers = [make_optimizer(network, config)]
    else:
        epochs = config['epochs']
        saved = torch.load(root / 'prompt.pt', map_location='cpu', weights_only=True)
        if saved['teacher'] != teacher.signature or saved['images'] != sorted(map(image_key, dataset.paths)):
            raise ValueError('Stage 1 teacher or training split does not match')
        prompt.load_state_dict(saved['prompt'], strict=True)
        prompt.eval().requires_grad_(False)
        encoder = PaperStyleEncoder(config['weights']).to(device)
        bank = CaveStyleCenters(config['bank'], encoder.signature).to(device)
        if (bank.metadata.get('prototype_type') != 'spherical' or bank.metadata['pooled']
                or bank.clusters_per_cave != config['clusters_per_cave']
                or sorted(bank.caves) != sorted({p[0] for p in saved['images']})
                or bank.aggregation_divisor != 1 or sorted(bank.metadata['sources']) != saved['images']):
            raise ValueError('Build a per-cave spherical bank on the same training split')
        network = parallel(Student(config['generator'], teacher.ffc_channels).to(device), device)
        discriminator = parallel(ResDiscriminator(ndf=32, img_f=128, layers=5).to(device), device)
        optimizers = [make_optimizer(m, config) for m in (network, discriminator)]
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, epochs) for o in optimizers]
    seed_everything(config['seed'] + rank)
    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        totals = {}
        for truth, valid in loader:
            truth, valid = truth.to(device), valid.to(device)
            if stage == 'prompt':
                optimizers[0].zero_grad(set_to_none=True)
                aux, overlap = prompt_losses(teacher, network, truth, valid)
                loss = aux + config['overlap_weight'] * overlap
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite prompt loss')
                loss.backward()
                optimizers[0].step()
                losses = dict(aux=aux, overlap=overlap, total=loss)
            else:
                losses = train_restoration(network, discriminator, teacher, prompt, encoder, bank,
                                           config['temperature'], truth, valid, *optimizers)
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.) + value.detach() * len(truth)
        for scheduler in schedulers:
            scheduler.step()
        metrics = torch.stack(list(totals.values()))
        if world > 1:
            dist.all_reduce(metrics)
        if rank == 0:
            print(stage, epoch, dict(zip(totals, (metrics / (world * len(sampler))).tolist())), flush=True)
            if stage == 'prompt' and epoch == epochs:
                atomic_save(dict(prompt=prompt.state_dict(), teacher=teacher.signature, epoch=epoch,
                                 images=sorted(map(image_key, dataset.paths))), root / 'prompt.pt')
            if stage == 'restore' and (epoch == epochs or epoch % config['save_every'] == 0):
                bundle = dict(schema=SCHEMA, architecture='restyledh-paper-v1', epoch=epoch,
                              global_step=epoch * len(loader), sample_offset=0, generator_config=config['generator'],
                              G=unwrap(network).generator.state_dict(), style_signature=encoder.signature,
                              style_center_bank=bank.export(), training_config=dict(config, cave_center_style=dict(
                                  temperature=config['temperature'], aggregation_divisor=1.)))
                atomic_save(bundle, root / f'paper_{epoch:03d}.pth')
        if world > 1:
            dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/paper.json')
    parser.add_argument('--stage', choices=['prompt', 'restore', 'both'], default='both')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    world = int(os.getenv('WORLD_SIZE', 1))
    rank = int(os.getenv('RANK', 0))
    device = torch.device(args.device)
    if device.type == 'cuda':
        device = torch.device('cuda', int(os.getenv('LOCAL_RANK', device.index or 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' and dist.is_nccl_available() else 'gloo')
    try:
        for stage in (['prompt', 'restore'] if args.stage == 'both' else [args.stage]):
            train(config, stage, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
