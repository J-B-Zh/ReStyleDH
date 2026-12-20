import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

from .image_folder import make_dataset
from util import task


def image_key(path):
    path = Path(path)
    return path.parent.name, path.name


def load_valid_region_mask(path, size_wh):
    width, height = size_wh
    if min(width, height) < 2:
        raise ValueError('Mask target dimensions must be at least two pixels')
    mask_transform = transforms.Compose([
        transforms.Resize((height // 2, width // 2), Image.Resampling.NEAREST),
        transforms.Resize((height, width), interpolation=Image.Resampling.NEAREST),
        transforms.ToTensor(),
    ])
    with Image.open(path) as source:
        return (mask_transform(source.convert('RGB')) == 0).float()


class CreateDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.epoch = 0
        self.img_paths = make_dataset(opt.img_file)[0]
        if opt.isTrain and opt.exclude_img_file:
            excluded = {image_key(p) for p in make_dataset(opt.exclude_img_file)[0]}
            self.img_paths = [p for p in self.img_paths if image_key(p) not in excluded]
        if not self.img_paths:
            raise ValueError('No images remain in the dataset')
        self.mask_paths = make_dataset(opt.mask_file)[0] if 3 in opt.mask_type else []
        if 3 in opt.mask_type and not self.mask_paths:
            raise ValueError('External mask_type=3 requires nonempty mask_file')
        if not opt.isTrain and self.mask_paths and opt.mask_pairing == 'strict':
            if len(self.img_paths) != len(self.mask_paths):
                raise ValueError('strict mask pairing requires equal numbers of images and masks')
        self.training_mask_paths = self.mask_paths
        self.mask_filter_config = None
        manifest = getattr(opt, 'mask_filter_manifest', '')
        if opt.isTrain and manifest:
            if set(opt.mask_type) != {3}:
                raise ValueError('Mask filtering requires external mask_type=3 only')
            from .mask_filter import load_mask_filter_manifest
            self.training_mask_paths, self.mask_filter_config = load_mask_filter_manifest(
                manifest, paths=self.mask_paths, size_wh=(opt.fineSize[1], opt.fineSize[0]))
        self.transform = get_transform(opt)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        seed = self.opt.seed + self.epoch * len(self) + index
        random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        try:
            path = self.img_paths[index]
            with Image.open(path) as source:
                image = self.transform(source.convert('RGB'))
            mask, mask_path = self.load_mask(image, index)
            return {'img': image, 'mask': mask, 'img_path': path, 'mask_path': mask_path}
        finally:
            random.setstate(py_state)
            torch.set_rng_state(torch_state)

    def load_mask(self, image, index):
        mask_type = random.choice(self.opt.mask_type)
        if mask_type != 3:
            generate = {0: task.center_mask, 1: task.random_regular_mask, 2: task.random_irregular_mask}
            return generate[mask_type](image), f'generated:{mask_type}'
        pool = self.training_mask_paths if self.opt.isTrain else self.mask_paths
        mask_index = random.randrange(len(pool)) if self.opt.isTrain else index % len(pool)
        path = pool[mask_index]
        size_wh = (image.shape[-1], image.shape[-2])
        if self.mask_filter_config and list(size_wh) != self.mask_filter_config['size_wh']:
            raise ValueError('Mask whitelist was computed for a different training resolution')
        valid = load_valid_region_mask(path, size_wh)
        return valid, path


class EpochSampler(Sampler):
    def __init__(self, dataset, seed, shuffle, epoch=0, start_index=0):
        self.dataset, self.seed, self.shuffle = dataset, seed, shuffle
        self.epoch, self.start_index = epoch, start_index

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = list(range(len(self.dataset)))
        return iter(indices[self.start_index:])

    def __len__(self):
        return max(0, len(self.dataset) - self.start_index)


def dataloader(opt, epoch=0, start_index=0):
    dataset = CreateDataset(opt)
    dataset.epoch = epoch
    sampler = EpochSampler(dataset, opt.seed, opt.isTrain and not opt.no_shuffle, epoch, start_index)
    return DataLoader(dataset, batch_size=opt.batchSize, sampler=sampler, num_workers=opt.nThreads,
                      generator=torch.Generator().manual_seed(opt.seed + epoch),
                      pin_memory=bool(opt.gpu_ids), drop_last=False)


def get_transform(opt):
    operations = []
    if opt.isTrain:
        if opt.resize_or_crop == 'resize':
            operations.append(transforms.Resize(opt.fineSize))
        elif opt.resize_or_crop == 'resize_and_crop':
            operations.append(transforms.Resize(opt.loadSize))
        if opt.resize_or_crop != 'resize':
            operations.append(transforms.RandomCrop(opt.fineSize))
        if not opt.no_augment:
            if not opt.no_flip:
                operations.append(transforms.RandomHorizontalFlip())
            if not opt.no_rotation:
                operations.append(transforms.RandomRotation(3))
    else:
        operations.append(transforms.Resize(opt.fineSize))
    return transforms.Compose(operations + [transforms.ToTensor()])
