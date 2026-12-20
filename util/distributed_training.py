import torch
from torch import nn
from torch.utils.data import Dataset, Sampler
from dataloader.data_loader import EpochSampler


class ShardedEpochSampler(Sampler):
    def __init__(self, dataset, seed, shuffle, epoch, start_index, rank, world_size):
        self.indices = list(EpochSampler(dataset, seed, shuffle, epoch, start_index))
        self.rank, self.world_size = rank, world_size

    def __iter__(self):
        for start in range(0, len(self.indices), self.world_size):
            offset = start + self.rank
            yield self.indices[min(offset, len(self.indices)-1)], offset < len(self.indices)

    def __len__(self):
        return (len(self.indices) + self.world_size-1)//self.world_size


class WeightedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        index, valid = item
        return dict(self.dataset[index], ddp_valid=valid)


def prepare_joint_trainables(controller):
    joint=JointTrainables(controller)
    before={name:id(parameter) for name,parameter in joint.named_parameters()}
    joint=nn.SyncBatchNorm.convert_sync_batchnorm(joint)
    if {name:id(parameter) for name,parameter in joint.named_parameters()}!=before:
        raise RuntimeError('SyncBatchNorm conversion changed optimizer parameter identities')
    return joint


def set_ddp_train_mode(joint, real_count, world_size):
    joint.train()
    if real_count<world_size:
        for module in joint.modules():
            if isinstance(module,nn.SyncBatchNorm):module.eval()


class JointTrainables(nn.Module):
    def __init__(self, controller):
        super().__init__()
        self.generator = controller.net_G
        self.discriminator = controller.net_D
        self.discriminator.requires_grad_(True)
        if controller.frequency_enabled:
            self.frequency = controller.frequency_module
        for parameter in self.parameters():
            if parameter.requires_grad and any(size == 1 for size in parameter.shape):
                parameter.register_hook(lambda gradient: gradient.clone(memory_format=torch.contiguous_format))
        self.controller = controller

    def forward(self, data):
        self.controller.frequency_stats = {}
        self.controller.kd_valid_queries = 0
        return self.controller.compute_microbatch_losses(data)
