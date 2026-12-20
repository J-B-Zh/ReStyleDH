import hashlib
from pathlib import Path
import re

import torch


SWIN_KEY = re.compile(r'^(encoder\.layers_down|decoder\.layers_up)\.\d+\.blocks\.\d+\.')


def module_digest(module):
    if module is None:
        return None
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def freeze_original_encoder_decoder(generator, train_decoder=False):
    if generator.io_architecture != 'original' or not generator.global_conv or not generator.dual_ffc:
        raise ValueError('Frozen encoder/decoder requires original IO, global convolutions and dual FFC')
    trainable = tuple(name for name in ('encoder_ffc_bridge','cgi','si','decoder_ffc_bridge')
                      if hasattr(generator, name))
    if train_decoder:
        trainable += ('decoder',)
    originally_trainable = {id(parameter) for parameter in generator.parameters() if parameter.requires_grad}
    generator.requires_grad_(False)
    for name in trainable:
        for parameter in getattr(generator, name).parameters():
            parameter.requires_grad_(id(parameter) in originally_trainable)
    generator.freeze_encoder_decoder = True
    generator.decoder_trainable = train_decoder
    generator.train(generator.training)
    counts = {name: sum(parameter.numel() for parameter in getattr(generator, name).parameters() if parameter.requires_grad)
              for name in trainable}
    return dict(trainable_modules=counts,
                frozen_parameters=sum(parameter.numel() for parameter in generator.parameters()
                                      if not parameter.requires_grad),
                trainable_parameters=sum(counts.values()), encoder_mode='eval',
                decoder_mode='train' if train_decoder else 'eval')


def initialize_original_encoder_decoder(generator, checkpoint):
    checkpoint = Path(checkpoint).resolve(strict=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    source = {key.removeprefix('module.'): value for key, value in state.items()
              if key.removeprefix('module.').startswith(('encoder.', 'decoder.'))}
    target = {key: value for key, value in generator.state_dict().items()
              if key.startswith(('encoder.', 'decoder.'))}
    missing = sorted(target.keys() - source.keys())
    extra = sorted(source.keys() - target.keys())
    mismatched = [key for key in target.keys() & source.keys()
                  if target[key].shape != source[key].shape or target[key].dtype != source[key].dtype]
    if not target or missing or extra or mismatched:
        raise ValueError(f'Original encoder/decoder mismatch: missing={missing}, extra={extra}, shape/dtype={mismatched}')
    with torch.no_grad():
        for key, value in target.items():
            value.copy_(source[key])
        if any(not torch.equal(value.detach().cpu(), source[key]) for key, value in target.items()):
            raise AssertionError('Complete encoder/decoder initialization was not exact')
    digest = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return dict(checkpoint=str(checkpoint), sha256=digest.hexdigest(), exact_copy_verified=True,
                counts={side: sum(key.startswith(side + '.') for key in target)
                        for side in ('encoder', 'decoder')},
                copied_keys=sorted(target), middle_tensors_loaded=0, optimizer_state_loaded=False)


def initialize_swin_blocks(generator, checkpoint):
    checkpoint = Path(checkpoint).resolve(strict=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(state, dict):
        raise ValueError('Expected an original generator state dictionary')
    if 'G' in state:
        state = state['G']
    source = {}
    for name, value in state.items():
        key = name.removeprefix('module.')
        if SWIN_KEY.match(key):
            if key in source or not isinstance(value, torch.Tensor):
                raise ValueError('Invalid or duplicate Swin tensor: ' + key)
            source[key] = value
    target = {key: value for key, value in generator.state_dict().items() if SWIN_KEY.match(key)}
    missing = sorted(target.keys() - source.keys())
    extra = sorted(source.keys() - target.keys())
    mismatched = [key for key in target.keys() & source.keys()
                  if target[key].shape != source[key].shape or target[key].dtype != source[key].dtype]
    if not target or missing or extra or mismatched:
        raise ValueError(f'Swin checkpoint mismatch: missing={missing}, extra={extra}, shape/dtype={mismatched}')
    with torch.no_grad():
        for key, value in target.items():
            value.copy_(source[key])
        if any(not torch.equal(value.detach().cpu(), source[key]) for key, value in target.items()):
            raise AssertionError('Swin initialization was not an exact copy')
    digest = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    parameters = dict(generator.named_parameters())
    counts = {}
    for side in ('encoder', 'decoder'):
        keys = [key for key in target if key.startswith(side + '.')]
        counts[side] = dict(tensors=len(keys), parameters=sum(key in parameters for key in keys),
                           parameter_elements=sum(parameters[key].numel() for key in keys if key in parameters))
    return dict(checkpoint=str(checkpoint), sha256=digest.hexdigest(), exact_copy_verified=True,
                scope='encoder.layers_down.*.blocks.* and decoder.layers_up.*.blocks.*',
                counts=counts, copied_keys=sorted(target), non_swin_tensors_loaded=0,
                optimizer_state_loaded=False)


def record_fresh_initialization(model, opt):
    if (model.start_epoch, model.sample_offset, model.global_step) != (0, 0, 0):
        raise ValueError('Fresh run inherited an epoch/sample cursor')
    if any(optimizer.state for optimizer in model.optimizers) or getattr(model, 'initialization_info', None):
        raise ValueError('Fresh run inherited optimizer states or warm-start provenance')
    info = dict(mode='fresh_start', seed=opt.seed, student_checkpoint=None,
                discriminator_checkpoint=None, auxiliary_checkpoint=None,
                student_initialization='constructor, including custom Swin; no pretrained student weights',
                frozen_assets=['Big-LaMa teacher', 'Inception-v3 style encoder', 'offline cave centers'])
    if getattr(opt, 'swin_init', ''):
        if not getattr(model, 'swin_initialization', None):
            raise ValueError('Swin initialization was requested but not applied')
        info.update(mode='fresh_selective_pretrained',
                    student_initialization='original Swin blocks and matching LaMa IO convolutions; fresh remaining modules',
                    swin=model.swin_initialization,
                    lama_stem=model.stem_initialization, lama_decoder=model.decoder_initialization,
                    fresh_modules=['encoder_ffc_bridge', 'cgi', 'si', 'decoder_ffc_bridge',
                                   'discriminator', 'encoder KD adapters', 'unmatched convolution adapters',
                                   'inter-stage residual convolution and fusion modules'],
                    fresh_module_sha256={name: module_digest(getattr(model.net_G, name))
                                         for name in ('encoder_ffc_bridge', 'cgi', 'si', 'decoder_ffc_bridge')
                                         if hasattr(model.net_G, name)},
                    discriminator_sha256=module_digest(model.net_D),
                    kd_adapters_sha256=module_digest(model.frequency_module),
                    training_state_reset=True)
    elif getattr(opt, 'encoder_decoder_init', ''):
        if not getattr(model, 'encoder_decoder_initialization', None):
            raise ValueError('Complete encoder/decoder initialization was requested but not applied')
        info.update(mode='fresh_frozen_original_io',
                    student_initialization='complete original encoder/decoder frozen; fresh FFC, CGI, SI, D and KD adapters',
                    encoder_decoder=model.encoder_decoder_initialization,
                    freeze_summary=model.freeze_summary,
                    fresh_modules=['encoder_ffc_bridge', 'cgi', 'si', 'decoder_ffc_bridge',
                                   'discriminator', 'encoder KD adapters'],
                    fresh_module_sha256={name: module_digest(getattr(model.net_G, name))
                                         for name in ('encoder_ffc_bridge', 'cgi', 'si', 'decoder_ffc_bridge')
                                         if hasattr(model.net_G, name)},
                    discriminator_sha256=module_digest(model.net_D),
                    kd_adapters_sha256=module_digest(model.frequency_module),
                    training_state_reset=True)
    if getattr(model, 'cgi_initialization', None):
        info['cgi_initialization'] = model.cgi_initialization
        info['fresh_modules'] = [name for name in info.get('fresh_modules', []) if name != 'cgi']
        info.get('fresh_module_sha256', {}).pop('cgi', None)
        info['pretrained_cgi_sha256'] = module_digest(model.net_G.cgi)
        info['student_initialization'] = 'original encoder/decoder and convolutional CGI; remaining middle modules initialized fresh'
    if getattr(model, 'frequency_module', None) is None:
        info['fresh_modules'] = [name for name in info.get('fresh_modules', []) if name != 'encoder KD adapters']
        info.pop('kd_adapters_sha256', None)
    if getattr(model.net_G, 'remove_si', False):
        info['mode'] = 'fresh_original_pretrained_no_si'
        info['fresh_modules'] = [name for name in info.get('fresh_modules', []) if name != 'si']
        info['removed_modules'] = ['SI', 'style retrieval', 'cave-center bank', 'CGI-to-SI skip']
        info['frozen_assets'] = ['original encoder/decoder', 'Inception-v3 style-loss encoder',
                                 'Big-LaMa visualization only']
    model.initialization_info = info
    return info
