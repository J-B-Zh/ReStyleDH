import hashlib
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .base_model import BaseModel
from . import network
from .restyle import ReStyleGenerator
from .semantic_teacher import DinoV2Teacher, semantic_distillation
from .frequency_kd import FrequencyDistillation
from .dual_ffc_kd import DualFFCDistillation
from .feature_structure_kd import LamaFeatureTeacher, relation_loss, decoder_loss
from .style_reference import FrozenStyleEncoder, CaveReferenceRetriever, gram_style_loss
from .cave_centers import CaveStyleCenters
from util.checkpoint import SCHEMA, atomic_save, load_bundle, random_state, restore_random_state
from util.util import tensor2im
from util.kd_migration import encoder_only_resume_state, validate_encoder_only_kd
from util.graph_migration import migrate_dense_graph, validate_dense_graph_change, migrate_cgi_policy, migrate_spatial_cgi


class attention(BaseModel):
    @staticmethod
    def modify_options(parser, is_train=True):
        parser.add_argument('--base_channels', type=int, default=96)
        parser.add_argument('--swin_depths', type=int, nargs=4, default=[2, 2, 2, 2])
        parser.add_argument('--graph_topk', type=int, default=8, help='Number of top-k graph neighbors')
        parser.add_argument('--graph_context_candidates', choices=['intact', 'all'], default='intact',
                            help='CGI candidates; all includes damaged nodes and each query itself')
        parser.add_argument('--graph_neighbor_ratio', type=float, default=None,
                            help='Select floor(ratio * total image nodes), minimum 1; overrides graph_topk')
        parser.add_argument('--graph_node_size', type=int, choices=[32,256], default=256,
                            help='32: feature-cell nodes; 256: image-tile nodes, pooled or spatial according to representation')
        parser.add_argument('--graph_node_representation', choices=['vector', 'spatial_patch', 'conv_node'], default='vector',
                            help='spatial_patch: retain each 256 tile as Cx8x8; flatten only for cosine similarity')
        parser.add_argument('--tile_batch_size', type=int, default=16)
        parser.add_argument('--io_architecture', choices=['patchify', 'lama_conv', 'original'], default='patchify')
        parser.add_argument('--remove_encoder_ffc', action='store_true',
                            help='Remove all four stage FFCs, the encoder bridge and its KD adapters/loss')
        parser.add_argument('--global_conv', action='store_true',
                            help='Join all image tiles for encoder/decoder convolutions; Swin remains tile-batched')
        parser.add_argument('--dual_ffc', action='store_true', help='Two student FFCs after Encoder and two after SI')
        parser.add_argument('--ffc_pair_skip', action='store_true',
                            help='Add Encoder FFC2/FFC1 features to Decoder FFC1/FFC2 outputs, respectively')
        parser.add_argument('--ffc_bridge_dim', type=int, default=128)
        parser.add_argument('--encoder_stage_ffc', action='store_true',
                            help='One whole-image FFC residual block after each of the four encoder Swin stages')
        parser.add_argument('--encoder_stage_ffc_dims', type=int, nargs=4, default=[32,64,64,128],
                            help='Internal FFC widths for encoder stages 1 through 4; positive multiples of 8')
        parser.add_argument('--style_mode', choices=['reference','cave_center_global','none'], default='reference')
        parser.add_argument('--remove_si', action='store_true',
                            help='Remove SI parameters, style retrieval, center routing and CGI-to-SI skip')
        parser.add_argument('--style_center_bank', default='')
        parser.add_argument('--style_center_temperature', type=float, default=.07)
        parser.add_argument('--style_center_aggregation_divisor', type=float, default=1.,
                            help='Multiply each weighted center by 1/divisor before summation; 36 for the 36-center mean')
        parser.add_argument('--cgi_si_skip', action='store_true',
                            help='Add CGI output explicitly to the gated SI output before the decoder FFC pair')
        parser.add_argument('--no_activation_checkpointing', action='store_true')
        parser.add_argument('--dino_arch', default='dinov2_vits14')
        parser.add_argument('--teacher_channels', type=int, default=384,
                            help='Must match local DINO model: ViT-S=384, B=768, L=1024')
        if is_train:
            parser.add_argument('--lambda_enc_feature', type=float, default=1.)
            parser.add_argument('--lambda_dec_feature', type=float, default=.5)
            parser.add_argument('--decoder_distillation', choices=['frequency','feature','none','structure_relation'], default='frequency')
            parser.add_argument('--lambda_dec_structure', type=float, default=.25)
            parser.add_argument('--lambda_dec_relation', type=float, default=.1)
            parser.add_argument('--decoder_structure_boundary', type=int, default=32,
                                help='Hole-boundary dilation radius in input pixels for pre-decoder structure KD')
            parser.add_argument('--decoder_relation_grid', type=int, default=16)
            parser.add_argument('--decoder_relation_temperature', type=float, default=.1)
            parser.add_argument('--discriminator_lr_scale', type=float, default=1.)
            parser.add_argument('--dual_ffc_warmup_steps', type=int, default=500)
            parser.add_argument('--frequency_kd', action='store_true')
            parser.add_argument('--frequency_mode', choices=['prompt', 'uniform', 'fixed'], default='prompt')
            parser.add_argument('--frequency_ffc_block', type=int, default=17)
            parser.add_argument('--frequency_dim', type=int, default=128)
            parser.add_argument('--frequency_levels', type=int, default=2)
            parser.add_argument('--frequency_prompts', type=int, default=1)
            parser.add_argument('--frequency_fixed_bands', nargs='+', choices=['LL','LH','HL','HH'], default=['LL'])
            parser.add_argument('--frequency_ratio', type=float, default=.4)
            parser.add_argument('--frequency_distance', choices=['l1','smooth_l1'], default='smooth_l1')
            parser.add_argument('--frequency_boundary', type=int, default=5)
            parser.add_argument('--frequency_joint_mask_grad', action='store_true', help='Ablation: allow KD gradients into Prompt')
            parser.add_argument('--lambda_freq_kd', type=float, default=1.)
            parser.add_argument('--lambda_freq_structure', type=float, default=1.)
            parser.add_argument('--lambda_freq_budget', type=float, default=.01)
            parser.add_argument('--lambda_freq_diversity', type=float, default=0.)
            parser.add_argument('--lama_relation_kd' , action='store_true')
            parser.add_argument('--lama_decoder_kd', action='store_true')
            parser.add_argument('--lambda_lama_relation', type=float, default=1.)
            parser.add_argument('--lambda_lama_decoder', type=float, default=1.)
            parser.add_argument('--lama_teacher_dir', default='./external/weights/big-lama')
            parser.add_argument('--lama_ffc_blocks', type=int, nargs='+', default=[5, 11, 17])
            parser.add_argument('--lama_decoder_stages', type=int, nargs='+', default=[0, 1])
            parser.add_argument('--student_decoder_stages', type=int, nargs='+', default=[1, 2])
            parser.add_argument('--relation_teacher_temperature', type=float, default=.1)
            parser.add_argument('--relation_student_temperature', type=float, default=1.)
            parser.add_argument('--lama_kd_warmup_steps', type=int, default=500)
            parser.add_argument('--lama_boundary', type=int, default=5)
            parser.add_argument('--dino_repo', default='', help='Required only when lambda_dist > 0: local DINO-v2 hub source')
            parser.add_argument('--dino_weights', default='', help='Required only when lambda_dist > 0: pretrained DINO-v2 weights')
            parser.add_argument('--distill_temperature', type=float, default=1.0, help='Semantic distillation temperature')
            parser.add_argument('--lambda_rec', type=float, default=20.)
            parser.add_argument('--lambda_adv', type=float, default=1.)
            parser.add_argument('--lambda_style', type=float, default=200.)
            parser.add_argument('--lambda_dist', type=float, default=1., help='Semantic distillation loss weight')
        return parser

    def __init__(self, opt):
        super().__init__(opt)
        self.device = torch.device(f'cuda:{opt.gpu_ids[0]}' if opt.gpu_ids else 'cpu')
        self.loss_names = ['rec', 'adv', 'style', 'dist', 'img_d', 'total']
        self.no_distillation = self.isTrain and getattr(opt, 'no_distillation', False)
        if self.no_distillation:
            names = ('lambda_dist','lambda_enc_feature','lambda_dec_feature','lambda_dec_structure',
                     'lambda_dec_relation','lambda_freq_kd','lambda_freq_structure','lambda_freq_budget',
                     'lambda_freq_diversity','lambda_lama_relation','lambda_lama_decoder')
            if any(getattr(opt, name) != 0 for name in names) or any(getattr(opt, name) for name in (
                    'frequency_kd','lama_relation_kd','lama_decoder_kd')):
                raise ValueError('--no_distillation requires every KD weight and switch to be disabled')
            self.loss_names = ['rec', 'adv', 'style', 'img_d', 'total']
        if self.isTrain and opt.lambda_rec == 0:
            self.loss_names.remove('rec')
        self.visual_names = ['img_m', 'img_truth', 'img_out', 'img_g', 'mask']
        self.model_names = ['G', 'D'] if self.isTrain else ['G']
        self.remove_si = getattr(opt, 'remove_si', False)
        if self.remove_si != (opt.style_mode == 'none') or (self.remove_si and opt.cgi_si_skip):
            raise ValueError('Removed SI requires style_mode=none and disabled CGI-to-SI skip')
        if opt.tile_batch_size < 1 or min(opt.swin_depths) < 1:
            raise ValueError('tile_batch_size and Swin depths must be positive')
        self.encoder_distillation = not getattr(opt, 'remove_encoder_ffc', False)
        if not self.encoder_distillation:
            if getattr(opt, 'encoder_stage_ffc', False):
                raise ValueError('Removing encoder FFC requires encoder_stage_ffc=False')
            if self.isTrain and opt.lambda_enc_feature != 0:
                raise ValueError('Removed encoder FFC requires lambda_enc_feature=0')
        if getattr(opt, 'encoder_stage_ffc', False):
            if not getattr(opt, 'global_conv', False):
                raise ValueError('--encoder_stage_ffc requires --global_conv for whole-image fusion')
            widths = opt.encoder_stage_ffc_dims
            if len(widths) != 4 or any(width < 8 or width % 8 for width in widths):
                raise ValueError('--encoder_stage_ffc_dims requires four positive multiples of 8')
        self.mask_filter_config = None
        if self.isTrain and getattr(opt, 'mask_filter_manifest', ''):
            if set(opt.mask_type) != {3}:
                raise ValueError('Mask filtering requires external mask_type=3 only')
            from dataloader.mask_filter import load_mask_filter_manifest
            _, self.mask_filter_config = load_mask_filter_manifest(
                opt.mask_filter_manifest, size_wh=(opt.fineSize[1], opt.fineSize[0]))
        self.semantic_kd = self.isTrain and opt.lambda_dist > 0
        self.teacher = None
        self.lama_teacher = None
        self.lama_teacher_display_only = False
        self.relation_kd = self.isTrain and getattr(opt, 'lama_relation_kd', False) and opt.lambda_lama_relation > 0
        self.decoder_kd = self.isTrain and getattr(opt, 'lama_decoder_kd', False) and opt.lambda_lama_decoder > 0
        self.feature_kd = self.relation_kd or self.decoder_kd
        self.frequency_module = None
        self.feature_only_kd = self.isTrain and getattr(opt,'dual_ffc',False) and opt.decoder_distillation in ('feature','none','structure_relation')
        self.decoder_structure_kd = self.isTrain and getattr(opt, 'dual_ffc', False) and opt.decoder_distillation == 'structure_relation'
        self.kd_metrics_filename = 'feature_metrics.jsonl' if self.feature_only_kd else 'frequency_metrics.jsonl'
        self.frequency_enabled = self.isTrain and getattr(opt, 'frequency_kd', False) and any(
            getattr(opt, k) > 0 for k in ('lambda_freq_kd','lambda_freq_structure','lambda_freq_budget','lambda_freq_diversity'))
        if self.isTrain and getattr(opt, 'dual_ffc', False):
            if opt.decoder_distillation=='none' and opt.lambda_dec_feature!=0:
                raise ValueError('Disabled decoder distillation requires lambda_dec_feature=0')
            if opt.lambda_enc_feature < 0 or opt.dual_ffc_warmup_steps < 0:
                raise ValueError('Dual FFC weights/warmup must be nonnegative')
            self.frequency_enabled = self.frequency_enabled or opt.lambda_enc_feature > 0
            if self.feature_only_kd:
                if opt.lambda_dec_feature < 0:raise ValueError('Decoder feature weight must be nonnegative')
                self.frequency_enabled = opt.lambda_enc_feature > 0 or opt.lambda_dec_feature > 0
            if self.decoder_structure_kd:
                if opt.lambda_dec_feature != 0:
                    raise ValueError('Structure/relation KD requires lambda_dec_feature=0')
                if (not all(math.isfinite(value) for value in (opt.lambda_dec_structure, opt.lambda_dec_relation))
                        or min(opt.lambda_dec_structure, opt.lambda_dec_relation, opt.decoder_structure_boundary) < 0):
                    raise ValueError('Decoder structure/relation weights and boundary must be nonnegative')
                if (opt.decoder_relation_grid < 1 or not math.isfinite(opt.decoder_relation_temperature)
                        or opt.decoder_relation_temperature <= 0):
                    raise ValueError('Decoder relation grid and temperature must be positive')
                self.frequency_enabled = any(value > 0 for value in (
                    opt.lambda_enc_feature, opt.lambda_dec_structure, opt.lambda_dec_relation))
        if self.isTrain and any(getattr(opt,k) < 0 for k in ('lambda_freq_kd','lambda_freq_structure','lambda_freq_budget','lambda_freq_diversity')):
            raise ValueError('Frequency weights must be nonnegative')
        if self.frequency_enabled and self.feature_kd:
            raise ValueError('Frequency KD is exclusive with previous relation/decoder KD; disable those flags')
        if self.frequency_enabled:
            if self.feature_only_kd:
                self.loss_names += (['enc_feature'] if self.encoder_distillation else [])+(['dec_feature'] if opt.decoder_distillation=='feature' else [])
                if self.decoder_structure_kd:
                    self.loss_names += ['dec_structure', 'dec_relation']
            else:
                self.loss_names += ['freq_kd','freq_structure','freq_budget','freq_diversity']
                if getattr(opt, 'dual_ffc', False) and self.encoder_distillation:self.loss_names.append('enc_feature')
        if self.relation_kd:
            self.loss_names.append('lama_relation')
        if self.decoder_kd:
            self.loss_names.append('lama_decoder')
        if self.isTrain:
            if opt.epochs < 1 or opt.micro_batch_size < 1 or opt.lr <= 0 or opt.distill_temperature <= 0 or opt.discriminator_lr_scale <= 0:
                raise ValueError('epochs, micro_batch_size, lr and distill_temperature must be positive')
            if opt.lambda_dist < 0:
                raise ValueError('lambda_dist must be nonnegative; use 0 to disable DINO')
            if not math.isfinite(opt.lambda_rec) or opt.lambda_rec < 0:
                raise ValueError('Reconstruction weight must be finite and nonnegative; zero removes its computation')
            if any(getattr(opt, name) <= 0 for name in ('lambda_adv', 'lambda_style')):
                raise ValueError('Adversarial and style weights must be positive')
            if self.semantic_kd:
                if not opt.dino_repo or not opt.dino_weights:
                    raise ValueError('Fill --dino_repo and --dino_weights when lambda_dist > 0')
                self.teacher = DinoV2Teacher(opt.dino_repo, opt.dino_weights, opt.dino_arch).to(self.device)
                if self.teacher.channels != opt.teacher_channels:
                    raise ValueError(f'--teacher_channels must be {self.teacher.channels} for {opt.dino_arch}')
        self.style_encoder = FrozenStyleEncoder(opt.weights_path).to(self.device)
        self.center_style = opt.style_mode == 'cave_center_global'
        self.style_centers = None
        self.center_weights = None
        if self.remove_si:
            self.retriever = None
        elif self.center_style:
            if not opt.style_center_bank or opt.style_center_temperature <= 0:
                raise ValueError('Center style requires a bank and positive temperature')
            if opt.reference_exclude_file:
                raise ValueError('Build an explicitly excluded center bank before enabling reference exclusions')
            self.style_centers = CaveStyleCenters(opt.style_center_bank,self.style_encoder.signature,
                aggregation_divisor=opt.style_center_aggregation_divisor).to(self.device)
            self.center_bank_hash = hashlib.sha256(Path(opt.style_center_bank).read_bytes()).hexdigest()
            self.retriever = None
        else:
            self.retriever = CaveReferenceRetriever(self.style_encoder, opt.feature_file, opt.cave_file,
                                                    opt.reference_exclude_file)
        self.generator_config = dict(base_channels=opt.base_channels, depths=tuple(opt.swin_depths),
                                     graph_topk=opt.graph_topk, graph_node_size=opt.graph_node_size,
                                     teacher_channels=opt.teacher_channels,
                                     graph_layout='feature_grid_v1' if opt.graph_node_size==32 else 'tiles256_v2')
        if opt.graph_node_representation == 'spatial_patch':
            self.generator_config.update(graph_node_representation='spatial_patch', graph_layout='tiles256_spatial_v1')
        elif opt.graph_node_representation == 'conv_node':
            self.generator_config.update(graph_node_representation='conv_node', graph_layout='tiles256_conv1_v1')
        if opt.graph_context_candidates != 'intact' or opt.graph_neighbor_ratio is not None:
            self.generator_config.update(graph_context_candidates=opt.graph_context_candidates,
                                         graph_neighbor_ratio=opt.graph_neighbor_ratio)
        if getattr(opt, 'global_conv', False):
            self.generator_config['global_conv'] = True
        if getattr(opt, 'dual_ffc', False):
            self.generator_config.update(dual_ffc=True, ffc_bridge_dim=opt.ffc_bridge_dim)
        if getattr(opt, 'ffc_pair_skip', False):
            self.generator_config['ffc_pair_skip'] = True
        if getattr(opt, 'encoder_stage_ffc', False):
            self.generator_config.update(encoder_stage_ffc=True,
                encoder_stage_ffc_dims=list(opt.encoder_stage_ffc_dims))
        if self.center_style:
            self.generator_config['style_mode'] = opt.style_mode
        if self.remove_si:
            self.generator_config.update(remove_si=True, style_mode='none')
        if getattr(opt, 'cgi_si_skip', False):
            self.generator_config['cgi_si_skip'] = True
        if opt.io_architecture != 'patchify':
            self.generator_config['io_architecture'] = opt.io_architecture
        if opt.remove_encoder_ffc:
            self.generator_config['remove_encoder_ffc'] = True
        self.net_G = ReStyleGenerator(**self.generator_config, tile_batch_size=opt.tile_batch_size,
                                     activation_checkpointing=not opt.no_activation_checkpointing).to(self.device)
        if self.isTrain and getattr(opt, 'freeze_encoder_decoder', False):
            from util.selective_initialization import freeze_original_encoder_decoder
            self.freeze_summary = freeze_original_encoder_decoder(self.net_G,
                train_decoder=getattr(opt,'train_decoder',False))
        if self.frequency_enabled:
            with torch.random.fork_rng(devices=[self.device.index] if self.device.type == 'cuda' else []):
                blocks = (([0,1] if opt.decoder_distillation=='none' else [0,1,16,17])
                          if self.encoder_distillation else [16,17]) if getattr(opt, 'dual_ffc', False) else [opt.frequency_ffc_block]
                self.lama_teacher = LamaFeatureTeacher(opt.lama_teacher_dir, blocks, [0]).to(self.device)
                kwargs = dict(levels=opt.frequency_levels, num_prompts=opt.frequency_prompts,
                    mode=opt.frequency_mode, fixed_bands=opt.frequency_fixed_bands,
                    detach_prompt=not opt.frequency_joint_mask_grad, ratio=opt.frequency_ratio,
                    distance=opt.frequency_distance, boundary=opt.frequency_boundary)
                if self.decoder_structure_kd:
                    kwargs.update(decoder_structure_boundary=opt.decoder_structure_boundary,
                                  decoder_relation_grid=opt.decoder_relation_grid,
                                  decoder_relation_temperature=opt.decoder_relation_temperature)
                if getattr(opt, 'dual_ffc', False):
                    self.frequency_module = DualFFCDistillation(opt.ffc_bridge_dim,self.lama_teacher.ffc_channels,
                        frequency_dim=opt.frequency_dim,decoder_distillation=opt.decoder_distillation,
                        encoder_distillation=self.encoder_distillation,**kwargs).to(self.device)
                else:
                    self.frequency_module = FrequencyDistillation(self.lama_teacher.ffc_channels,opt.base_channels*8,
                        dim=opt.frequency_dim,**kwargs).to(self.device)
        if self.isTrain and getattr(opt, 'display_lama', False) and self.lama_teacher is None:
            if not self.no_distillation:
                raise ValueError('--display_lama requires an active LaMa feature/frequency teacher')
            with torch.random.fork_rng(devices=[self.device.index] if self.device.type == 'cuda' else []):
                self.lama_teacher = LamaFeatureTeacher(opt.lama_teacher_dir, [0,1], [0]).to(self.device)
            self.lama_teacher_display_only = True
        if self.isTrain and opt.io_architecture == 'lama_conv':
            if self.lama_teacher is None:
                raise ValueError('LaMa convolutional stem initialization requires an active LaMa teacher')
            self.stem_initialization = self.net_G.encoder.patch_embed.initialize_from_lama(self.lama_teacher.generator)
            self.decoder_initialization = self.net_G.decoder.output.initialize_from_lama(self.lama_teacher.generator)
        self.start_epoch, self.sample_offset, self.global_step = 0, 0, 0
        self.kd_start_step = 0
        self.data_fingerprint = None
        if self.isTrain:
            self.net_D = network.ResDiscriminator(ndf=32, img_f=128, layers=5).to(self.device)
            trainable_generator = [parameter for parameter in self.net_G.parameters() if parameter.requires_grad]
            generator_parameters = ([{'params': trainable_generator, 'name': 'student'}] + self.frequency_module.parameter_groups()
                                    if self.frequency_enabled else
                                    [{'params': trainable_generator, 'name': 'student'}] if self.no_distillation
                                    else trainable_generator)
            self.optimizer_G = torch.optim.AdamW(generator_parameters, lr=opt.lr,
                                                  betas=(.9, .999), weight_decay=opt.weight_decay)
            self.optimizer_D = torch.optim.AdamW(self.net_D.parameters(), lr=opt.lr*opt.discriminator_lr_scale,
                                                  betas=(.9, .999), weight_decay=opt.weight_decay)
            self.optimizers = [self.optimizer_G, self.optimizer_D]
            self.schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs)
                               for optimizer in self.optimizers]
            self.teacher_hash = hashlib.sha256(Path(opt.dino_weights).read_bytes()).hexdigest() if self.semantic_kd else 'dino-disabled'
        if self.isTrain:
            if min(opt.lambda_lama_relation, opt.lambda_lama_decoder, opt.lama_kd_warmup_steps, opt.lama_boundary) < 0:
                raise ValueError('LaMa weights, warmup, and boundary must be nonnegative')
            if min(opt.relation_teacher_temperature, opt.relation_student_temperature) <= 0:
                raise ValueError('Relation temperatures must be positive')
            for values in (opt.lama_ffc_blocks, opt.lama_decoder_stages, opt.student_decoder_stages):
                if not values or values != sorted(set(values)):
                    raise ValueError('Feature stages must be nonempty, sorted and unique')
            if self.decoder_kd and (len(opt.student_decoder_stages) != len(opt.lama_decoder_stages)
                                    or any(i not in (0, 1, 2) for i in opt.student_decoder_stages)):
                raise ValueError('Align intermediate student decoder stages with teacher stages')
        if self.feature_kd:
            with torch.random.fork_rng(devices=[self.device.index] if self.device.type == 'cuda' else []):
                self.lama_teacher = LamaFeatureTeacher(opt.lama_teacher_dir, opt.lama_ffc_blocks,
                                                       opt.lama_decoder_stages).to(self.device)
        if not self.isTrain or opt.continue_train:
            self.load_networks(opt.which_iter)
        elif getattr(opt,'warm_start',''):
            self.initialize_center_style(opt.warm_start)
        elif getattr(opt, 'init_from', ''):
            self.initialize_dual_ffc(opt.init_from)
        elif self.isTrain and getattr(opt, 'swin_init', ''):
            from util.selective_initialization import initialize_swin_blocks
            if not opt.fresh_start or opt.io_architecture != 'lama_conv':
                raise ValueError('Selective Swin initialization requires a fresh LaMa-convolution experiment')
            self.swin_initialization = initialize_swin_blocks(self.net_G, opt.swin_init)
            print('Loaded original Swin blocks exactly: ' + str(self.swin_initialization['counts']), flush=True)
        elif self.isTrain and getattr(opt, 'encoder_decoder_init', ''):
            from util.selective_initialization import initialize_original_encoder_decoder
            self.encoder_decoder_initialization = initialize_original_encoder_decoder(
                self.net_G, opt.encoder_decoder_init)
            print('Loaded complete original encoder/decoder exactly: ' +
                  str(self.encoder_decoder_initialization['counts']), flush=True)
            print('Frozen original encoder/decoder; trainable middle modules: ' +
                  str(self.freeze_summary), flush=True)
        if self.isTrain and getattr(opt, 'cgi_init', ''):
            self.cgi_initialization = self.net_G.cgi.initialize_from_original(opt.cgi_init)
            print('Loaded original convolutional CGI exactly: ' + str(self.cgi_initialization), flush=True)

    def set_input(self, data):
        self.data = data
        self.image_paths = list(data['img_path'])
        self.img_truth = data['img'].to(self.device, non_blocking=True) * 2 - 1
        self.mask = data['mask'].to(self.device, non_blocking=True)
        self.img_m = self.mask * self.img_truth

    def forward(self):
        if self.remove_si:
            reference_style = None
            self.reference_paths = ['SI_removed'] * len(self.image_paths)
        elif self.center_style:
            with torch.no_grad():
                query = self.style_encoder.global_features(self.img_m)
                reference_style,self.center_weights = self.style_centers(query,self.opt.style_center_temperature)
            self.reference_paths = ['weighted_all_cave_centers'] * len(self.image_paths)
        else:
            references, self.reference_paths = self.retriever(self.img_m, self.image_paths)
            with torch.no_grad():
                reference_style = self.style_encoder(references)[-1]
        if self.frequency_enabled:
            self.img_g, self.semantic, self.kd_features = self.net_G(
                self.img_m, self.mask, reference_style, return_cgi_features=True,
                **(dict(return_ffc_features=True) if getattr(self.opt,'dual_ffc',False) else {}))
        elif self.feature_kd:
            self.img_g, self.semantic, self.kd_features = self.net_G(
                self.img_m, self.mask, reference_style, return_relations=self.relation_kd,
                decoder_stages=tuple(self.opt.student_decoder_stages) if self.decoder_kd else ())
        else:
            self.img_g, self.semantic = self.net_G(self.img_m, self.mask, reference_style)
        if not torch.isfinite(self.img_g).all():
            raise FloatingPointError('Non-finite generated image')
        self.img_out = (1 - self.mask) * self.img_g.detach() + self.mask * self.img_truth

    def compute_microbatch_losses(self, data, weight=1., backward_discriminator=False):
        self.set_input(data)
        self.forward()
        self.net_D.requires_grad_(True)
        real = self.net_D(self.img_truth)
        fake = self.net_D(self.img_g.detach())
        d_loss = .5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake)))
        if backward_discriminator:
            (d_loss * weight).backward()
        self.net_D.requires_grad_(False)
        fake = self.net_D(self.img_g)
        losses = {}
        if self.opt.lambda_rec > 0:
            losses['rec'] = F.l1_loss(self.img_g, self.img_truth) * self.opt.lambda_rec
        losses['adv'] = F.mse_loss(fake, torch.ones_like(fake)) * self.opt.lambda_adv
        with torch.no_grad():
            target_features = self.style_encoder(self.img_truth)
            if self.semantic_kd:
                teacher_features = self.teacher(self.img_truth)
        losses['style'] = gram_style_loss(self.style_encoder(self.img_g), target_features) * self.opt.lambda_style
        if not self.no_distillation:
            losses['dist'] = (semantic_distillation(self.semantic, teacher_features,
                                self.opt.distill_temperature) * self.opt.lambda_dist
                              if self.semantic_kd else self.img_g.new_zeros(()))
        if self.feature_kd:
            features = self.lama_teacher(self.img_truth, self.mask,
                grid=self.kd_features['grid'] if self.relation_kd else None,
                decoder_sizes=[f.shape[-2:] for f in self.kd_features['decoder']])
            ramp = min(1., (self.global_step + 1) / max(1, self.opt.lama_kd_warmup_steps))
            if self.relation_kd:
                loss, rows = relation_loss(self.kd_features['relations'], features['relations'], self.semantic,
                    self.opt.relation_teacher_temperature, self.opt.relation_student_temperature)
                losses['lama_relation'] = loss * self.opt.lambda_lama_relation * ramp
                self.kd_valid_queries += rows
            if self.decoder_kd:
                losses['lama_decoder'] = decoder_loss(self.kd_features['decoder'], features['decoder'],
                    self.mask, self.opt.lama_boundary) * self.opt.lambda_lama_decoder * ramp
        if self.frequency_enabled:
            if getattr(self.opt,'dual_ffc',False):
                teacher_ffc = self.lama_teacher.forward_ffc_layers(self.img_truth,self.mask)
                freq_losses = self.frequency_module(teacher_ffc,self.kd_features,self.img_truth,self.mask)
                ramp = min(1., (self.global_step-self.kd_start_step+1)/max(1,self.opt.dual_ffc_warmup_steps))
            else:
                teacher_ffc = self.lama_teacher.forward_ffc(self.img_truth, self.mask)
                freq_losses = self.frequency_module(teacher_ffc, self.kd_features['cgi'], self.img_truth, self.mask)
                ramp = 1.
            for name, loss in freq_losses.items():
                coefficient = getattr(self.opt, 'lambda_' + name)
                effective_ramp = 1. if self.feature_only_kd and name=='enc_feature' else ramp
                losses[name] = loss * coefficient * effective_ramp if coefficient > 0 else loss.detach() * 0.
            if self.decoder_structure_kd:
                self.frequency_stats['decoder/warmup'] = self.frequency_stats.get('decoder/warmup', 0.) + ramp * weight
            for key, value in self.frequency_module.last_stats.items():
                if key == 'selection_min':
                    self.frequency_stats[key] = min(self.frequency_stats.get(key, 1.), float(value))
                elif key in ('selection_max', 'collapse_extreme'):
                    self.frequency_stats[key] = max(self.frequency_stats.get(key, 0.), float(value))
                else:
                    self.frequency_stats[key] = self.frequency_stats.get(key, 0.) + float(value) * weight
        if self.center_style:
            weights=self.center_weights.detach()
            entropy=-(weights*weights.clamp_min(1e-12).log()).sum(1)
            cave_weights=self.style_centers.cave_weights(weights)
            cave_entropy=-(cave_weights*cave_weights.clamp_min(1e-12).log()).sum(1)
            diagnostics={'entropy':entropy.mean(), 'max_weight':weights.max(1).values.mean(),
                         'effective_centers':entropy.exp().mean(),'effective_caves':cave_entropy.exp().mean()}
            diagnostics.update({cave:cave_weights[:,index].mean() for index,cave in enumerate(self.style_centers.caves)})
            for name,value in diagnostics.items():
                key='center/'+name
                self.frequency_stats[key]=self.frequency_stats.get(key,0.)+float(value)*weight
            for index,name in enumerate(self.style_centers.center_names):
                key='center_cluster/'+name
                self.frequency_stats[key]=self.frequency_stats.get(key,0.)+float(weights[:,index].mean())*weight
        graph=getattr(self.net_G,'cgi',None)
        if graph is not None and hasattr(graph,'last_grid'):
            grid=graph.last_grid;counts=graph.last_node_counts
            diagnostics={'nodes':grid[0]*grid[1],
                         'damaged':sum(x['damaged'] for x in counts)/len(counts),
                         'context':sum(x['context'] for x in counts)/len(counts)}
            neighbors = getattr(graph, 'last_neighbor_counts', None)
            if neighbors:
                diagnostics['candidates'] = sum(x['candidates'] for x in neighbors)/len(neighbors)
                diagnostics['selected_neighbors'] = sum(x['selected'] for x in neighbors)/len(neighbors)
            for key,value in diagnostics.items():
                name='graph/'+key
                self.frequency_stats[name]=self.frequency_stats.get(name,0.)+value*weight
        if self.mask_filter_config is not None:
            name = 'mask/hole_ratio'
            ratio = float((1 - self.mask[:, :1]).mean())
            self.frequency_stats[name] = self.frequency_stats.get(name, 0.) + ratio * weight
        losses['total'] = sum(losses.values())
        if not all(torch.isfinite(value).all() for value in (*losses.values(), d_loss)):
            raise FloatingPointError('Non-finite loss; optimizer step cancelled')
        self.net_D.requires_grad_(True)
        losses['img_d'] = d_loss
        return losses

    def optimize_parameters(self):
        self.kd_valid_queries = 0
        self.frequency_stats = {}
        batch = self.data
        batch_size = len(batch['img'])
        totals = {name: 0.0 for name in self.loss_names}
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        self.net_G.train()
        self.net_D.train()
        for start in range(0, batch_size, self.opt.micro_batch_size):
            end = min(start + self.opt.micro_batch_size, batch_size)
            data = {key: value[start:end] for key, value in batch.items()}
            weight = (end - start) / batch_size
            losses = self.compute_microbatch_losses(data, weight, backward_discriminator=True)
            (losses['total'] * weight).backward()
            if self.feature_kd or self.frequency_enabled:
                self.kd_features = None
            for name, value in losses.items():
                totals[name] += value.detach().item() * weight
        self.net_D.requires_grad_(True)
        for net in ((self.net_G, self.net_D, self.frequency_module) if self.frequency_enabled else (self.net_G, self.net_D)):
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise FloatingPointError('Non-finite gradients; optimizer step cancelled')
        self.optimizer_D.step()
        self.optimizer_G.step()
        for name, value in totals.items():
            setattr(self, 'loss_' + name, torch.tensor(value))
        self.img_g = self.img_g.detach()
        self.semantic = self.semantic.detach()

    def visualization_metadata(self):
        info=dict(images=self.image_paths,masks=list(self.data.get('mask_path',[])),
                  decoder_distillation=self.opt.decoder_distillation,
                  active_losses=self.loss_names,lama_teacher=self.opt.lama_teacher_dir,
                  cgi_grid=list(self.net_G.cgi.last_grid),cgi_node_counts=self.net_G.cgi.last_node_counts)
        info.update(io_architecture=self.opt.io_architecture, encoder_ffc_enabled=self.encoder_distillation)
        info.update(distillation_disabled=self.no_distillation,
                    lama_teacher_display_only=self.lama_teacher_display_only)
        info.update(si_removed=self.remove_si, style_reference_used=not self.remove_si)
        info.update(cgi_si_skip=self.net_G.cgi_si_skip,ffc_pair_skip=self.net_G.ffc_pair_skip)
        info.update(pixel_reconstruction_enabled=self.opt.lambda_rec>0,
                    decoder_trainable=getattr(self.opt,'train_decoder',False))
        if getattr(self.net_G.cgi, 'node_representation', 'vector') == 'spatial_patch':
            info['cgi_spatial_patch'] = dict(node_shape=list(self.net_G.cgi.last_node_shape),
                descriptor_dim=self.net_G.cgi.last_descriptor_dim, similarity='flattened_cosine',
                neighbors=self.net_G.cgi.last_neighbor_counts)
        elif getattr(self.net_G.cgi, 'node_representation', 'vector') == 'conv_node':
            info['cgi_conv_node'] = dict(node_shape=list(self.net_G.cgi.last_node_shape),
                descriptor_dim=self.net_G.cgi.last_descriptor_dim,
                compression_shapes=self.net_G.cgi.last_compression_shapes,
                restoration_shapes=self.net_G.cgi.last_upsample_shapes,
                similarity='original_projected_cosine', neighbors=self.net_G.cgi.last_neighbor_counts)
        if self.center_style:
            info.update(center_names=self.style_centers.center_names,
                        center_weights=self.center_weights.detach().cpu().tolist(),
                        center_aggregation_divisor=self.style_centers.aggregation_divisor)
        if self.frequency_enabled and self.feature_only_kd and self.opt.decoder_distillation=='feature':
            info['ffc_feature_kd'] = dict(teacher_blocks=list(self.lama_teacher.ffc_block_numbers),
                encoder_weight=self.opt.lambda_enc_feature,decoder_weight=self.opt.lambda_dec_feature,
                decoder_warmup_steps=self.opt.dual_ffc_warmup_steps,
                matching='spatial_normalize_then_smooth_l1',
                shapes=self.frequency_module.last_shapes,
                raw_losses=self.frequency_module.last_stats,
                cross_skips=['encoder_ffc_2 -> decoder_ffc_1','encoder_ffc_1 -> decoder_ffc_2']
                    if self.net_G.ffc_pair_skip else [])
        if self.mask_filter_config is not None:
            info['mask_filter'] = self.mask_filter_config
        if self.decoder_structure_kd:
            info['decoder_ffc_kd'] = dict(mode='structure_relation',
                teacher_blocks=list(self.lama_teacher.ffc_block_numbers),
                structure_weight=self.opt.lambda_dec_structure, relation_weight=self.opt.lambda_dec_relation,
                relation_grid=self.opt.decoder_relation_grid, boundary=self.opt.decoder_structure_boundary,
                warmup_start_step=self.kd_start_step, warmup_steps=self.opt.dual_ffc_warmup_steps)
        return info

    def get_current_visuals(self):
        visuals = super().get_current_visuals()
        if self.isTrain and getattr(self.opt, 'display_lama', False):
            devices = [self.device.index] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                prediction = self.lama_teacher.inpaint_rgb(self.img_truth[:1], self.mask[:1])
            mask = visuals.pop('mask', None)
            visuals['img_lama'] = tensor2im(prediction)
            if mask is not None:
                visuals['mask'] = mask
        return visuals

    @torch.no_grad()
    def test(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        self.forward()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        print(f'Inference ({len(self.image_paths)} images): {time.perf_counter() - start:.3f} s')
        for image, suffix in ((self.img_truth, 'truth'), (self.img_m, 'm'),
                              (1 - self.mask * 2, 'mask'), (self.img_out, 'out')):
            self.save_results(image, data_name=suffix)

    def _training_config(self):
        keys = ('epochs', 'lr', 'weight_decay', 'batchSize', 'micro_batch_size', 'fineSize',
                'seed', 'no_shuffle', 'no_augment', 'no_flip', 'no_rotation', 'mask_type',
                'resize_or_crop', 'loadSize', 'distill_temperature', 'lambda_rec', 'lambda_adv',
                'lambda_style', 'lambda_dist', 'dino_arch', 'reference_exclude_file')
        config = {key: getattr(self.opt, key) for key in keys}
        if self.no_distillation:
            config['distillation_disabled'] = True
        if getattr(self.opt, 'freeze_encoder_decoder', False):
            config['frozen_encoder_decoder'] = dict(version=1, encoder=True, decoder=True,
                mode='eval', optimizer_excludes_frozen=True,
                trainable_generator=list(self.freeze_summary['trainable_modules']))
            if getattr(self.opt,'train_decoder',False):
                config['frozen_encoder_decoder'].update(version=2,decoder=False,
                    mode='encoder_eval_decoder_train')
        if getattr(self, 'mask_filter_config', None) is not None:
            config['mask_filter'] = self.mask_filter_config
        if self.center_style:
            config['cave_center_style']=dict(version=1,bank_sha256=self.center_bank_hash,
                temperature=self.opt.style_center_temperature, query='frozen_InceptionV3_degraded_RGB',
                clusters_per_cave=self.style_centers.clusters_per_cave,total_centers=len(self.style_centers.center_names),
                aggregation='softmax_cosine_over_all_cave_cluster_raw_means',
                injection='global_feature_layernorm_center_affine_adain_gate')
            if self.style_centers.aggregation_divisor != 1.:
                config['cave_center_style'].update(version=2,
                    aggregation='sum_each_softmax_weighted_raw_center_times_reciprocal_divisor',
                    aggregation_divisor=self.style_centers.aggregation_divisor)
        if self.opt.discriminator_lr_scale!=1.:
            config['discriminator_lr_scale']=self.opt.discriminator_lr_scale
        if self.feature_kd:
            names = ('lama_relation_kd', 'lama_decoder_kd', 'lambda_lama_relation', 'lambda_lama_decoder',
                     'lama_ffc_blocks', 'lama_decoder_stages', 'student_decoder_stages',
                     'relation_teacher_temperature', 'relation_student_temperature', 'lama_kd_warmup_steps',
                     'lama_boundary')
            config['lama_feature_kd'] = dict(version=1, **{k: getattr(self.opt, k) for k in names},
                                             teacher_signature=self.lama_teacher.signature)
        if self.frequency_enabled and self.feature_only_kd:
            encoder_only=self.opt.decoder_distillation=='none'
            config['dual_ffc_kd']=dict(version=3 if encoder_only else 2,
                decoder_distillation=self.opt.decoder_distillation,teacher_blocks=[0,1] if encoder_only else [0,1,16,17],
                teacher_signature=self.lama_teacher.signature,
                adapter='bilinear2-conv1x1-GELU-bilinear2-conv1x1',
                lambda_enc_feature=self.opt.lambda_enc_feature,lambda_dec_feature=self.opt.lambda_dec_feature,
                decoder_warmup_steps=self.opt.dual_ffc_warmup_steps)
            if self.decoder_structure_kd:
                config['dual_ffc_kd'].update(version=4,
                    lambda_dec_structure=self.opt.lambda_dec_structure,
                    lambda_dec_relation=self.opt.lambda_dec_relation,
                    decoder_structure_boundary=self.opt.decoder_structure_boundary,
                    decoder_relation_grid=self.opt.decoder_relation_grid,
                    decoder_relation_temperature=self.opt.decoder_relation_temperature)
            if not self.encoder_distillation:
                config['dual_ffc_kd'].update(version=5, encoder_distillation=False, teacher_blocks=[16,17],
                    adapter=None)
        elif self.frequency_enabled:
            names = ('frequency_mode','frequency_ffc_block','frequency_dim','frequency_levels','frequency_prompts',
                     'frequency_fixed_bands','frequency_ratio','frequency_distance','frequency_boundary',
                     'frequency_joint_mask_grad','lambda_freq_kd','lambda_freq_structure','lambda_freq_budget','lambda_freq_diversity')
            config['frequency_kd'] = dict(version=1, teacher_signature=self.lama_teacher.signature,
                                          **{k: getattr(self.opt,k) for k in names})
            if getattr(self.opt,'dual_ffc',False):
                config['dual_ffc_kd']=dict(version=1,teacher_blocks=[0,1,16,17],
                    adapter='bilinear2-conv1x1-GELU-bilinear2-conv1x1',
                    lambda_enc_feature=self.opt.lambda_enc_feature,warmup_steps=self.opt.dual_ffc_warmup_steps)
        return config

    def save_networks(self, label):
        state = dict(schema=SCHEMA, generator_config=self.generator_config,
                     style_signature=self.style_encoder.signature, G=self.net_G.state_dict(),
                     epoch=self.start_epoch, sample_offset=self.sample_offset, global_step=self.global_step,
                     data_fingerprint=self.data_fingerprint)
        if self.isTrain:
            state.update(D=self.net_D.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
                         schedulers=[s.state_dict() for s in self.schedulers],
                         rng=random_state(self.device), teacher_hash=self.teacher_hash,
                         training_config=self._training_config())
        if self.frequency_enabled:
            state['frequency_module'] = self.frequency_module.state_dict()
        if getattr(self.opt,'dual_ffc',False):
            state['kd_start_step'] = self.kd_start_step
        if getattr(self,'initialization_info',None):
            state['initialization_info'] = self.initialization_info
        if getattr(self, 'distributed_checkpoint', None) is not None:
            state['distributed'] = self.distributed_checkpoint
        if self.center_style:
            state['style_center_bank'] = self.style_centers.export()
        atomic_save(state, Path(self.save_dir) / f'{label}_training.pth')

    def initialize_center_style(self, checkpoint):
        if not self.center_style or not self.feature_only_kd:
            raise ValueError('This warm start requires global centers and direct feature KD')
        state=load_bundle(checkpoint)
        expected={k:v for k,v in self.generator_config.items() if k!='style_mode'}
        if state['generator_config']!=expected:
            if self.opt.graph_node_size==32:validate_dense_graph_change(state['generator_config'],expected)
            else:raise ValueError('Warm-start backbone differs')
        if state['style_signature']!=self.style_encoder.signature:
            raise ValueError('Warm-start backbone/style encoder differs')
        old_kd=state['training_config'].get('dual_ffc_kd',{})
        current_kd=self._training_config().get('dual_ffc_kd')
        if old_kd!=current_kd:
            if self.opt.decoder_distillation=='none':validate_encoder_only_kd(old_kd,current_kd)
            else:raise ValueError('Warm-start feature distillation differs')
        mismatch=self.net_G.load_state_dict(state['G'],strict=False)
        allowed={'si.style_scale_projection.weight','si.style_scale_projection.bias'}
        if set(mismatch.missing_keys)!=allowed or mismatch.unexpected_keys:
            raise ValueError('Unexpected backbone change in center-style warm start')
        self.net_D.load_state_dict(state['D'],strict=True)
        auxiliary=state['frequency_module']
        if self.opt.decoder_distillation=='none':
            auxiliary={k:v for k,v in auxiliary.items() if k.startswith('encoder_adapters.')}
        self.frequency_module.load_state_dict(auxiliary,strict=True)
        self.initialization_info=dict(source=str(Path(checkpoint).resolve()),source_epoch=state['epoch'],
            source_step=state['global_step'],migration='global_center_style_new_experiment',
            transferred=['G shared','D','encoder feature adapters' if self.opt.decoder_distillation=='none' else 'four feature adapters'],
            reset=['optimizers','schedulers','epoch','sample cursor','global step'],
            new_parameters=sorted(allowed))
        print(f'Center/global SI warm start from epoch {state["epoch"]}, new experiment starts epoch 1',flush=True)

    def initialize_feature_objective(self,state,checkpoint):
        if state['style_signature']!=self.style_encoder.signature:
            raise ValueError('Style encoder differs from objective migration source')
        source_config=state['training_config'];current_config=self._training_config()
        for key,value in source_config.items():
            if key not in ('frequency_kd','dual_ffc_kd','discriminator_lr_scale') and current_config.get(key)!=value:
                raise ValueError(f'Objective migration changes an unsupported setting: {key}')
        old_teacher=source_config.get('frequency_kd',{}).get('teacher_signature') or source_config.get('dual_ffc_kd',{}).get('teacher_signature')
        if old_teacher!=self.lama_teacher.signature:
            raise ValueError('LaMa teacher differs from objective migration source')
        self.net_G.load_state_dict(state['G'],strict=True)
        self.net_D.load_state_dict(state['D'],strict=True)
        old_aux=state['frequency_module']
        adapters={k:v for k,v in old_aux.items() if k.startswith(('encoder_adapters.','decoder_adapters.'))}
        if any(not k.startswith(('encoder_adapters.','decoder_adapters.','frequency.')) for k in old_aux):
            raise ValueError('Unexpected auxiliary state in objective migration')
        self.frequency_module.load_state_dict(adapters,strict=True)
        old_g=state['optimizers'][0];groups=old_g['param_groups'][:3]
        if [g.get('name') for g in groups]!=['student','encoder_kd_adapters','decoder_kd_adapters']:
            raise ValueError('Cannot safely identify generator/adapter optimizer groups')
        ids={i for group in groups for i in group['params']}
        self.optimizer_G.load_state_dict(dict(state={k:v for k,v in old_g['state'].items() if k in ids},param_groups=groups))
        self.optimizer_D.load_state_dict(state['optimizers'][1])
        ratio=self.opt.discriminator_lr_scale/source_config.get('discriminator_lr_scale',1.)
        for group in self.optimizer_D.param_groups:
            group['lr']*=ratio
            if 'initial_lr' in group:group['initial_lr']*=ratio
        for index,(scheduler,saved) in enumerate(zip(self.schedulers,state['schedulers'])):
            saved=dict(saved);count=len(scheduler.optimizer.param_groups)
            for key in ('base_lrs','_last_lr'):
                if key in saved:
                    saved[key]=[value*(ratio if index==1 else 1.) for value in saved[key][:count]]
            scheduler.load_state_dict(saved)
        self.start_epoch,self.sample_offset,self.global_step=state['epoch'],state['sample_offset'],state['global_step']
        self.kd_start_step=self.global_step
        self.data_fingerprint=state['data_fingerprint']
        self.initialization_info=dict(source=str(Path(checkpoint).resolve()),source_step=self.global_step,
            migration='frequency_to_feature',preserved=['G','D','four_trained_adapters','optimizer_G_shared','optimizer_D','scheduler','cursor','rng'],
            removed='frequency projections, Haar losses, Prompt and auxiliary structure heads',
            discriminator_lr_scale=self.opt.discriminator_lr_scale)
        restore_random_state(state['rng'],self.device)
        print(f'Feature-only migration: step {self.global_step}, epoch {self.start_epoch+1}; '
              f'G lr={self.optimizer_G.param_groups[0]["lr"]:.8g}, D lr={self.optimizer_D.param_groups[0]["lr"]:.8g}',flush=True)

    def initialize_dual_ffc(self, checkpoint):
        if not getattr(self.opt,'dual_ffc',False):
            raise ValueError('--init_from is only supported for the new dual-FFC model')
        state=load_bundle(checkpoint)
        if state['generator_config']==self.generator_config and self.feature_only_kd:
            return self.initialize_feature_objective(state,checkpoint)
        if self.feature_only_kd:
            raise ValueError('Feature-only objective migration requires an existing dual-FFC student checkpoint')
        expected={k:v for k,v in self.generator_config.items() if k not in ('dual_ffc','ffc_bridge_dim')}
        if state['generator_config']!=expected:
            raise ValueError('Migration requires the same old backbone without dual FFC')
        if state['style_signature']!=self.style_encoder.signature:
            raise ValueError('Style encoder differs from migration source')
        source_config=state['training_config']
        current_config=self._training_config()
        for key,value in source_config.items():
            if key not in ('frequency_kd','dual_ffc_kd','lama_feature_kd') and current_config.get(key)!=value:
                raise ValueError(f'Migration training setting differs: {key}')
        incompatible=self.net_G.load_state_dict(state['G'],strict=False)
        allowed={k for k in self.net_G.state_dict() if k.startswith(('encoder_ffc_bridge.','decoder_ffc_bridge.'))}
        missing=set(incompatible.missing_keys)
        required={k for k in allowed if not k.endswith('.num_batches_tracked')}
        if not required.issubset(missing) or not missing.issubset(allowed) or incompatible.unexpected_keys:
            raise ValueError('Migration encountered unexpected missing/backbone keys')
        self.net_D.load_state_dict(state['D'],strict=True)
        shared=[(name,p) for name,p in self.net_G.named_parameters() if name in state['G']]
        old_g=state['optimizers'][0];old_ids=old_g['param_groups'][0]['params']
        if len(shared)!=len(old_ids):
            raise ValueError('Cannot identify old generator optimizer parameters safely')
        transferred=0
        for (_,parameter),identifier in zip(shared,old_ids):
            saved=old_g['state'].get(identifier)
            if saved:
                self.optimizer_G.state[parameter]={k:(v.clone() if k=='step' else v.to(parameter.device).clone())
                    if torch.is_tensor(v) else v for k,v in saved.items()}
                transferred+=1
        for group in self.optimizer_G.param_groups:
            for key,value in old_g['param_groups'][0].items():
                if key not in ('params','name'):group[key]=value
        self.optimizer_D.load_state_dict(state['optimizers'][1])
        for scheduler,saved in zip(self.schedulers,state['schedulers']):
            saved=dict(saved);count=len(scheduler.optimizer.param_groups)
            for key in ('base_lrs','_last_lr'):
                if key in saved:saved[key]=[saved[key][0]]*count
            scheduler.load_state_dict(saved)
        self.start_epoch,self.sample_offset,self.global_step=state['epoch'],state['sample_offset'],state['global_step']
        self.kd_start_step=self.global_step
        self.data_fingerprint=state['data_fingerprint']
        self.initialization_info=dict(source=str(Path(checkpoint).resolve()),source_step=self.global_step,
            new_modules=['encoder_ffc_bridge','decoder_ffc_bridge','teacher_resolution_adapters','two_frequency_modules'],
            transferred_generator_optimizer_states=transferred)
        restore_random_state(state['rng'],self.device)
        print(f'Dual FFC migration: step {self.global_step}, epoch {self.start_epoch+1}, '
              f'{transferred} shared G optimizer states retained; new modules initialized',flush=True)

    def load_networks(self, label):
        resume_from = getattr(self.opt, 'resume_from', '') if self.isTrain else ''
        checkpoint = Path(resume_from) if resume_from else Path(self.save_dir) / f'{label}_training.pth'
        state = load_bundle(checkpoint)
        if state['generator_config'] != self.generator_config:
            if self.isTrain and getattr(self.opt, 'migrate_lama_conv', False):
                from util.lama_conv_migration import migrate_lama_conv
                state=migrate_lama_conv(state,self,str(checkpoint))
                print(f'Migrated to LaMa convolutional IO with encoder bridge FFCs retained at step {state["global_step"]}; '
                      'shared parameters and Adam states retained',flush=True)
            elif self.isTrain and getattr(self.opt, 'migrate_spatial_cgi', False):
                state=migrate_spatial_cgi(state,self.generator_config,str(checkpoint))
                print(f'Migrated CGI to spatial image-block nodes at step {state["global_step"]}; '
                      'all weights/optimizer states preserved',flush=True)
            elif self.isTrain and getattr(self.opt, 'migrate_cgi_policy', False):
                state=migrate_cgi_policy(state,self.generator_config,str(checkpoint))
                print(f'Migrated CGI context/neighbour policy at step {state["global_step"]}; '
                      'all weights/optimizer states preserved',flush=True)
            elif self.isTrain and self.opt.migrate_dense_cgi:
                state=migrate_dense_graph(state,self.generator_config,str(checkpoint))
                print(f'Migrated CGI to full feature grid at step {state["global_step"]}; all weights/optimizer states preserved',flush=True)
            else:raise ValueError('Generator configuration differs from checkpoint; partial loading is disabled')
        if state['style_signature'] != self.style_encoder.signature:
            raise ValueError('Frozen style encoder differs from checkpoint')
        if self.center_style:
            embedded=state.get('style_center_bank')
            if (embedded is None or embedded.get('aggregation_divisor',1.)!=self.style_centers.aggregation_divisor
                    or embedded['caves']!=self.style_centers.caves or not torch.equal(
                    embedded['centers'].cpu(),self.style_centers.centers.cpu())):
                raise ValueError('Checkpoint style center bank differs')
        self.net_G.load_state_dict(state['G'], strict=True)
        if self.isTrain:
            if getattr(self.opt,'migrate_decoder_no_rec',False):
                from util.decoder_no_rec_migration import migrate_decoder_no_rec
                state=migrate_decoder_no_rec(state,self,str(checkpoint))
                print(f'Removed reconstruction loss and unfroze decoder at step {state["global_step"]}; '
                      'all shared optimizer moments retained',flush=True)
            if state['training_config']!=self._training_config() and self.opt.drop_decoder_kd:
                state=encoder_only_resume_state(state,self._training_config(),checkpoint)
                print(f'Removed decoder FFC KD at step {state["global_step"]}; optimizer/cursor/RNG preserved',flush=True)
            if state['training_config'] != self._training_config() or state['teacher_hash'] != self.teacher_hash:
                raise ValueError('Resume training configuration or teacher weights differ from checkpoint')
            if self.frequency_enabled:
                self.frequency_module.load_state_dict(state['frequency_module'], strict=True)
            self.net_D.load_state_dict(state['D'], strict=True)
            for optimizer, saved in zip(self.optimizers, state['optimizers']):
                optimizer.load_state_dict(saved)
            for scheduler, saved in zip(self.schedulers, state['schedulers']):
                scheduler.load_state_dict(saved)
            self.start_epoch, self.sample_offset = state['epoch'], state['sample_offset']
            self.global_step = state['global_step']
            self.kd_start_step = state.get('kd_start_step',0)
            self.initialization_info = state.get('initialization_info')
            self.data_fingerprint = state['data_fingerprint']
            self.loaded_distributed_state = state.get('distributed')
            rng = state['rng']
            if self.loaded_distributed_state and torch.distributed.is_initialized():
                metadata = self.loaded_distributed_state
                if metadata['world_size'] != torch.distributed.get_world_size():
                    raise ValueError('DDP world size differs from checkpoint')
                rng = metadata['rng_per_rank'][torch.distributed.get_rank()]
            restore_random_state(rng, self.device)
        else:
            self.net_G.eval()
