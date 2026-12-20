import os, ntpath
from collections import OrderedDict
from util import util


class BaseModel():
    def __init__(self, opt):
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.image_paths = []
        self.optimizers = []
        self.schedulers = []

    @staticmethod
    def modify_options(parser, is_train):
        return parser

    def set_input(self, input):
        pass


    def eval(self):
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, 'net_' + name)
                net.eval()

    def get_image_paths(self):
        return self.image_paths

    def update_learning_rate(self):
        for scheduler in self.schedulers:
            scheduler.step()
        lr = self.optimizers[0].param_groups[0]['lr']
        print('learning rate=%.7f' % lr)

    def get_current_errors(self):
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = getattr(self, 'loss_' + name).item()
        return errors_ret

    def get_current_visuals(self):
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                value = getattr(self, name)
                if isinstance(value, list):
                    visual_ret[name] = util.tensor2im(value[-1].detach())
                else:
                    if name == 'mask':
                        value = 1 - 2 * value
                    visual_ret[name] = util.tensor2im(value.detach())
        return visual_ret


    def save_networks(self, label):
        raise NotImplementedError("Use the model's versioned checkpoint implementation")

    def load_networks(self, label):
        raise NotImplementedError("Use the model's strict checkpoint implementation")

    def save_results(self, save_data, data_name='none'):
        img_paths = self.get_image_paths()

        for i in range(save_data.size(0)):
            print('process image ...... %s' % img_paths[i])
            short_path = ntpath.basename(img_paths[i])
            name = os.path.splitext(short_path)[0]
            img_name = '%s_%s.png' % (name, data_name)
            cave = os.path.basename(os.path.dirname(img_paths[i]))
            output_dir = os.path.join(self.opt.results_dir, cave)
            util.mkdir(output_dir)
            img_path = os.path.join(output_dir, img_name)
            img_numpy = util.tensor2im(save_data[i].detach())
            util.save_image(img_numpy, img_path)
