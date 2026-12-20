import numpy as np
import os
import time
import json
import html as html_escape
from pathlib import Path
from PIL import Image, ImageDraw
from urllib.parse import urlparse
from . import util
from . import html


class Visualizer():
    def __init__(self, opt):
        self.display_id = opt.display_id
        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        self.save_visuals = getattr(opt,'save_visuals',False)
        self.visual_dir = Path(opt.checkpoints_dir)/opt.name/'visuals'
        if self.display_id > 0:
            import visdom

            class TrainingVisdom(visdom.Visdom):
                def _handle_post(self, url, data=None):
                    session = self.session
                    if urlparse(url).hostname in ('127.0.0.1', 'localhost', '::1'):
                        session.trust_env = False
                    response = session.post(url, data={} if data is None else data,
                                            timeout=(3, 10))
                    response.raise_for_status()
                    return response.text

            server = getattr(opt, 'display_server', 'http://127.0.0.1')
            try:
                self.vis = TrainingVisdom(server=server,
                    port=opt.display_port, env=getattr(opt, 'display_env', '') or opt.name,
                    use_incoming_socket=False, raise_exceptions=True)
                if not self.vis.check_connection():
                    raise ConnectionError('Visdom handshake failed')
            except ConnectionError as exc:
                raise ConnectionError(f'Visdom not reachable at {server}:{opt.display_port}; '
                                      f'start python -m visdom.server -port {opt.display_port} -bind_local '
                                      'on the training machine, or set --display_id 0') from exc
            print(f'Visdom connected: {server}:{opt.display_port}, env={self.vis.env}', flush=True)
            self._line_windows = set()
            self.display_single_pane_ncols = opt.display_single_pane_ncols

        if self.use_html:
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')
            self.img_dir = os.path.join(self.web_dir, 'images')
            print('create web directory %s...' % self.web_dir)
            util.mkdirs([self.web_dir, self.img_dir])
        os.makedirs(os.path.join(opt.checkpoints_dir, opt.name), exist_ok=True)
        self.log_name = os.path.join(opt.checkpoints_dir, opt.name, 'loss_log.txt')
        with open(self.log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write('================ Training Loss (%s) ================\n' % now)

    def archive_visuals(self,visuals,epoch,step,metadata=None):
        if step is None:raise ValueError('A global step is required for archived training visuals')
        base=self.visual_dir/f'epoch_{epoch:03d}_step_{step:08d}'
        folder=base;attempt=0
        while folder.exists():
            attempt+=1;folder=base.with_name(base.name+f'_replay_{attempt:03d}')
        folder.mkdir(parents=True)
        files={}
        for label,array in visuals.items():
            if not label.replace('_','').isalnum():raise ValueError('Unsafe visual label')
            filename=label+'.png'
            util.save_image(array,str(folder/filename))
            files[label]=filename
        width=sum(array.shape[1] for array in visuals.values())
        height=max(array.shape[0] for array in visuals.values())
        comparison=Image.new('RGB',(width,height+32),'white');draw=ImageDraw.Draw(comparison)
        left=0
        for label,array in visuals.items():
            rgb=np.repeat(array,3,axis=2) if array.shape[2]==1 else array
            draw.text((left+8,8),label,fill='black')
            comparison.paste(Image.fromarray(rgb),(left,32));left+=array.shape[1]
        comparison.save(folder/'comparison.png')
        info=dict(epoch=epoch,step=step,labels=list(visuals),files=files,comparison='comparison.png',
                  resolution_wh={label:[int(a.shape[1]),int(a.shape[0])] for label,a in visuals.items()},
                  metadata=metadata or {})
        (folder/'metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
        (self.visual_dir/'latest.json').write_text(json.dumps(dict(epoch=epoch,step=step,path=str(folder)),indent=2)+'\n')
        print(f'Saved {len(visuals)} visual panels: {folder}',flush=True)
        return folder

    def display_current_results(self, visuals, epoch, step=None, metadata=None):
        if self.save_visuals:
            self.archive_visuals(visuals,epoch,step,metadata)
        if self.display_id > 0:
            if self.display_single_pane_ncols > 0:
                h, w = next(iter(visuals.values())).shape[:2]
                table_css = """<style>
    table {border-collapse: separate; border-spacing:4px; white-space:nowrap; text-align:center}
    table td {width: %dpx; height: %dpx; padding: 4px; outline: 4px solid black}
</style>""" % (w, h)
                ncols = self.display_single_pane_ncols
                title = self.name
                label_html = ''
                label_html_row = ''
                nrows = int(np.ceil(len(visuals.items()) / ncols))
                images = []
                idx = 0
                for label, image_numpy in visuals.items():
                    if image_numpy.shape[2] == 1:
                        image_numpy = np.repeat(image_numpy, 3, axis=2)
                    label_html_row += '<td>%s</td>' % label
                    images.append(image_numpy.transpose([2, 0, 1]))
                    idx += 1
                    if idx % ncols == 0:
                        label_html += '<tr>%s</tr>' % label_html_row
                        label_html_row = ''
                white_image = np.ones_like(image_numpy.transpose([2, 0, 1]))*255
                while idx % ncols != 0:
                    images.append(white_image)
                    label_html_row += '<td></td>'
                    idx += 1
                if label_html_row != '':
                    label_html += '<tr>%s</tr>' % label_html_row
                self.vis.images(images, nrow=ncols, win=self.display_id + 1,
                                padding=2, opts=dict(title=title + ' images'))
                label_html = '<table>%s</table>' % label_html
                self.vis.text(table_css + label_html, win = self.display_id + 2,
                              opts=dict(title=title + ' labels'))
            else:
                idx = 1
                for label, image_numpy in visuals.items():
                    self.vis.image(image_numpy.transpose([2,0,1]), opts=dict(title=label),
                                       win=self.display_id + idx)
                    idx += 1

        if self.use_html:
            for label, image_numpy in visuals.items():
                img_path = os.path.join(self.img_dir, 'epoch%.3d_%s.png' % (epoch, label))
                util.save_image(image_numpy, img_path)
            webpage = html.HTML(self.web_dir, 'Experiment name = %s' % self.name, reflesh=1)
            for n in range(epoch, 0, -1):
                webpage.add_header('epoch [%d]' % n)
                ims = []
                txts = []
                links = []

                for label, image_numpy in visuals.items():
                    img_path = 'epoch%.3d_%s.png' % (n, label)
                    ims.append(img_path)
                    txts.append(label)
                    links.append(img_path)
                webpage.add_images(ims, txts, links, width=self.win_size)
            webpage.save()

    def _plot_series(self, step, values, window, title, ylabel):
        if self.display_id <= 0 or not values:
            return
        names = list(values)
        win = f'{self.display_id}:{window}'
        exists = win in self._line_windows or self.vis.win_exists(win)
        self.vis.line(X=np.full((1, len(names)), float(step)),
                      Y=np.array([[float(values[k]) for k in names]]), win=win,
                      update='append' if exists else None,
                      opts=dict(title=title, legend=names, xlabel='global step', ylabel=ylabel))
        self._line_windows.add(win)

    def plot_current_errors(self, iters, errors):
        self._plot_series(iters, errors, 'loss/all', self.name + ' weighted losses', 'weighted loss')
        for name, value in errors.items():
            self._plot_series(iters, {name: value}, 'loss/' + name, name, 'weighted loss')

    def plot_feature_metrics(self, step, metrics):
        if self.display_id <= 0:
            return
        for prefix in ('encoder','decoder'):
            values={key.split('/',1)[1]:value for key,value in metrics.items()
                    if key.startswith(prefix+'/') and not key.split('/',1)[1].startswith('valid_queries')
                    and key.split('/',1)[1] != 'warmup'}
            self._plot_series(step,values,'feature/'+prefix,prefix+' raw feature losses','raw loss')
        queries={key.split('/',1)[1]:value for key,value in metrics.items() if key.startswith('decoder/valid_queries')}
        if queries:self._plot_series(step,queries,'feature/decoder_queries','Decoder relation query counts','nodes')
        if 'decoder/warmup' in metrics:
            self._plot_series(step,{'warmup':metrics['decoder/warmup']},'feature/decoder_warmup','Decoder KD warmup','factor')
        self._plot_series(step,{key:metrics[key] for key in ('enc_feature','dec_feature','dec_structure','dec_relation') if key in metrics},
                          'feature/raw','Feature distillation (unweighted)','raw loss')
        center={key.split('/',1)[1]:value for key,value in metrics.items() if key.startswith('center/')}
        if center:
            self._plot_series(step,{k:v for k,v in center.items() if k.startswith('Cave ')},
                              'style_center/weights','All-cave mixture weights','weight')
            self._plot_series(step,{k:v for k,v in center.items() if not k.startswith('Cave ')},
                              'style_center/routing','Center routing statistics','value')
        clusters={key.split('/',1)[1]:value for key,value in metrics.items() if key.startswith('center_cluster/')}
        if clusters:
            self._plot_series(step,clusters,'style_center/cluster_weights','All cave cluster weights','weight')
        graph={key.split('/',1)[1]:value for key,value in metrics.items() if key.startswith('graph/')}
        if graph:self._plot_series(step,graph,'graph/nodes','CGI nodes and valid context','nodes')

    def plot_frequency_metrics(self, step, metrics):
        if self.display_id <= 0:
            return
        self._plot_series(step, {k[7:]:v for k,v in metrics.items() if k.startswith('select/')},
                          'frequency/selection_bands', 'Prompt selection by band', 'mean soft weight')
        self._plot_series(step, {k[3:]:v for k,v in metrics.items() if k.startswith('kd/')},
                          'frequency/kd_bands', 'Frequency KD by band (unweighted)', 'raw loss')
        self._plot_series(step, {k:metrics[k] for k in ('selection_ratio','selection_min','selection_max','selection_std','hole_fraction') if k in metrics},
                          'frequency/selection', 'Prompt selection statistics', 'value')
        for key in ('freq_kd','freq_structure','freq_budget','freq_diversity'):
            if key in metrics:
                self._plot_series(step, {key:metrics[key]}, 'frequency/raw/' + key, key + ' (unweighted)', 'raw loss')
        self.vis.text('<pre>' + html_escape.escape(json.dumps(dict(step=step, **metrics), indent=2)) + '</pre>',
                      win=f'{self.display_id}:frequency/latest', opts=dict(title='Latest frequency metrics'))


    def print_current_errors(self, epoch, i, errors, t):
        message = '(epoch: %d, iters: %d, time: %.3f) ' % (epoch, i, t)
        for k, v in errors.items():
            message += '%s: %.6g ' % (k, v)

        print(message)
        with open(self.log_name, "a") as log_file:
            log_file.write('%s\n' % message)
