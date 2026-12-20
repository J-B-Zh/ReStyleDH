import argparse,json,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default=str(ROOT/'configs/train_resume.json'))
    p.add_argument('--dino-repo',default='',help='Needed only when lambda_dist > 0')
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--nproc-per-node',type=int,default=0,help='Positive: launch the DDP trainer via torchrun')
    a,extra=p.parse_known_args()
    cfg=json.loads(Path(a.config).read_text())
    if a.dino_repo:
        cfg['dino_repo']=str(Path(a.dino_repo).resolve())
    if a.baseline:
        cfg.update(lama_relation_kd=False,lama_decoder_kd=False,frequency_kd=False,name=cfg['name']+'_baseline')
    command=([sys.executable,'-m','torch.distributed.run','--standalone',
              '--nproc_per_node',str(a.nproc_per_node),str(ROOT/'train_ddp.py')]
             if a.nproc_per_node else [sys.executable,str(ROOT/'train.py')])
    for k,v in cfg.items():
        if v is False or v is None:continue
        command.append('--'+k)
        if v is not True:command.extend(str(x) for x in (v if isinstance(v,list) else [v]))
    command+=extra
    print(shlex.join(command),flush=True)
    if not a.dry_run:subprocess.run(command,cwd=ROOT,check=True)
if __name__=='__main__':main()
