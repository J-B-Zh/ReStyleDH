import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from model.cave_centers import SCHEMA, cluster_cave_features
from model.style_reference import FrozenStyleEncoder, read_reference
from util.checkpoint import atomic_save


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',default='./external/features')
    p.add_argument('--images',default='./data/images')
    p.add_argument('--weights',default='./external/weights')
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--clusters',type=int,default=4)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--n-init',type=int,default=8)
    p.add_argument('--max-iter',type=int,default=100)
    p.add_argument('--verified-centers',default='',help='Reuse encoder verification only if all source hashes still match')
    a=p.parse_args();torch.set_num_threads(4)
    output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    encoder=FrozenStyleEncoder(a.weights).to(a.device)
    verified={}
    if a.verified_centers:
        old=torch.load(a.verified_centers,map_location='cpu',weights_only=True)
        if old['encoder_signature']!=encoder.signature:raise ValueError('Previous verification uses another encoder')
        verified={source['path']:source for source in old['sources']}
    caves,centers,directions,counts,sources=[],[],[],[],[]
    for path in sorted(Path(a.features).glob('*_features.pt')):
        state=torch.load(path,map_location='cpu',weights_only=True)
        features=state['features'].float();names=list(state['names'])
        cave=path.name.removesuffix('_features.pt')
        if len(names)!=len(features) or len(set(names))!=len(names):raise ValueError('Invalid feature names: '+str(path))
        feature_hash=sha256(path)
        previous=verified.get(str(path.resolve()))
        if previous is not None and previous['sha256']==feature_hash:
            verification=dict(reused_verified_bank=a.verified_centers,previous=previous['verification'])
        elif state.get('signature') is not None:
            if state['signature']!=encoder.signature:raise ValueError('Wrong encoder: '+str(path))
            verification='encoder metadata matches'
        else:
            reference=read_reference(Path(a.images)/cave/names[0])[None].to(a.device)
            with torch.inference_mode():observed=encoder.global_features(reference).cpu()
            similarity=float(F.cosine_similarity(observed,features[:1]).item())
            if similarity<.999:raise ValueError(f'Legacy encoder verification failed: {path}: {similarity}')
            verification=dict(first_vector_cosine=similarity)
        clustered=cluster_cave_features(features,a.clusters,a.seed+len(caves)*1009,a.n_init,a.max_iter)
        caves.append(cave);centers.append(clustered['centers']);directions.append(clustered['direction_centers'])
        counts.append(clustered['counts'])
        sources.append(dict(cave=cave,path=str(path.resolve()),sha256=feature_hash,count=len(features),
            names=names,verification=verification,labels=clustered['labels'].tolist(),
            cluster_counts=clustered['counts'].tolist(),mean_cosine=clustered['mean_cosine'],
            iterations=clustered['iterations'],converged=clustered['converged'],restart=clustered['restart']))
        print(f'{cave}: {a.clusters} cosine clusters, counts={clustered["counts"].tolist()}, mean cosine={clustered["mean_cosine"]:.5f}',flush=True)
    if not centers:raise ValueError('No cave feature banks')
    payload=dict(schema=SCHEMA,caves=caves,centers=torch.stack(centers),counts=torch.stack(counts),
                 direction_centers=torch.stack(directions),clusters_per_cave=a.clusters,
                 total_centers=len(caves)*a.clusters,
                 encoder_signature=encoder.signature,sources=sources,
                 clustering=dict(method='spherical_kmeans_cosine_kmeans++',seed=a.seed,n_init=a.n_init,max_iter=a.max_iter),
                 aggregation='cosine clusters within each cave; arithmetic raw-feature mean within each cluster')
    atomic_save(payload,output)
    summary={k:v for k,v in payload.items() if k not in ('centers','counts','direction_centers')}
    summary['cluster_counts']=payload['counts'].tolist()
    (output.with_suffix('.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Saved {len(caves)} caves x {a.clusters} = {len(caves)*a.clusters} centers from {int(payload["counts"].sum())} vectors to {output}',flush=True)


if __name__=='__main__':main()
