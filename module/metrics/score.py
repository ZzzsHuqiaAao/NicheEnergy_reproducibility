"""Score native representations on all eligible cells with the documented Figure 2 metrics.

Use a dedicated scib-metrics 0.5.6 environment. Training seed and scoring seed are
independent; every scoring run fixes clustering/neighbors seed 0. Total is
computed across method means by summarize.py, never per cell or per seed here.
"""
from __future__ import annotations
import argparse
import importlib
import os
from pathlib import Path
import random
from model.benchmarking.common import DATASETS, PACKAGE, read, record, verify_receipt, write



def resolve_routes(method, dataset, *, single=False, ct=None, niche=None, batch=None):
    """Resolve saved factors by scientific method, not by the supplied filename order."""
    if single:
        routes = dict(CT='embedding.npy', Niche='embedding.npy', Batch='embedding.npy')
    elif method.casefold() == 'nsf':
        factor = 'z.npy' if dataset == 'CosMx' else 's.npy'
        routes = dict(CT=factor, Niche=factor, Batch=factor)
    elif method in ('NicheEnergy', 'SIMVI', 'DECIPHER'):
        routes = dict(CT='z.npy', Niche='s.npy', Batch='z.npy')
    elif method in ('Harmony', 'scVI', 'GraphST', 'GraphST+Harmony', 'STAGATE', 'STAGATE+Harmony', 'CellCharter', 'SpiceMix', 'STARLING'):
        routes = dict(CT='embedding.npy', Niche='embedding.npy', Batch='embedding.npy')
    elif ct and niche and (batch or dataset == 'CosMx'):
        routes = dict(CT=ct, Niche=niche, Batch=batch or ct)
    else:
        raise ValueError('Unknown method requires --single-representation or explicit CT/Niche/Batch routes')
    for axis, override in [('CT', ct), ('Niche', niche), ('Batch', batch)]:
        if override: routes[axis] = override
    return routes


def recorded_scores(dataset, method):
    """Load adopted component scores and check them against the per-seed table."""
    import numpy as np
    import pandas as pd
    from model.benchmarking.common import SOURCE_DATA

    reference = pd.read_csv(SOURCE_DATA / 'benchmark_seed_axes.csv')
    reference = reference.loc[(reference.dataset == dataset) & (reference.method == method)].set_index('seed')
    if reference.empty:
        roster = pd.read_csv(SOURCE_DATA / 'valid_run_counts.csv')
        row = roster.loc[(roster.dataset == dataset) & (roster.method == method)]
        if len(row) == 1 and int(row.n_valid_runs.iloc[0]) == 0:
            axes = ['CT', 'Niche'] if dataset == 'CosMx' else ['Batch', 'CT', 'Niche']
            return pd.DataFrame(), pd.DataFrame(columns=axes, dtype=float)
        raise ValueError(f'No adopted recorded scores for {dataset}: {method}')
    if method == 'GraphST+Harmony' or dataset == 'CRC':
        filename = 'GraphST_Harmony_seed_metrics.csv' if method == 'GraphST+Harmony' else 'CRC_nine_components.csv'
        scores = pd.read_csv(SOURCE_DATA / filename)
        selected = scores.loc[scores.method == method]
        if 'dataset' in selected:
            selected = selected.loc[selected.dataset == dataset]
        components = selected.set_index('seed').loc[reference.index]
        groups = {'CT': ['CT_NMI', 'CT_ARI', 'CT_ASW'],
                  'Niche': ['Niche_NMI', 'Niche_ARI', 'Niche_ASW']}
        if dataset != 'CosMx':
            groups['Batch'] = ['BRAS', 'kBET', 'graph_connectivity']
        components = components[[name for names in groups.values() for name in names]]
        recomputed = pd.DataFrame({axis: components[names].mean(axis=1) for axis, names in groups.items()})
    else:
        scores = pd.concat([pd.read_csv(SOURCE_DATA / name, usecols=['dataset', 'method', 'seed', 'axis', 'metric', 'value'])
                            for name in ['benchmark_historical_components.csv', 'benchmark_recovery_components.csv']],
                           ignore_index=True)
        selected = scores.loc[(scores.dataset == dataset) & (scores.method == method) & scores.seed.isin(reference.index)]
        counts = selected.groupby(['seed', 'axis']).size().unstack('axis')
        axes = ['CT', 'Niche'] if dataset == 'CosMx' else ['Batch', 'CT', 'Niche']
        if not counts.reindex(index=reference.index, columns=axes).eq(3).all().all():
            raise ValueError(f'Incomplete component scores for {dataset}: {method}')
        components = selected.pivot(index='seed', columns=['axis', 'metric'], values='value')
        recomputed = selected.groupby(['seed', 'axis']).value.mean().unstack('axis')
    if not components.index.is_unique or set(components.index) != set(reference.index):
        raise ValueError(f'Recorded seed coverage differs for {dataset}: {method}')
    if not np.isfinite(components.to_numpy()).all():
        raise ValueError(f'Nonfinite component scores for {dataset}: {method}')
    np.testing.assert_allclose(recomputed, reference.loc[recomputed.index, recomputed.columns], rtol=0, atol=1e-12)
    return components, recomputed


def verify_components():
    """Verify each published axis against its constituent scores."""
    import pandas as pd
    from model.benchmarking.common import SOURCE_DATA
    rows = []
    for group in pd.read_csv(SOURCE_DATA / 'valid_run_counts.csv').itertuples():
        components, axes = recorded_scores(group.dataset, group.method)
        if len(axes) != group.n_valid_runs or components.size != 3 * axes.size:
            raise AssertionError((group.dataset, group.method, 'unexpected component count'))
        rows.append(dict(dataset=group.dataset, method=group.method, valid_runs=len(axes),
                         raw_components=components.size, axis_scores=axes.size))
    return pd.DataFrame(rows)


def score(args):
    import numpy as np
    import pandas as pd
    import scib_metrics
    from scib_metrics.utils import KMeans
    from scib_metrics.metrics import bras, graph_connectivity, silhouette_label
    from scib_metrics.nearest_neighbors import pynndescent
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from .kbet import kbet_with_audit
    from .exact_silhouette import exact
    if scib_metrics.__version__ != '0.5.6':
        raise RuntimeError('Historical scoring uses scib-metrics==0.5.6')
    destination=args.output
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Preserve existing evaluation: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    verify_receipt(args.data_root / args.dataset / 'receipt.json')
    metadata=args.data_root / args.dataset / 'obs.csv.gz'
    obs=pd.read_csv(metadata, keep_default_na=False, dtype={'obs_name':str, 'batch':str, 'sample_id':str, 'cell_type':str, 'niche':str})
    expected=read(PACKAGE/'model/benchmarking/data/benchmark_inputs.json')['datasets'][args.dataset]
    if len(obs)!=expected['n_obs'] or not obs.obs_name.is_unique:
        raise ValueError('Wrong evaluation cohort')
    ids=np.load(args.run_dir/'obs_names.npy',allow_pickle=False).astype(str)
    if not np.array_equal(ids,obs.obs_name.to_numpy()):
        raise ValueError('Embedding observation IDs/order differ from benchmark input')
    if (args.run_dir/'receipt.json').exists() and read(args.run_dir/'receipt.json').get('smoke_only'):
        raise ValueError('Smoke representations cannot become benchmark scores')
    routes=resolve_routes(args.method,args.dataset,single=args.single_representation,
        ct=getattr(args,'ct_representation',None),niche=getattr(args,'niche_representation',None),
        batch=getattr(args,'batch_representation',None))
    paths={axis:args.run_dir/filename for axis,filename in routes.items()}
    loaded={path:np.asarray(np.load(path,allow_pickle=False),dtype=np.float32,order='C') for path in set(paths.values())}
    z,s,batch_values=(loaded[paths[axis]] for axis in ('CT','Niche','Batch'))
    if any(x.ndim!=2 or len(x)!=len(obs) or not np.isfinite(x).all() for x in loaded.values()):
        raise ValueError('Invalid native representation')
    eligible=np.flatnonzero(obs.niche_eligible.to_numpy(dtype=bool))
    if len(eligible)!=expected['n_niche_eligible']:
        raise ValueError('Niche denominator changed')
    components={}
    for axis,values,labels in [('CT',z,obs.cell_type.to_numpy()),('Niche',s[eligible],obs.niche.to_numpy()[eligible])]:
        np.random.seed(0);random.seed(0)
        model=KMeans(len(np.unique(labels)))
        model.fit(values.copy())
        predicted=np.asarray(model.labels_).astype('int32')
        np.save(destination/f'{axis.lower()}_clusters.npy',predicted,allow_pickle=False)
        components[axis+'_NMI']=float(normalized_mutual_info_score(labels,predicted,average_method='arithmetic'))
        components[axis+'_ARI']=float(adjusted_rand_score(labels,predicted))
        if args.dataset=='CRC':
            silhouettes=exact(values,[labels],chunk=args.chunk,device=args.device)[0]
            components[axis+'_ASW']=float((silhouettes.mean()+1)/2)
            np.save(destination/f'{axis.lower()}_silhouettes.npy',silhouettes,allow_pickle=False)
        else:
            components[axis+'_ASW']=float(silhouette_label(values,labels,chunk_size=args.chunk))
    if args.dataset!='CosMx':
        labels=obs.cell_type.to_numpy();batches=obs.batch.to_numpy()
        np.random.seed(0);random.seed(0)
        components['BRAS']=float(bras(batch_values.copy(),labels,batches,chunk_size=args.chunk))
        neighbors=pynndescent(batch_values,n_neighbors=90,random_state=0,n_jobs=args.threads)
        components['graph_connectivity']=float(graph_connectivity(neighbors.subset_neighbors(15),labels))
        diffusion=importlib.import_module('scib_metrics.utils._diffusion_nn')
        previous=diffusion._compute_transitions
        if args.dataset=='CRC':
            def transitions(matrix,density_normalize=True):
                answer=previous(matrix.astype(np.float64),density_normalize=density_normalize)
                if not np.isfinite(answer.data).all():raise ValueError('Nonfinite diffusion transitions')
                return answer
            diffusion._compute_transitions=transitions
        try:
            components['kBET'], per_type=kbet_with_audit(neighbors.subset_neighbors(50),batches,labels,destination)
            components['kBET']=float(components['kBET'])
            per_type.to_csv(destination/'kbet_per_cell_type.csv',index=False)
        finally:
            diffusion._compute_transitions=previous
    if not np.isfinite(list(components.values())).all():
        raise ValueError('Nonfinite metric; record failure, do not impute')
    axes={axis:float(np.mean([components[axis+'_'+x] for x in ('NMI','ARI','ASW')])) for axis in ('CT','Niche')}
    if args.dataset!='CosMx':axes['Batch']=float(np.mean([components[x] for x in ('BRAS','kBET','graph_connectivity')]))
    write(destination/'metrics.json',dict(status='COMPLETE',dataset=args.dataset,method=args.method,seed=args.seed,
        n_obs=len(obs),n_niche_eligible=len(eligible),components=components,axes=axes,
        technical_not_biological_replication=True,subsampling=False,clustering_seed=0,
        resolved_representation_routes=routes,
        sources=[record(metadata),*[record(path) for path in sorted(set(paths.values()))],record(args.run_dir/'obs_names.npy')]))
    print(destination/'metrics.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=DATASETS,required=True)
    parser.add_argument('--method',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--single-representation',action='store_true')
    parser.add_argument('--ct-representation',help='Override the saved filename for cell-type scoring')
    parser.add_argument('--niche-representation',help='Override the saved filename for niche scoring')
    parser.add_argument('--batch-representation',help='Override the saved filename for batch scoring')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cpu',help='CPU is the tested portable scoring route; CUDA also requires a compatible JAX CUDA build')
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--chunk',type=int,default=256)
    args=parser.parse_args()
    if args.seed not in range(10) or args.threads < 1 or args.chunk < 1:
        parser.error('seed must be 0..9; threads and chunk must be positive')
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu if args.device=='cuda' else ''
    os.environ['JAX_PLATFORMS']='cuda' if args.device=='cuda' else 'cpu'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[name]=str(args.threads)
    output_was_occupied=args.output.exists() and any(args.output.iterdir())
    try:score(args)
    except Exception as exc:
        import traceback
        if args.output.exists() and not output_was_occupied:
            write(args.output/f'failure_{os.getpid()}.json',dict(status='EVALUATION_FAILED',error=repr(exc),traceback=traceback.format_exc(),not_training_failure=True))
        raise

if __name__=='__main__':main()
