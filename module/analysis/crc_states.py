"""Construct native-s receiver states with the frozen CRC/SEA-AD protocol.

Usage: python -m module.analysis.crc_states --help
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import embeddings, receipt
from ._kernels.state_statistics import basic_test

SEED = 20261009
FROZEN_VERSIONS = {
    "scanpy": "1.11.5", "pynndescent": "0.5.13", "numpy": "1.26.4",
    "scipy": "1.15.2", "pandas": "2.3.3", "anndata": "0.8.0",
    "igraph": "0.11.5", "leidenalg": "0.10.2", "numba": "0.59.1",
    "scikit-learn": "1.7.2", "umap-learn": "0.5.11", "h5py": "3.13.0",
}


def require_frozen_environment():
    """Require the specified state-construction dependencies."""
    from importlib.metadata import version
    actual = {name: version(name) for name in FROZEN_VERSIONS}
    mismatch = {name: actual[name] for name, wanted in FROZEN_VERSIONS.items() if actual[name] != wanted}
    if mismatch:
        raise RuntimeError(
            "CRC/SEA-AD state reconstruction requires module/analysis/environment_crc_states.yml. "
            f"Different installed versions: {mismatch}. Use the specified environment for exact state reconstruction."
        )
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True, help='CSV: cell_id, donor, sample, type, case (0/1), group')
    parser.add_argument('--embeddings', type=Path, nargs=3, required=True, help='Seeds 0, 1, 2 NPZ with obs_names and s, in that order')
    parser.add_argument('--dataset', choices=['CRC', 'SEA_AD'], required=True)
    parser.add_argument('--receiver', required=True, help='Exact supplied cell type; e.g. tumor cells, L2/3 IT')
    parser.add_argument('--tag', required=True, help='Tumour, Macrophage, CD8_T, L23_IT, or Oligodendrocyte')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    versions = require_frozen_environment()
    import anndata as ad
    import scanpy as sc
    from scipy import sparse
    obs = pd.read_csv(args.metadata, dtype={'cell_id': str, 'donor': str, 'sample': str})
    required = {'cell_id','donor','sample','type','case','group'}
    if not required.issubset(obs) or not obs.cell_id.is_unique:
        raise ValueError(f'Metadata requires unique cell_id and columns {sorted(required)}')
    if obs.groupby('donor')['case'].nunique().max()!=1 or obs.groupby('sample').donor.nunique().max()!=1:
        raise ValueError('Each patient has one case label and each sample has one patient.')
    if not set(obs.case).issubset({0,1}):
        raise ValueError('case must be 0/1; CRC: CLR=0, DII=1.')
    obs['row'] = np.arange(len(obs))
    ss = [embeddings(p, obs.cell_id) for p in args.embeddings]
    if any(x.shape != (len(obs),20) for x in ss):
        raise ValueError('Frozen state protocol requires 20-dimensional native s.')
    rng=np.random.default_rng(SEED); chosen=[]; support=[]
    for sample, part in obs[obs.type.eq(args.receiver)].groupby('sample',sort=True):
        support.append(dict(sample=sample,donor=part.donor.iloc[0],n=len(part),eligible=len(part)>=20))
        if len(part)>=20:
            chosen.extend(rng.choice(part.row.to_numpy(),min(200 if args.dataset=='CRC' else 500,len(part)),replace=False))
    idx=np.sort(np.array(chosen,int)); anchors=obs.iloc[idx].copy(); graphs=[]
    if len(idx)<16: raise ValueError('Insufficient eligible anchors.')
    args.output.mkdir(parents=True,exist_ok=True)
    for seed,s in enumerate(ss):
        a=ad.AnnData(np.asarray(s[idx],np.float32))
        sc.pp.neighbors(a,n_neighbors=15,use_rep='X',random_state=SEED)
        g=a.obsp['connectivities'].tocsr(); graphs.append(g)
        sparse.save_npz(args.output/f'graph_seed{seed}.npz',g)
    a=ad.AnnData(np.asarray(ss[0][idx],np.float32)); a.obsp['connectivities']=(sum(graphs)/3).tocsr()
    a.uns['neighbors']={'connectivities_key':'connectivities','distances_key':'distances','params':{'n_neighbors':15,'method':'umap','metric':'euclidean','use_rep':'X'}}
    sc.tl.leiden(a,resolution=.25,random_state=SEED,flavor="leidenalg")
    # Map Leiden integers directly to S numbers, without sorting states.
    anchors['state']='S'+a.obs.leiden.astype(int).add(1).astype(str).to_numpy()
    fractions=pd.crosstab(anchors['sample'],anchors.state,normalize='index')
    fractions['donor']=anchors.groupby('sample').donor.first()
    patient=fractions.groupby('donor').mean()
    donors=anchors.groupby('donor')[['case','group']].first()
    tests=basic_test(patient,donors,'case',bootstrap=True)
    tests['dataset']=args.dataset; tests['receiver']=args.tag
    anchors.to_csv(args.output/'anchors.csv.gz',index=False)
    pd.DataFrame(support).to_csv(args.output/'sample_support.csv',index=False)
    fractions.to_csv(args.output/'sample_state_fractions.csv')
    patient.to_csv(args.output/'patient_state_fractions.csv')
    donors.to_csv(args.output/'donors.csv')
    tests.to_csv(args.output/'state_abundance_tests.csv',index=False)
    receipt(args.output,[args.metadata,*args.embeddings],dataset=args.dataset,receiver=args.receiver,seed=SEED,model_seeds=[0,1,2],n_neighbors=15,leiden_resolution=.25,statistical_unit='patient/donor',software=versions,niche_state_label_backend='leidenalg',note='Apply joint 70-state BH with module.analysis.replay_published after supplying all five receiver families. UMAP is not used in construction.')


if __name__=='__main__': main()
