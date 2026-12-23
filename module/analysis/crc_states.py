"""Construct cross-patient CRC tumor niche states with the frozen Leiden protocol.

Usage: python -m module.analysis.crc_states --help
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import embeddings, receipt
from ._kernels.state_statistics import tumor_state_tests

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
            "CRC state reconstruction requires module/analysis/environment_crc_states.yml. "
            f"Different installed versions: {mismatch}. Use the specified environment for exact state reconstruction."
        )
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True, help='CSV: cell_id, donor, sample, type, case (0/1), group')
    parser.add_argument('--embeddings', type=Path, nargs=3, required=True, help='Seeds 0, 1, 2 NPZ with obs_names and s, in that order')
    parser.add_argument('--dataset', choices=['CRC'], default='CRC')
    parser.add_argument('--receiver', default='tumor cells', help='Exact supplied cell-type label (default: tumor cells)')
    parser.add_argument('--tag', default='Tumour', help='Output population label (default: Tumour)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    versions = require_frozen_environment()
    import anndata as ad
    import scanpy as sc
    from scipy import sparse
    obs = pd.read_csv(args.metadata, dtype={'cell_id': str, 'donor': str, 'sample': str})
    required = {'cell_id','donor','sample','type','case','group'}
    if not required.issubset(obs) or not obs.cell_id.is_unique or obs[list(required)].isna().any().any():
        raise ValueError(f'Metadata requires unique cell_id and columns {sorted(required)}')
    if obs.groupby('donor')['case'].nunique().max()!=1 or obs.groupby('sample').donor.nunique().max()!=1:
        raise ValueError('Each patient has one case label and each sample has one patient.')
    if not obs.case.map({0: 'CLR', 1: 'DII'}).eq(obs.group).all():
        raise ValueError('case must be 0/1; CRC: CLR=0, DII=1.')
    obs['row'] = np.arange(len(obs))
    ss = [embeddings(p, obs.cell_id) for p in args.embeddings]
    if any(x.shape != (len(obs),20) for x in ss):
        raise ValueError('Frozen state protocol requires 20-dimensional native s.')
    # Include every tumor cell in an eligible core, in original input order.
    tumor = obs.loc[obs.type.eq(args.receiver)]
    support = tumor.groupby("sample").agg(donor=("donor", "first"), n=("row", "size"))
    support["eligible"] = support.n.ge(20)
    anchors = tumor.loc[tumor["sample"].isin(support.index[support.eligible])].copy()
    idx = anchors.row.to_numpy()
    graphs = []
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
    # Leiden returns communities in decreasing size order in this environment.
    anchors['state']='S'+a.obs.leiden.astype(int).add(1).astype(str).to_numpy()
    if not anchors.state.value_counts().loc["S1"] == anchors.state.value_counts().max():
        raise RuntimeError("Expected S1 to be the largest consensus state.")
    fractions=pd.crosstab(anchors['sample'],anchors.state,normalize='index')
    fractions['donor']=anchors.groupby('sample').donor.first()
    patient=fractions.groupby('donor').mean()
    donors=anchors.groupby('donor')[['case','group']].first()
    tests = tumor_state_tests(patient, donors)
    tests['dataset']=args.dataset; tests['receiver']=args.tag
    anchors.to_csv(args.output/'anchors.csv.gz',index=False)
    support.to_csv(args.output/'sample_support.csv')
    fractions.to_csv(args.output/'sample_state_fractions.csv')
    patient.to_csv(args.output/'patient_state_fractions.csv')
    donors.to_csv(args.output/'donors.csv')
    tests.to_csv(args.output/'state_abundance_tests.csv',index=False)
    receipt(args.output, [args.metadata, *args.embeddings], dataset=args.dataset,
            receiver=args.receiver, seed=SEED, model_seeds=[0, 1, 2],
            n_neighbors=15, leiden_resolution=.25, statistical_unit='patient/donor',
            software=versions, niche_state_label_backend='leidenalg',
            min_cells_per_core=20, n_cores=int(support.eligible.sum()),
            n_cells=len(anchors), n_patients=len(patient), state_BH_family=len(tests))


if __name__=='__main__': main()
