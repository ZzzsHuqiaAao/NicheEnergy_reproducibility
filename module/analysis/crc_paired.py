"""Paired S1 versus non-S1 ecology/protein tests, with patients as units."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import receipt
from ._kernels.paired_neighborhood import aggregate_pairs, paired_tests, CATS
from ._kernels.protein_statistics import pair_means, paired_stats, bh
from ._kernels.state_statistics import get_neighbors, broad_crc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--h5ad',type=Path,required=True,help='Full 253819-cell CRC input with layers/raw_intensity and obsm/spatial')
    p.add_argument('--anchors',type=Path,required=True,help='Fixed state anchors CSV; columns row, sample, donor, group, state, cell_id')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import anndata as ad
    h=ad.read_h5ad(a.h5ad); o=pd.read_csv(a.anchors,dtype={'donor':str,'sample':str,'cell_id':str,'cell_id_exact':str})
    ids=o['cell_id_exact'] if 'cell_id_exact' in o else o['cell_id']
    rows=o.row.to_numpy(int)
    if not np.array_equal(h.obs_names[rows].astype(str),ids):raise ValueError('Anchor row IDs do not match h5ad.')
    obs=h.obs.copy();obs['sample']=obs.patient_spot.astype(str);obs['row']=np.arange(len(obs));obs['broad']=obs.cell_type.astype(str).map(broad_crc)
    nn=get_neighbors(obs,np.asarray(h.obsm['spatial'],float),rows)
    neighbor=obs.broad.to_numpy()[nn]
    values=np.stack([(neighbor==c).mean(1) for c in CATS],1)
    _,eligible,core,pat,first,other,delta=aggregate_pairs(o,values,CATS)
    ecology=paired_tests(first[CATS],other[CATS],CATS)
    raw=np.asarray(h.layers['raw_intensity'],dtype=np.float32)
    names=[x.split(' - ')[0] for x in h.var_names]
    # Apply float32 arcsinh before float64 grouping.
    protein=pd.DataFrame(np.arcsinh(raw[rows]/5).astype(np.float64),columns=names)
    protein=protein.drop(columns=['CD30','MMP12'])
    pc,pp=pair_means(protein,o)
    ps=pp.xs(True,level='S1');pn=pp.xs(False,level='S1');pdiff=ps-pn
    tests=pd.DataFrame([dict(feature=c,S1_mean=ps[c].mean(),nonS1_mean=pn[c].mean(),**paired_stats(pdiff[c])) for c in protein])
    tests['q']=bh(tests.p);tests['family_size']=len(tests)
    if len(tests)!=54:raise ValueError('Frozen protein family must contain all 54 interpreted markers.')
    a.output.mkdir(parents=True,exist_ok=True)
    for name,frame in [('paired_neighbor_tests',ecology),('paired_neighbor_core_composition',core),('paired_neighbor_patient_composition',pat),('paired_neighbor_patient_differences',delta),('protein_primary_tests',tests),('protein_primary_core_means',pc.reset_index()),('protein_primary_patient_means',pp.reset_index())]:frame.to_csv(a.output/(name+'.csv'),index=False)
    receipt(a.output,[a.h5ad,a.anchors],eligible_cores=len(eligible),patients=len(first),neighbor_signflip_seed=20261011,neighbor_bootstrap_seed=20261012,protein_seed=20261010,n_permutations=10000,n_bootstrap=5000,statistical_unit='patient',core_weighting='equal',protein_scale='arcsinh(raw/5)',protein_BH_family=54,neighbor_BH_family=7)


if __name__=='__main__':main()
