"""Cell-wise state-modulated Dirichlet energy on section/core-blocked spatial graphs.

NPZ representations require obs_names,z,s. Metadata: cell_id,x,y,section.
The CRC spatial maps use within-core 10-NN ranks averaged over seeds 0, 1 and 2.
Figure 3d uses a separate full-cohort K=9 partition projected onto core 4_8_B.
For Figure 6b,c use module.analysis.crc_ranks (30-NN, seeds 0–9).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import embeddings,receipt
from ._kernels.energy import build_knn_graph,local_diagnostics,percentile_within_section,torch_lower_median
PRESETS={'mtg':(40,10),'stg':(40,10),'wholebrain':(40,10),'cosmx':(10,10),'crc':(10,3),'xenium':(40,5)}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--embeddings',type=Path,nargs='+',required=True,help='All required model seeds in ascending seed order');p.add_argument('--dataset',choices=PRESETS,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 cells=pd.read_csv(a.metadata,dtype={'cell_id':str,'section':str});k,n=PRESETS[a.dataset]
 if len(a.embeddings)!=n:raise ValueError(f'{a.dataset} requires exactly seeds 0 through {n-1}.')
 focal,neighbor,dist=build_knn_graph(cells[['x','y']].to_numpy(np.float32),cells.section.to_numpy(),k);ranks=[];raw=[]
 for path in a.embeddings:
  z=embeddings(path,cells.cell_id,'z');s=embeddings(path,cells.cell_id,'s')
  if z.shape!=s.shape or z.dtype!=np.float32 or s.dtype!=np.float32:raise ValueError('Require paired float32 native posterior means.')
  e,_,_,_=local_diagnostics(z,s,focal,neighbor,dist);raw.append(e);ranks.append(percentile_within_section(e,cells.section.to_numpy()))
 ranks=np.stack(ranks);raw=np.stack(raw)
 if not np.isfinite(ranks).all():raise ValueError('Missing energy values; inspect graph and embeddings.')
 a.output.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output/'energy.npz',obs_names=cells.cell_id.to_numpy(str),energy_percentile=ranks,raw_energy=raw,technical_run=np.arange(n),ensemble_energy_percentile=ranks.mean(axis=0,dtype=np.float64).astype(np.float32))
 cells['energy_percentile']=ranks.mean(axis=0,dtype=np.float64);cells.to_csv(a.output/'cell_energy.csv.gz',index=False)
 receipt(a.output,[a.metadata,*a.embeddings],dataset=a.dataset,model_seeds=list(range(n)),graph_k=k,graph_edges=len(dist),distance_scale=torch_lower_median(dist),percentile='average rank / (n_section_or_core + 1)',weight='(1+cos(z_i,z_j))/2 * (0.7 + 0.3/(1+d/lower_median(d)))',energy='sum(weight * squared s difference) / sum(weight) at each focal cell')

if __name__=='__main__':main()
