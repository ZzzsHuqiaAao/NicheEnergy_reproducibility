"""Fixed-protocol native-s clustering; metadata CSV: cell_id,x,y, optional fit/reference/section."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans,MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from ._io import embeddings,receipt
PRESETS={'mtg_main':dict(k=5,head='lloyd',seed=20260903),'cosmx':dict(k=4,head='lloyd',seed=20260903),'stg':dict(k=7,head='minibatch',seed=0),'wholebrain':dict(k=37,head='minibatch',seed=0),'crc':dict(k=9,head='minibatch',seed=0),'xenium':dict(k=3,head='lloyd',seed=20260819)}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--metadata',type=Path,required=True);p.add_argument('--embeddings',type=Path,required=True);p.add_argument('--preset',choices=PRESETS,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--plot',action='store_true')
 a=p.parse_args();obs=pd.read_csv(a.metadata,dtype={'cell_id':str});x=embeddings(a.embeddings,obs.cell_id);cfg=PRESETS[a.preset]
 fit=np.ones(len(obs),bool)
 if 'fit' in obs:
  v=obs['fit'].astype(str).str.lower()
  if not v.isin(['true','false','1','0']).all():raise ValueError('fit must be boolean.')
  fit=v.isin(['true','1']).to_numpy()
 if fit.sum()<cfg['k']:raise ValueError('Not enough cells in the fit mask.')
 if a.preset=='xenium' and ('section' not in obs or obs.section.nunique()!=1):raise ValueError('Fit Xenium K3 separately in each section, on malignant cells only.')
 if cfg['head']=='lloyd':model=KMeans(n_clusters=cfg['k'],random_state=cfg['seed'],n_init=50,max_iter=300,tol=1e-4,algorithm='lloyd')
 else:model=MiniBatchKMeans(n_clusters=cfg['k'],random_state=cfg['seed'],n_init=10,batch_size=4096,max_iter=300,max_no_improvement=30)
 model.fit(x[fit]);obs['cluster']=model.predict(x);obs['niche']=obs.cluster.map(lambda v:f'N{v:02d}');a.output.mkdir(parents=True,exist_ok=True);obs.to_csv(a.output/'assignments.csv.gz',index=False)
 metrics={}
 if 'reference' in obs:metrics=dict(ARI=adjusted_rand_score(obs.reference[fit],obs.cluster[fit]),NMI=normalized_mutual_info_score(obs.reference[fit],obs.cluster[fit],average_method='arithmetic'))
 if a.plot:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
  for section,part in obs.groupby('section' if 'section' in obs else lambda _: 'all',sort=True):
   fig,ax=plt.subplots(figsize=(5,5));ax.scatter(part.x,part.y,c=part.cluster,cmap='tab20',s=1,rasterized=True);ax.set_aspect('equal');ax.set_title('NicheEnergy niches');ax.set_xlabel('x');ax.set_ylabel('y');fig.savefig(a.output/f'map_{section}.pdf',bbox_inches='tight');plt.close(fig)
 receipt(a.output,[a.metadata,a.embeddings],preset=a.preset,configuration=cfg,n_cells=len(obs),n_fit=int(fit.sum()),metrics=metrics,scope='Fixed native-s head; labels and simple maps, not manually composed paper PDFs.')

if __name__=='__main__':main()
