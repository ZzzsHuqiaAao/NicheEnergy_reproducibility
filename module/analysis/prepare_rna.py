"""Export raw RNA counts with exact cell-ID alignment for molecular analyses.

This is an H5AD adapter, not a replacement for study-specific preprocessing.
CosMx needs vendor count reconstruction, not a normalized X matrix.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from ._io import receipt

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--h5ad',type=Path,required=True);p.add_argument('--metadata',type=Path,required=True,help='cell_id,niche,receiver; may describe an explicit subset');p.add_argument('--layer',default='counts',help='Raw count layer, or X if X contains raw counts');p.add_argument('--gene-column',default=None);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 import anndata as ad
 h=ad.read_h5ad(a.h5ad,backed='r');meta=pd.read_csv(a.metadata,dtype={'cell_id':str})
 if not meta.cell_id.is_unique or not h.obs_names.is_unique:raise ValueError('Unique cell identifiers required.')
 index=h.obs_names.get_indexer(meta.cell_id)
 if np.any(index<0):raise ValueError('Metadata contains cell IDs absent from input.')
 source=h.X if a.layer=='X' else h.layers[a.layer]
 if getattr(source,'format_str',None)=='csc':source=source.to_memory()
 read_order=np.argsort(index)
 counts=source[index[read_order], :]
 counts=counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
 counts=counts[np.argsort(read_order)]
 if not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.rint(counts)):raise ValueError('Input must be raw integer counts, not transformed X.')
 genes=np.asarray(h.var_names if a.gene_column is None else h.var[a.gene_column]).astype(str)
 if len(set(genes))!=len(genes):raise ValueError('Duplicate gene names; preserve a documented unique measured-feature mapping.')
 a.output.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output/'counts.npz',counts=counts.astype(np.float32),genes=genes,obs_names=meta.cell_id.to_numpy(str));meta.to_csv(a.output/'metadata.csv',index=False);h.file.close()
 receipt(a.output,[a.h5ad,a.metadata],raw_count_layer=a.layer,gene_column=a.gene_column,n_cells=len(meta),n_genes=len(genes),alignment='exact cell ID, explicit metadata order')

if __name__=='__main__':main()
