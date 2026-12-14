"""Frozen expression-anchor -> z -> s Xenium tumor interface workflow.

Pass a clean two-section count h5ad and a directory containing
obs_names.npy plus nicheenergy_interface_{z,s}_seed{0,1,2}.npy. These must be
neighbor-to-focal model runs, not population-clustering/energy representations.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import receipt
from ._kernels import xenium_graph as graph, xenium_markers as markers
from ._kernels.xenium_metrics import tumour_side_boundary,reference_tumour_side_boundary,binary_metrics,boundary_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--h5ad',type=Path,required=True)
    p.add_argument('--latent-dir',type=Path,required=True)
    p.add_argument('--reference',type=Path,help='Optional evaluation-only CSV: obs_name, identity; exactly aligned')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    counts,genes,ids,cellids,sections,xy=markers.load_counts_and_metadata(a.h5ad)
    features,diagnostics=markers.fixed_marker_scores(markers.cp10k_log1p(counts),genes,sections)
    probs,model,zpaths,zdiag=markers.marker_to_z_probabilities(a.latent_dir,ids,sections,features.positive_anchor.to_numpy(),features.negative_anchor.to_numpy())
    p0=np.mean(np.column_stack([probs[s] for s in (0,1,2)]),axis=1).astype(np.float32)
    edges,dist,slices,gdiag=graph.build_graph(sections,xy,30.,6)
    ranks,_,spaths=markers.load_s_edge_ranks(graph,a.latent_dir,ids,sections,edges,slices,250000)
    result=graph.structured_decode(p0,ranks,edges,dist,graph.adjacency_from_edges(edges,len(ids)),20.)
    # Evaluate tumour-side interface endpoints.
    interface=tumour_side_boundary(result.domain,edges)
    a.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(obs_name=ids,section=sections,x=xy[:,0],y=xy[:,1],p=p0,q=result.q,tumor=result.domain,interface=interface)).to_csv(a.output/'predictions.csv.gz',index=False)
    np.savez_compressed(a.output/'graph.npz',edges=edges,spatial_distance_um=dist,s_edge_rank_ensemble=ranks)
    np.savez_compressed(a.output/'readout_models.npz',**model)
    inputs=[a.h5ad,*zpaths,*spaths]
    if a.reference:
        ref=pd.read_csv(a.reference,dtype={'obs_name':str})
        if not np.array_equal(ref.obs_name,ids):raise ValueError('Reference IDs do not match. No reference is used in construction.')
        tumor=ref.identity.isin(['DCIS_1','DCIS_2','Invasive_Tumor','Prolif_Invasive_Tumor']).to_numpy()
        known=~ref.identity.isin(['Unlabeled','T_Cell_&_Tumor_Hybrid','Stromal_&_T_Cell_Hybrid']).to_numpy() & ref.identity.notna().to_numpy()
        reference=reference_tumour_side_boundary(tumor,known,edges);rows=[]
        for section in ('Rep_1','Rep_2'):
            sel=sections==section
            bm=binary_metrics(tumor[sel&known],result.domain[sel&known])
            band,geometry=boundary_metrics(section,'NicheEnergy',np.flatnonzero(sel&known&interface),np.flatnonzero(sel&reference),xy)
            rows.append(dict(section=section,tumor_f1=bm['f1'],tumor_iou=bm['iou'],interface_f1_20um=band[2]['f1'],assd_um=geometry['assd_um'],hd95_um=geometry['symmetric_hd95_um']))
        pd.DataFrame(rows).to_csv(a.output/'metrics.csv',index=False);inputs.append(a.reference)
    receipt(a.output,inputs,model_seeds=[0,1,2],graph=gdiag,marker_modules=markers.MODULES,downstream_fit_seed=20260825,graph_cutoff_um=30,mutual_k=6,spatial_weight_scale_um=20,updates=5,anchor_weight=.8,edge_weight='exp(-2*r^2)',min_component_cells=20,min_high_confidence_cells=5,statistical_unit='two serial sections from one patient')


if __name__=='__main__':main()
