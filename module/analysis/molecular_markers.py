"""Measured RNA niche markers and within-cell-identity contrasts.

Inputs: counts NPZ (counts, genes, obs_names) and exactly aligned metadata CSV
(cell_id, niche, receiver). RNA counts must be raw and nonnegative. CosMx raw
vendor row mapping must be verified before this command.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from ._io import aligned_metadata, receipt
from ._kernels.molecular import de, bh
from ._kernels.cortex import de_test, select_markers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--dataset',choices=['wholebrain','cosmx','mtg','stg'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with np.load(a.counts,allow_pickle=False) as pack:
        counts=np.asarray(pack['counts'],np.float32);genes=pack['genes'].astype(str);ids=pack['obs_names'].astype(str)
    cells=aligned_metadata(a.metadata,ids)
    if len(set(genes))!=len(genes) or counts.shape!=(len(cells),len(genes)) or not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.rint(counts)):
        raise ValueError('Require unique genes and finite nonnegative raw integer counts.')
    totals=counts.sum(1)
    if np.any(totals<=0):raise ValueError('Zero-library cells are not part of the frozen protocol.')
    # Use sparse multiplication for whole-brain CP10k normalization.
    linear=(sparse.diags(10000/totals)@sparse.csr_matrix(counts)).toarray().astype(np.float32) if a.dataset=='wholebrain' else counts/totals[:,None]*10000
    x=np.log1p(linear).astype(np.float32)
    cortex=a.dataset in ('mtg','stg')
    section=None
    if cortex:
        if 'section' not in cells:raise ValueError('Cortical metadata requires section; sections must not be pooled.')
        section=sorted(cells.section.unique())[0];mask=cells.section.eq(section).to_numpy()
        tested=(counts[mask]>0).sum(0)>=10
        genes=genes[tested];x=x[mask][:,tested];linear=linear[mask][:,tested];counts=counts[mask][:,tested]
        cells=cells.loc[mask].reset_index(drop=True)
    if cortex:
        # Preserve the cortical auxiliary analysis's .1 pseudocount; main WB/CosMx use .001.
        d=de_test(x,linear,counts>0,cells.niche.to_numpy(),genes)
        selected=select_markers(d,per_niche=2)
        table=pd.crosstab(cells.receiver,cells.niche)
        eligible=table[(table>=50).sum(1)>=2].sum(1).sort_values(ascending=False).head(8).index
        min_in,min_out=50,100
    else:
        names,codes=np.unique(cells.niche.astype(str),return_inverse=True)
        if len(names)<2:raise ValueError('Need at least two niches.')
        d,means,fracs=de(x,linear,codes,genes,names)
        selected=[];used=set()
        for name in names:
            rank=d[(d.niche==name)&d.marker].sort_values(['z','log2fc','gene'] if a.dataset=='wholebrain' else ['z','gene'],ascending=[False,False,True] if a.dataset=='wholebrain' else [False,True])
            for record in rank.to_dict('records'):
                if record['gene'] not in used:
                    selected.append(record);used.add(record['gene'])
                    break
        selected=pd.DataFrame(selected)
        table=pd.crosstab(cells.receiver,cells.niche)
        min_total,min_in,min_out=(300,50,100) if a.dataset=='wholebrain' else (100,30,50)
        eligible=table[(table.sum(1)>=min_total)&((table>=min_in).sum(1)>=2)].sum(1).sort_values(ascending=False)
        if a.dataset=='cosmx':eligible=eligible[~eligible.index.isin(['unknown','dirt','undefined'])]
        eligible=eligible.head(8).index
    within=[]
    for receiver in eligible:
        mask=cells.receiver.eq(receiver).to_numpy()
        if cortex:dd=de_test(x[mask],linear[mask],counts[mask]>0,cells.niche.to_numpy()[mask],genes,min_in,min_out)
        else:
            names,codes=np.unique(cells.niche.to_numpy()[mask],return_inverse=True)
            dd,_,_=de(x[mask],linear[mask],codes,genes,names)
            dd=dd[(dd.n_in>=min_in)&(dd.n_out>=min_out)]
        dd['receiver']=receiver;within.append(dd)
    rd=pd.concat(within,ignore_index=True) if within else pd.DataFrame()
    if len(rd) and not cortex:
        rd['q_contrast']=rd.q;rd['q']=bh(rd.p.to_numpy())
        if cortex:rd['qualified']=(rd.q<.05)&(rd.log2fc>=.5)&(rd.detect_in>=.1)&((rd.detect_in-rd.detect_out)>=.05)
        else:rd['marker']=(rd.q<.05)&(rd.log2fc>=.5)&(rd.fraction_in>=.1)&((rd.fraction_in-rd.fraction_out)>=.05)
    a.output.mkdir(parents=True,exist_ok=True)
    d.to_csv(a.output/'niche_gene_de.csv.gz',index=False)
    pd.DataFrame(selected).to_csv(a.output/'selected_niche_markers.csv',index=False)
    rd.to_csv(a.output/'receiver_gene_de.csv.gz',index=False)
    pd.crosstab(cells.niche,cells.receiver,normalize='index').to_csv(a.output/'niche_receiver_composition.csv')
    receipt(a.output,[a.counts,a.metadata],dataset=a.dataset,n_cells=len(cells),n_genes=len(genes),receivers=list(eligible),statistical_unit='cell-level descriptive association; not independent biological replicates',normalization='CP10k and log1p without spatial smoothing',log2fc_pseudocount=.1 if cortex else .001,display_section=section,within_identity_BH='per contrast (cortical auxiliary analysis)' if cortex else 'all eligible receiver-niche-gene tests')


if __name__=='__main__':main()
