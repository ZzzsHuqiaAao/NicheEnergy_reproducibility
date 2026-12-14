"""Recompute the published 70-state, seven-neighbor and 54-protein families.

This fast replay starts from bundled patient summaries. It does not replace a
full raw-data/model rerun. Every family, including negative results, is retained.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from ._kernels.state_statistics import basic_test,bh
from ._kernels.paired_neighborhood import paired_tests,CATS
from ._kernels.protein_statistics import paired_stats
from ._io import receipt

ROOT=Path(__file__).resolve().parent


def compare(frame,reference,keys,columns,tolerance=1e-10):
    left=frame.set_index(keys).sort_index();right=reference.set_index(keys).sort_index()
    if not left.index.equals(right.index):raise AssertionError('Missing or duplicated endpoint rows.')
    errors={}
    for column in columns:
        x=left[column].to_numpy(float);y=right[column].to_numpy(float)
        if not np.array_equal(np.isnan(x),np.isnan(y)):raise AssertionError(f'NA mismatch: {column}')
        error=float(np.nanmax(np.abs(x-y),initial=0));errors[column]=error
        if error>tolerance:raise AssertionError(f'{column} mismatch: {error}')
    return errors


def replay(source,output):
    output.mkdir(parents=True,exist_ok=True);families=[];inputs=[]
    for dataset,receivers in [('CRC',['CD8_T','Macrophage','Tumour']),('SEA_AD',['L23_IT','Oligodendrocyte'])]:
        for receiver in receivers:
            base=source/'state_screen'/dataset/receiver
            pp=base/'patient_state_fractions.csv';dp=base/'donors.csv'
            mat=pd.read_csv(pp,index_col=0);mat.index=mat.index.astype(str)
            donors=pd.read_csv(dp,index_col=0);donors.index=donors.index.astype(str)
            tt=basic_test(mat,donors,'case',bootstrap=True);tt['receiver']=receiver;tt['dataset']=dataset
            families.append(tt);inputs.extend([pp,dp])
    state=pd.concat(families,ignore_index=True);state['q']=bh(state.p)
    if len(state)!=70:raise AssertionError('Joint correction requires all 70 state tests.')
    ref=source/'crc/state_abundance_screen.csv';inputs.append(ref)
    checks={'state_70':compare(state,pd.read_csv(ref),['dataset','receiver','feature','endpoint'],['effect','p','q','ci_low','ci_high','mean0','mean1'])}
    state.to_csv(output/'state_abundance_screen_recomputed.csv',index=False)
    path=source/'crc/paired_neighbor_patient_composition.csv';inputs.append(path)
    pair=pd.read_csv(path,dtype={'donor':str});donors=sorted(pair.donor.unique(),key=int)
    first=pair[pair.S1].set_index('donor').loc[donors,CATS];other=pair[~pair.S1].set_index('donor').loc[donors,CATS]
    neighbors=paired_tests(first,other,CATS)
    ref=source/'crc/paired_neighbor_tests.csv';inputs.append(ref)
    checks['neighbor_7']=compare(neighbors,pd.read_csv(ref),['feature'],['effect','p','q_family','ci_low','ci_high','S1_mean','other_mean'])
    neighbors.to_csv(output/'paired_neighbor_tests_recomputed.csv',index=False)
    path=source/'crc/protein_primary_patient_means.csv';inputs.append(path)
    protein=pd.read_csv(path,dtype={'donor':str})
    names=[c for c in protein if c not in ['donor','S1','CD30','MMP12']]
    if len(names)!=54:raise AssertionError('All 54 eligible proteins must enter BH.')
    # Sort donor strings lexicographically before paired protein tests.
    first=protein[protein.S1].set_index('donor').sort_index();other=protein[~protein.S1].set_index('donor').sort_index()
    delta=first[names]-other[names]
    tests=pd.DataFrame([dict(feature=c,S1_mean=first[c].mean(),nonS1_mean=other[c].mean(),**paired_stats(delta[c])) for c in names]);tests['q']=bh(tests.p)
    ref=source/'crc/source_QC_corrected_protein_primary_tests.csv';inputs.append(ref)
    checks['protein_54']=compare(tests,pd.read_csv(ref),['feature'],['effect','p','q','ci_low','ci_high','S1_mean','nonS1_mean'])
    tests.to_csv(output/'protein_primary_tests_recomputed.csv',index=False)
    receipt(output,inputs,status='PASS',checks=checks,tested_families={'state':70,'neighbors':7,'proteins':54},scope='Patient-summary numerical replay; no model training or raw-data preprocessing rerun.')
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'source_data')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(replay(a.source,a.output),indent=2))


if __name__=='__main__':main()
