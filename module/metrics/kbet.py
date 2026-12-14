"""kBET with explicit per-cell-type eligibility and numerical-failure audit."""
from model.benchmarking.common import write as dump

def kbet_with_audit(neighbors,batches,labels,dest):
    """Observe native eligibility/failures without changing its calculation."""
    import importlib
    import numpy as np
    import pandas as pd
    import scipy.sparse.csgraph
    km=importlib.import_module('scib_metrics.metrics._kbet')
    graph=neighbors.knn_graph_connectivities
    plans=[]
    for label in np.unique(labels):
        mask=labels==label
        part=graph[mask,:][:,mask];part.sort_indices()
        batch=batches[mask];size=len(batch)
        row=dict(cell_type=str(label),n_total=size,n_batches=int(len(np.unique(batch))),
                 diffusion_requested=False,n_cells_passed_to_kbet=0)
        if size<10 or row['n_batches']==1:
            row['eligibility']='metric_skipped_small_or_single_batch'
        else:
            k0=min(70,max(10,int(np.floor(pd.Series(batch).value_counts().mean()/4))))
            if k0*size>=2**31-1:k0=int(np.floor((2**31-1)/size))
            count,component=scipy.sparse.csgraph.connected_components(part,connection='strong')
            sizes=pd.Series(component).value_counts()
            eligible=np.flatnonzero(np.isin(component,sizes[sizes>=3*k0].index))
            row.update(k0=k0,n_components=int(count),n_component_eligible=int(len(eligible)))
            if count==1:
                row.update(eligibility='all_class_cells',diffusion_requested=True,expected_n=size)
            elif len(eligible)/size>=.75:
                row.update(eligibility='large_components_at_least_75_percent',
                           diffusion_requested=True,expected_n=int(len(eligible)))
            else:row['eligibility']='native_zero_insufficient_component_coverage'
        plans.append(row)
    calls=[];tests=[]
    old_diffusion=km.diffusion_nn;old_kbet=km.kbet
    def tracked_diffusion(x,*a,**kw):
        entry=dict(n_cells=int(x.shape[0]),n_comps=int(kw.get('n_comps',100)),success=False)
        try:
            answer=old_diffusion(x,*a,**kw);entry['success']=True
            return answer
        except Exception as exc:
            entry['error']=f'{type(exc).__name__}: {exc}';raise
        finally:
            calls.append(entry);dump(dest/'diffusion_calls.json',calls)
    def tracked_kbet(*a,**kw):
        answer=old_kbet(*a,**kw)
        stats,pvalues=np.asarray(answer[1]),np.asarray(answer[2])
        tests.append(dict(n_cells=int(len(stats)),finite_statistics=int(np.isfinite(stats).sum()),
                          finite_pvalues=int(np.isfinite(pvalues).sum())))
        dump(dest/'kbet_test_finiteness.json',tests)
        return answer
    km.diffusion_nn=tracked_diffusion;km.kbet=tracked_kbet
    try:score,frame=km.kbet_per_label(neighbors,batches,labels,return_df=True)
    finally:km.diffusion_nn=old_diffusion;km.kbet=old_kbet
    iterator=iter(calls);test_iter=iter(tests)
    for row in plans:
        if row['diffusion_requested']:
            call=next(iterator)
            assert call['n_cells']==row['expected_n']
            row.update(diffusion_success=call['success'])
            if call['success']:
                test=next(test_iter)
                assert test['n_cells']==call['n_cells']
                row.update(n_cells_passed_to_kbet=call['n_cells'],**test)
            else:
                row.update(eligibility='native_zero_diffusion_failure',error=call.get('error',''))
        value=float(frame.loc[frame.cluster.eq(row['cell_type']),'kBET'].iloc[0])
        row['kBET']=value if np.isfinite(value) else None
    assert next(iterator,None) is None and next(test_iter,None) is None
    pd.DataFrame(plans).to_csv(dest/'kbet_per_cell_type_coverage.csv',index=False)
    dump(dest/'kbet_per_cell_type_coverage.json',plans)
    return score,frame
