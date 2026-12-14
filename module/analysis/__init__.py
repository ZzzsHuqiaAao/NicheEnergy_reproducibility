"""NicheEnergy manuscript analysis workflows.

Bound numerical-library threads before importing NumPy. Override with NICHEENERGY_ANALYSIS_THREADS if needed.
"""
import os
_threads = os.environ.get('NICHEENERGY_ANALYSIS_THREADS', '4')
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_name] = _threads
