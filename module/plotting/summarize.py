"""Recompute current benchmark means, sample SEM, and descriptive Total offline.

The shipped 458 per-seed records reconstruct all 232 displayed rows. The 610-slot
ledger distinguishes adopted, failed, and unreported slots in a ten-seed plan.
"""
from __future__ import annotations
import hashlib
import argparse
import csv
import math
from pathlib import Path
import statistics
from model.benchmarking.common import SOURCE_DATA, write


def finite(value):
    try:return math.isfinite(float(value))
    except (TypeError, ValueError):return False


def summarize(source):
    source=Path(source)
    with (source/'benchmark_seed_axes.csv').open() as stream:seeds=list(csv.DictReader(stream))
    with (source/'Fig02_benchmark_complete_roster.csv').open() as stream:roster=list(csv.DictReader(stream))
    result=[]
    for row in roster:
        if row['axis']=='Total':continue
        values=[float(run[row['axis']]) for run in seeds if run['dataset']==row['dataset'] and run['method']==row['method'] and finite(run[row['axis']])]
        result.append(dict(dataset=row['dataset'],method=row['method'],axis=row['axis'],
            mean=statistics.mean(values) if values else None,
            sem=statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None,
            n_valid_runs=len(values),status='observed' if values else 'not_available'))
    bounds={}
    for dataset in sorted({r['dataset'] for r in result}):
        axes=['CT','Niche'] if dataset=='CosMx' else ['Batch','CT','Niche']
        bounds[dataset]={}
        for axis in axes:
            values=[r['mean'] for r in result if r['dataset']==dataset and r['axis']==axis and r['mean'] is not None]
            bounds[dataset][axis]={'min':min(values),'max':max(values),'span':max(values)-min(values)}
        for method in sorted({r['method'] for r in result if r['dataset']==dataset}):
            rows=[r for r in result if r['dataset']==dataset and r['method']==method]
            if all(r['mean'] is not None for r in rows):
                score=statistics.mean((r['mean']-bounds[dataset][r['axis']]['min'])/bounds[dataset][r['axis']]['span'] for r in rows)
                count=min(r['n_valid_runs'] for r in rows)
            else:score=None;count=0
            result.append(dict(dataset=dataset,method=method,axis='Total',mean=score,sem=None,n_valid_runs=count,status='observed' if count else 'not_available'))
    return result,bounds,roster


def validate(source=SOURCE_DATA):
    actual,bounds,reference=summarize(source)
    current={(r['dataset'],r['method'],r['axis']):r for r in actual}
    worst=0.
    for row in reference:
        key=row['dataset'],row['method'],row['axis'];got=current[key]
        if got['n_valid_runs']!=int(row['n_valid_runs']):raise AssertionError((key,'denominator mismatch'))
        for field in ['mean','sem']:
            if finite(row[field]):
                if got[field] is None:raise AssertionError((key,field,'missing recomputed value'))
                difference=abs(float(row[field])-got[field]);worst=max(worst,difference)
                if difference>1e-10:raise AssertionError((key,field,difference))
            elif got[field] is not None:raise AssertionError((key,field,'unexpected finite value'))
    with (Path(source)/'benchmark_seed_status.csv').open() as stream:ledger=list(csv.DictReader(stream))
    with (Path(source)/'benchmark_seed_axes.csv').open() as stream:
        seed_rows = list(csv.DictReader(stream))
    with (Path(source)/'valid_run_counts.csv').open() as stream:
        coverage = list(csv.DictReader(stream))
    def seed_key(row):
        return row['dataset'], row['method'], int(row['seed'])
    pairs = {(r['dataset'],r['method']) for r in reference}
    pair_counts = {(r['dataset'],r['method']) for r in coverage}
    if len(current) != len(reference) or len(pairs) != len(coverage) or pairs != pair_counts:
        raise AssertionError('Duplicate or missing benchmark groups')
    if any(int(r['n_valid_runs']) != current[(r['dataset'],r['method'],'CT')]['n_valid_runs'] for r in coverage):
        raise AssertionError('Mismatch with valid-run counts')
    if any(r['status'] not in ('VALID_ADOPTED','TRAINING_FAILED','NOT_IN_ADOPTED_RUN_SET') for r in ledger):
        raise AssertionError('Unknown seed status')
    valid_keys = {seed_key(r) for r in ledger if r['status'] == 'VALID_ADOPTED'}
    if len(seed_rows) != len(valid_keys) or {seed_key(r) for r in seed_rows} != valid_keys:
        raise AssertionError('Per-seed scores and ledger differ')
    with (Path(source)/'source_level_records.csv').open() as stream:
        sources = list(csv.DictReader(stream))
    if len(sources) != len(valid_keys) or {seed_key(r) for r in sources} != valid_keys:
        raise AssertionError('Provenance differs from adopted runs')
    tables = {r['source'] for r in seed_rows}
    digests = {name: hashlib.sha256((Path(source)/name).read_bytes()).hexdigest() for name in tables}
    expected = {seed_key(r): (r['source'], digests[r['source']]) for r in seed_rows}
    if any((r['source_table'], r['source_sha256']) != expected[seed_key(r)] for r in sources):
        raise AssertionError('Input component tables differ from the per-seed records')
    with (Path(source)/'seed_coverage.csv').open() as stream:
        index = list(csv.DictReader(stream))
    if len(index) != len(pairs) or {(r['dataset'], r['method']) for r in index} != pairs:
        raise AssertionError('Missing dataset or method in seed coverage')
    statuses = {'valid_seeds': 'VALID_ADOPTED', 'failed_seeds': 'TRAINING_FAILED',
                'unreported_seeds': 'NOT_IN_ADOPTED_RUN_SET'}
    for entry in index:
        pair = entry['dataset'], entry['method']
        if int(entry['n_valid_runs']) != current[(*pair, 'CT')]['n_valid_runs']:
            raise AssertionError((pair, 'incorrect seed count'))
        for field, status in statuses.items():
            expected = sorted(int(r['seed']) for r in ledger if seed_key(r)[:2] == pair and r['status'] == status)
            if list(map(int, entry[field].split())) != expected:
                raise AssertionError((pair, field, 'inconsistent seed list'))
    for r in seed_rows:
        axes = ['CT','Niche'] if r['dataset'] == 'CosMx' else ['Batch','CT','Niche']
        if not all(finite(r[axis]) for axis in axes):
            raise AssertionError((seed_key(r),'incomplete raw axes'))
    for dataset in ['MTG','STG','WB','CosMx','CRC']:
        seeds = sorted(seed for ds, method, seed in valid_keys if ds == dataset and method == 'NicheEnergy')
        if seeds != list(range(10)):
            raise AssertionError((dataset,'expected NicheEnergy seeds 0–9'))
    if len(ledger)!=len(pairs)*10:raise AssertionError('Incomplete ten-seed ledger')
    for pair in pairs:
        rows=[r for r in ledger if (r['dataset'],r['method'])==pair]
        if sorted(int(r['seed']) for r in rows)!=list(range(10)):raise AssertionError((pair,'missing/duplicate seed'))
        count=sum(r['status']=='VALID_ADOPTED' for r in rows)
        if count!=current[(*pair,'CT')]['n_valid_runs']:raise AssertionError((pair,'ledger denominator mismatch'))
    return dict(status='PASS',compared_display_rows=len(reference),valid_seed_runs=sum(r['status']=='VALID_ADOPTED' for r in ledger),
        planned_slots=len(ledger),failed_slots=sum(r['status']=='TRAINING_FAILED' for r in ledger),
        slots_not_in_adopted_run_set=sum(r['status']=='NOT_IN_ADOPTED_RUN_SET' for r in ledger),
        max_absolute_numeric_difference=worst,total_error_bars=False,retraining_performed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SOURCE_DATA)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result,bounds,_=summarize(args.source);report=validate(args.source)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'benchmark_means_sem.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['dataset','method','axis','mean','sem','n_valid_runs','status']);writer.writeheader();writer.writerows(result)
    write(args.output/'normalization.json',bounds);write(args.output/'validation.json',report)
    print(report)

if __name__=='__main__':main()
