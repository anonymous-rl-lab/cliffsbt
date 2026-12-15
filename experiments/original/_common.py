"""Shared offline entry-point utilities; importing this file has no side effects."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / 'data/cached/original'
RESULTS = ROOT / 'data/original'

def parser(description: str, name: str):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--check',action='store_true',help='Report inputs/dependencies only; no training, downloads, or output writes.')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/original'/name,help='New output directory; supplied evidence is never overwritten.')
    return p

def readiness(name,paths,dependencies=(),notes=()):
    files=[{'path':str(Path(p)),'exists':Path(p).exists()} for p in paths]
    deps=[{'module':m,'available':importlib.util.find_spec(m) is not None} for m in dependencies]
    report={'entry':name,'ready':all(r['exists'] for r in files) and all(r['available'] for r in deps),'inputs':files,'dependencies':deps,'scope':'presence check only; no numerical or training validation implied','notes':list(notes)}
    return report

def check_or_require(args,report):
    if args.check:
        print(json.dumps(report,indent=2));return True
    if not report['ready']:
        print(json.dumps(report,indent=2));raise SystemExit('Required local inputs or dependencies are missing. Nothing was downloaded.')
    return False

def output_dir(path: Path):
    p=path.resolve()
    for protected in [ROOT/'data',ROOT/'src',ROOT/'experiments',ROOT/'vendor']:
        if p==protected or protected in p.parents:raise ValueError('Output must not overwrite data, source, or vendor directories.')
    p.mkdir(parents=True,exist_ok=True);return p

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_typed_cache(path):
    import numpy as np
    def decode(x):
        if isinstance(x,dict):
            if '__ndarray__' in x:return np.asarray(decode(x['__ndarray__']),dtype=x['dtype']).reshape(x['shape'])
            if '__float__' in x:return float(x['__float__'])
            return {k:decode(v) for k,v in x.items()}
        if isinstance(x,list):return [decode(v) for v in x]
        return x
    return decode(json.loads(gzip.decompress(Path(path).read_bytes())))

def call_main(file,argv,search=()):
    import runpy
    for p in [ROOT,ROOT/'src',*search]:sys.path.insert(0,str(p))
    previous=sys.argv[:]
    try:sys.argv=[str(file),*map(str,argv)];runpy.run_path(str(file),run_name='__main__')
    finally:sys.argv=previous
