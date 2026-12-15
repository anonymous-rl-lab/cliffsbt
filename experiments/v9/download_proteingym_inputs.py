#!/usr/bin/env python3
"""Fetch pinned official ProteinGym v1 shards and extract five assay tables."""
from pathlib import Path
import argparse,hashlib,json,urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

REVISION='1ea2aa10a328cc085b64328e790c54755fe32b10'
SHAS=['878ebe8029ead3ad76e0a5d082a67d32fa504128354c306983c79035576c9ba1','62e6ffb6f99400361c2a056ed3e88d8dfe7adcc4aa96f745cb5f89e73a4e19dc','a6ab95532f613aeab7db71f6264646c77d12f37dcda131dd5dd0b8b18abca4f2','cec079f4dc3f40efc1e7b87b5157f03ebd34a6b4193fc59532c7aa4f27c75e65','aba5c14a7a9b2abdf90ced45ea5aa9140e5726237ef47825294d08e7b7bc2cef']
PROTEINS={'HIS7':('HIS7_YEAST_Pokusaeva_2019',496137),'avGFP':('GFP_AEQVI_Sarkisyan_2016',51714),'AAV2':('CAPSD_AAV2S_Sinai_2021',42328),'GB1':('SPG1_STRSG_Wu_2016',149360),'cgreGFP':('D7PM05_CLYGR_Somermeyer_2022',24515)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--download-workers',type=int,default=5);args=ap.parse_args()
    b=args.output;b.mkdir(parents=True,exist_ok=True);cache=b/'official_shards';cache.mkdir(exist_ok=True);out=b/'proteingym';out.mkdir(exist_ok=True)
    def fetch(i):
        name=f'train-{i:05d}-of-00005.parquet';p=cache/name;u=f'https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1/resolve/{REVISION}/DMS_substitutions/{name}'
        if not p.exists():
            part=p.with_suffix('.part')
            with urllib.request.urlopen(u,timeout=120) as r,part.open('wb') as f:
                while True:
                    chunk=r.read(1024*1024)
                    if not chunk:break
                    f.write(chunk)
            part.replace(p)
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=SHAS[i]:raise RuntimeError(f'Unexpected source hash: {p}')
        print(f'verified {name}',flush=True)
        return dict(source_url=u,revision=REVISION,file=name,sha256=actual,bytes=p.stat().st_size)
    with ThreadPoolExecutor(args.download_workers) as pool:sources=list(pool.map(fetch,range(5)))
    extracted=[]
    for short,(dms,expected_n) in PROTEINS.items():
        parts=[pd.read_parquet(p,filters=[('DMS_id','==',dms)]) for p in sorted(cache.glob('*.parquet'))]
        df=pd.concat([d for d in parts if len(d)],ignore_index=True)
        assert len(df)==expected_n,(short,len(df),expected_n)
        p=out/f'proteingym_dms_{short}.parquet';df.to_parquet(p,index=False)
        extracted.append(dict(protein=short,DMS_id=dms,n_raw=len(df),file=str(p.relative_to(b)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        print(short,len(df),flush=True)
    (b/'protein_inputs_provenance.json').write_text(json.dumps({'dataset':'OATML-Markslab/ProteinGym_v1','revision':REVISION,'sources':sources,'extracted':extracted,'processing':'Filter by DMS_id; concatenate matching rows in original lexicographic shard order. Labels and scores are unchanged.','note':'Extracted parquet byte hashes depend on the parquet writer version; official source hashes define dataset identity.'},indent=2), encoding='utf-8', newline='\n')

if __name__=='__main__':main()
