"""Reproduce PA-heavy model training and endpoint risk only, retaining the original random draws."""
from pathlib import Path
import os, sys, csv, hashlib
from types import SimpleNamespace
root=Path(__file__).resolve().parent
repo=Path(sys.argv[1]).resolve()
os.chdir(repo)
sys.path[:0]=[str(repo/'src'), str(repo)]
sys.dont_write_bytecode=True
source=Path('experiments/reproduction/_impl/run_physical_rf_local_moment_arrival.py')
if hashlib.sha256(source.read_bytes()).hexdigest()!='f450fc6c0b230f922beccfc039ddd6b91255e1b4eacbad0a70212b8cc4033660':
    raise ValueError('Expected original v12 arrival script.')
s=source.read_text()
s=s[:s.index('    # Pure t=0')]+'    PWR_SCHEDULES = PWR_SCHEDULES[-1:]\n'+s[s.index('    # Unseen deployment streams'):]
s=s[:s.index('        # Clean single-waveform anchor margins')]+'        for snm, dth in PWR_SCHEDULES:\n'+s[s.index('            Xs_n = pwr_streams[snm]'):s.index('            ito_rows.append(')]
s+='            print(sd_i, snm, t_obs, rc.max(), rc[-1], rc.tolist())\n'
# Save intermediate results as CSV. Each row has t_obs from supplied fallback, whether any crossing occurred, and each risk.
s+='            writer.writerow([sd_i, snm, t_obs, bool(rc.max() >= BETA_CLIFF), rc.max(), rc[-1], *rc.tolist()])\n'
exec(s)
with (root/'review_pa.csv').open('w') as handle:
    writer=csv.writer(handle)
    writer.writerow(['seed','sched','t_obs','crossed','max_error','end_error',*[f't{t}' for t in range(25)]])
    run(SimpleNamespace(output_dir=None))
