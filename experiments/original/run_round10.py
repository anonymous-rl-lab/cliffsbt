#!/usr/bin/env python3
"""Re-run the four-arm shared-stream RF training intervention from generated waveforms."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import sys
from _common import ROOT,HERE,parser,readiness,check_or_require,call_main

def main():
    p=parser(__doc__,'round10_training')
    p.add_argument('--config',type=Path,default=HERE/'rf/configs/formal_round10_training_intervention_v1.json')
    p.add_argument('--run',action='store_true',help='Explicitly start waveform generation and ExtraTrees training.')
    p.add_argument('--calibration-only',action='store_true')
    args=p.parse_args()
    report=readiness('original_round10_training',[args.config,ROOT/'vendor/torchsig_source_runtime/torchsig_official_source_numpy_runtime.py'],['numpy','pandas','scipy','sklearn','matplotlib','torch'],['Five seeds × four arms; 2,000 training examples; 240 trees; 21-window shared evaluation. No data download. Full training was not run during packaging.'])
    if check_or_require(args,report):return
    if not args.run:p.error('Use --run to start the full experiment, or --check for a read-only check.')
    sys.path.insert(0,str(ROOT))
    from vendor.torchsig_source_runtime import install_runtime
    install_runtime()
    argv=['--config',args.config.resolve(),'--output-dir',args.out.resolve()]
    if args.calibration_only:argv+=['--calibration-only']
    call_main(HERE/'rf/src/run_round10_training_intervention.py',argv,[HERE/'rf/src'])
if __name__=='__main__':main()
