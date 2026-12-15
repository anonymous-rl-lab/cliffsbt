#!/usr/bin/env python3
"""Train the archived small CNNs or evaluate them on locally supplied official CIFAR-10-C."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from _common import ROOT,HERE,parser,readiness,check_or_require,call_main
CORRUPTIONS=('gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression')
def main():
    p=parser(__doc__,'cifar_pipeline');p.add_argument('--stage',choices=['train','evaluate'],default='evaluate');p.add_argument('--data-root',type=Path,default=None);p.add_argument('--archive',type=Path,default=ROOT/'data/external/CIFAR-10-C.tar');p.add_argument('--checkpoint-dir',type=Path,default=ROOT/'outputs/experiments/original/cifar_training');p.add_argument('--run',action='store_true');p.add_argument('--epochs',type=int,default=8);a=p.parse_args()
    if a.data_root is None:a.data_root=ROOT/('data/external/cifar' if a.stage=='train' else 'data/external/cifar/CIFAR-10-C')
    if a.out==ROOT/'outputs/experiments/original/cifar_pipeline':a.out=ROOT/('outputs/experiments/original/cifar_training' if a.stage=='train' else 'outputs/experiments/original/cifar_evaluation')
    if a.stage=='train':inputs=[a.data_root/'cifar-10-batches-py/data_batch_1',a.data_root/'cifar-10-batches-py/test_batch']
    else:inputs=[a.data_root/'labels.npy',a.archive,a.data_root.parent/'cifar-10-batches-py/test_batch',*[a.data_root/f'{c}.npy' for c in CORRUPTIONS],*[a.checkpoint_dir/f'model_seed{s}.pt' for s in [31,47,61]]]
    r=readiness('original_cifar_'+a.stage,inputs,['numpy','torch','torchvision'],['No data are downloaded. Original image archives and checkpoints are not bundled. Training/evaluation was not run during packaging.'])
    if check_or_require(a,r):return
    if not a.run:p.error('Use --run to start model work, or --check for the input report.')
    if a.stage=='train':file='run_cifar10_multiseed_pilot.py';argv=['--data-root',a.data_root.resolve(),'--out',a.out.resolve(),'--epochs',a.epochs]
    else:file='run_cifar10c_official.py';argv=['--data-root',a.data_root.resolve(),'--archive',a.archive.resolve(),'--checkpoint-dir',a.checkpoint_dir.resolve(),'--out',a.out.resolve()]
    call_main(HERE/'cifar/src'/file,argv,[HERE/'cifar/src'])
if __name__=='__main__':main()
