"""Export a trusted training checkpoint without optimizer/RNG objects."""
import argparse
from pathlib import Path
import torch

def main(a):
    source=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    dest=Path(a.output)
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save({k:source[k] for k in ['model','ema','step','config','provenance']},dest)
    torch.load(dest,map_location='cpu',weights_only=True)
    print(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);main(p.parse_args())
