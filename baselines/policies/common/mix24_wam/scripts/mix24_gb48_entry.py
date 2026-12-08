"""Mix24 GB48 entry: preserve the normal trainer, save early recovery points."""
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / 'legacy'))
import train as trainer

original_arguments = trainer.arguments
original_should_save = trainer.should_save_checkpoint
original_validate_resume = trainer.validate_resume_contract


def arguments():
    args = original_arguments()
    args.gb48_early_save_every = 200
    args.gb48_early_save_until = 2000
    return args


def should_save(args, step):
    early = (step <= args.gb48_early_save_until and
             step % args.gb48_early_save_every == 0)
    return original_should_save(args, step) or (
        early and not args.diagnostic_no_checkpoints)


def validate_resume(old, metadata):
    original_validate_resume(old, metadata)
    for name in ('gb48_early_save_every', 'gb48_early_save_until'):
        if old.get(name) != metadata.get(name):
            raise ValueError(f'Resume mismatch for {name}: {old.get(name)} != {metadata.get(name)}')


trainer.arguments = arguments
trainer.should_save_checkpoint = should_save
trainer.validate_resume_contract = validate_resume
runpy.run_path(str(here / 'mix24_train.py'), run_name='__main__')
