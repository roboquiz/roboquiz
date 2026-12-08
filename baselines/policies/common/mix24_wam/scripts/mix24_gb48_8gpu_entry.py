"""Mix24 trainer entry with early recoverable checkpoints for the 8-GPU run."""
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / 'legacy'))
import train as trainer

EARLY_STEPS = [50, 100, 150, 200, 400, 600, 800, 1000, 1500, 2000]
original_arguments = trainer.arguments
original_should_save = trainer.should_save_checkpoint
original_validate_resume = trainer.validate_resume_contract


def arguments():
    args = original_arguments()
    args.gb48_8gpu_early_steps = list(EARLY_STEPS)
    return args


def should_save(args, step):
    return original_should_save(args, step) or (
        step in args.gb48_8gpu_early_steps and not args.diagnostic_no_checkpoints)


def validate_resume(old, metadata):
    original_validate_resume(old, metadata)
    key = 'gb48_8gpu_early_steps'
    if old.get(key) != metadata.get(key):
        raise ValueError(f'Resume checkpoint schedule mismatch: {key}')


trainer.arguments = arguments
trainer.should_save_checkpoint = should_save
trainer.validate_resume_contract = validate_resume
runpy.run_path(str(here / 'mix24_train.py'), run_name='__main__')
