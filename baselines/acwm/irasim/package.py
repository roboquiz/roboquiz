"""Create a source-only handoff archive with a reproducible content inventory."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parent
SKIP={'.git','__pycache__','.venv','work','.pytest_cache'}

def selected(path):
    parts=path.relative_to(ROOT).parts
    if set(parts)&SKIP:return False
    if parts[:2]==('vendor','IRASim'):
        rest=parts[2:]
        return bool(rest) and (rest[0] in {'models','diffusion','pretrained_models','README.md','LICENSE'}
            or rest==('sample','pipeline_trajectory2videogen.py'))
    return True

def main():
    files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and selected(p)
           and p.name!='SHA256SUMS.json' and p.suffix not in {'.pyc','.pt','.npz'}]
    checks={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    inventory=ROOT/'SHA256SUMS.json';inventory.write_text(json.dumps(checks,indent=2)+'\n')
    target=ROOT.parent/'irasim_threeview_handoff_20261113.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in files+[inventory]:archive.write(p,ROOT.name+'/'+str(p.relative_to(ROOT)))
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(digest+'  '+target.name+'\n')
    print(target);print('bytes',target.stat().st_size);print('sha256',digest)

if __name__=='__main__':main()
