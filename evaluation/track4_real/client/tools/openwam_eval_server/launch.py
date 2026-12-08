"""Launch the EE wrapper with the original process environment, if captured.

The deployment parent writes .deployment/original_process.json with mode 0600
before stopping the existing model. Environment contents are never printed.
This executable only starts a policy server, never robot control.
"""
import argparse
import json
import os
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', required=True)
    parser.add_argument('--ckpt-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, default=8848)
    args = parser.parse_args()
    if not Path(args.ckpt_dir).is_dir():
        parser.error('checkpoint directory is unavailable')
    if re.fullmatch(r'cuda:\d+', args.device) is None or not 1 <= args.port <= 65535:
        parser.error('device must be cuda:N and port must be in 1..65535')
    runtime = Path(args.runtime_root).resolve()
    snapshot = runtime / '.deployment' / 'original_process.json'
    old = json.loads(snapshot.read_text()) if snapshot.is_file() else {}
    env = dict(old.get('environment', os.environ))
    env['PYTHONPATH'] = str(runtime) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['PYTHONUNBUFFERED'] = '1'
    source = os.environ.get('OPENWAM_ROOT')
    if not source:
        parser.error('Set OPENWAM_ROOT to the installed OpenWAM source')
    executable = os.environ.get('OPENWAM_PYTHON', old.get('executable', '/root/miniforge/bin/python3.12'))
    command = [executable, '-m', 'tools.openwam_eval_server.server', '--openwam-root', source,
               '--ckpt-dir', args.ckpt_dir, '--device', args.device,
               '--host', '127.0.0.1', '--port', str(args.port)]
    os.chdir(old.get('cwd', source))
    os.execve(executable, command, env)


if __name__ == '__main__':
    main()
