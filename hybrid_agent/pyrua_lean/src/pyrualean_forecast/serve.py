"""Resident model-independent ACWM v1 endpoint using the qualified adapters."""
from __future__ import annotations
import argparse
from http.server import HTTPServer
import json
from pathlib import Path
import signal

from .accounting import check_budget, session


def main():
    p=argparse.ArgumentParser(); p.add_argument('--options',type=Path,required=True)
    p.add_argument('--token-file',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--name',required=True); p.add_argument('--split',choices=['development','test'],required=True)
    p.add_argument('--port',type=int,default=19394); p.add_argument('--runtime-limit',type=int,default=7000)
    a=p.parse_args()
    # Only service/adapter code is reused. Their old main() and old budget defaults are NOT invoked.
    from pyrualean_full.acwm_server import load_backend, handler_for
    if a.token_file.stat().st_mode & 0o077: raise ValueError('Private0600 service token required')
    token=a.token_file.read_text().strip()
    if len(token)<24: raise ValueError('Service token too short')
    a.out.mkdir(parents=True,exist_ok=False)
    def stop(*_):raise KeyboardInterrupt('Owned ACWM stop')
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGALRM,stop); signal.alarm(a.runtime_limit)
    with session(a.name+'_acwm',a.split,'ctrlworld_server'):
        backend=load_backend('ctrlworld',json.loads(a.options.read_text()))
        (a.out/'ready.json').write_text(json.dumps(backend.capabilities,indent=2,default=str)+'\n')
        server=HTTPServer(('127.0.0.1',a.port),handler_for(backend,token,a.out,lambda:check_budget(a.split)))
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:server.server_close()


if __name__=='__main__':main()
