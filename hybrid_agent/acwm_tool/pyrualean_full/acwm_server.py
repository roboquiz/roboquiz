"""Authenticated, resident ACWM v1 server; run inside an allocated GPU lease.

Built-ins: --backend ctrlworld|lingbot. Other models can implement the same
capabilities and predict(payload, metadata) methods via module:factory.
"""
from http.server import BaseHTTPRequestHandler,HTTPServer
from io import BytesIO
from pathlib import Path
import argparse,hashlib,hmac,importlib,json,os,signal,subprocess,time,traceback
import numpy as np
from .acwm_api import SCHEMA,CAMS,validate_input

def load_backend(name,options):
    if name in ('ctrlworld','lingbot'):
        from .acwm_backends import CtrlWorldBackend,LingbotBackend
        return (CtrlWorldBackend if name=='ctrlworld' else LingbotBackend)(options)
    module,factory=name.rsplit(':',1)
    return getattr(importlib.import_module(module),factory)(options)

def handler_for(backend,token,audit_dir,budget_check=lambda:None):
    cap=backend.capabilities
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def authenticated(self):return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token)
        def do_GET(self):
            if not self.authenticated():self.send_error(401);return
            if self.path!='/health':self.send_error(404);return
            data=json.dumps(cap,default=str).encode();self.send_response(200);self.end_headers();self.wfile.write(data)
        def do_POST(self):
            if not self.authenticated():self.send_error(401);return
            if self.path!='/predict':self.send_error(404);return
            request_id=None
            try:
                budget_check();n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=40_000_000:raise ValueError('Invalid request size')
                raw=self.rfile.read(n);sha=hashlib.sha256(raw).hexdigest()
                if len(raw)!=n or self.headers.get('X-Content-SHA256')!=sha:raise ValueError('Input byte digest mismatch')
                request_id=sha;started=time.time()
                with np.load(BytesIO(raw),allow_pickle=False) as p:
                    m=validate_input(p,cap);parts,info=backend.predict(p,m)
                result=dict(**info,schema=SCHEMA,model_id=cap['model_id'],request_sha256=sha,plan_id=m['plan_id'],base_plan_id=m['base_plan_id'],
                    snapshot_hash=m['snapshot_hash'],window_index=m['window_index'],seed=m['seed'],steps=25,
                    output_offsets=cap['output_offsets'],history_kind=m['history_kind'])
                for c,hw in zip(CAMS,[(256,320),(128,160),(128,160)]):
                    if parts[c].shape!=(len(cap['output_offsets']),*hw,3) or parts[c].dtype!=np.uint8:raise ValueError('Backend output contract failed')
                b=BytesIO();np.savez_compressed(b,metadata=np.array(json.dumps(result)),**parts);data=b.getvalue()
                with (audit_dir/'requests.jsonl').open('a') as f:f.write(json.dumps(dict(status='PASS',started_unix=started,**result))+'\n')
                self.send_response(200);self.send_header('Content-Type','application/octet-stream');self.end_headers();self.wfile.write(data)
            except Exception as exc:
                error=dict(error=type(exc).__name__+': '+str(exc),request_sha256=request_id,time_unix=time.time())
                with (audit_dir/'failures.jsonl').open('a') as f:f.write(json.dumps(dict(**error,traceback=traceback.format_exc()))+'\n')
                self.send_response(422);self.end_headers();self.wfile.write(json.dumps(error).encode())
    return Handler

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',required=True);p.add_argument('--backend-options',type=Path,required=True)
    p.add_argument('--token-file',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bind',default='127.0.0.1');p.add_argument('--port',type=int,default=19392);p.add_argument('--runtime-limit',type=int,default=7000)
    p.add_argument('--split',choices=['development','test'],default='development');p.add_argument('--attempt',required=True);a=p.parse_args()
    from .resources import check_budget
    from .config import RUN
    if not os.environ.get('BENCHMARK_GPU_LEASE_ID'):raise RuntimeError('Start through the existing GPU lease owner')
    check_budget(a.split)
    subprocess.run(['/usr/bin/python3','.','validate','evaluation_run',str(a.output)],check=True)
    a.output.mkdir(parents=True,exist_ok=False)
    token=a.token_file.read_text().strip()
    if len(token)<24 or (a.token_file.stat().st_mode&0o077):raise ValueError('Use private0600 service token, at least24 characters')
    started=time.time();res=RUN/'resource_sessions';res.mkdir(exist_ok=True)
    identity=dict(pid=os.getpid(),gpu_uuid=os.environ['BENCHMARK_GPU_UUID'],split=a.split,started_unix=started,kind='acwm_v1_service')
    (res/(a.attempt+'.start.json')).write_text(json.dumps(identity)+'\n')
    def stop(*_):raise KeyboardInterrupt('Owned ACWM server stop')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(a.runtime_limit)
    try:
        backend=load_backend(a.backend,json.loads(a.backend_options.read_text()))
        (a.output/'ready.json').write_text(json.dumps(backend.capabilities,indent=2,default=str)+'\n')
        server=HTTPServer((a.bind,a.port),handler_for(backend,token,a.output,lambda:check_budget(a.split)))
        print('ACWM_V1_READY',backend.capabilities['model_id'],flush=True)
        try:server.serve_forever()
        finally:server.server_close()
    except KeyboardInterrupt as exc:
        (a.output/'termination.json').write_text(json.dumps(dict(status='OWNED_STOP',reason=str(exc),time_unix=time.time()))+'\n')
    except BaseException:
        (a.output/'termination.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),time_unix=time.time()))+'\n');raise
    finally:
        ended=time.time();value=dict(pid=os.getpid(),gpu_uuid=identity['gpu_uuid'],ended_unix=ended,elapsed_gpu_seconds=ended-started)
        (res/(a.attempt+'.release.json')).write_text(json.dumps(value)+'\n');(a.output/'release.json').write_text(json.dumps(value)+'\n')

if __name__=='__main__':main()
