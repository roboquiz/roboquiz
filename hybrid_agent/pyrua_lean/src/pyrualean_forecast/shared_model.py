"""Authenticated central ACWM endpoint: responsive health, serialized inference."""
import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time

from .accounting import RUN, check_budget, session


def serialized_handler(base, inference_lock, audit_path):
    class Handler(base):
        def do_POST(self):
            if not self.authenticated():
                self.send_error(401)
                return
            queued = time.monotonic()
            with inference_lock:
                with audit_path.open('a') as log:
                    log.write(json.dumps(dict(unix=time.time(), queue_wait_s=time.monotonic() - queued,
                                              path=self.path)) + '\n')
                return super().do_POST()
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config['backend'] != 'lingbot':
        raise ValueError('This frozen batch uses only Lingbot-VA')
    from pyrualean_full import service
    from pyrualean_full.acwm_server import load_backend, handler_for
    # The reused adapter must never append new inference records to an old RUN.
    audit = RUN / 'service_attempts' / args.name
    audit.mkdir(parents=True, exist_ok=False)
    service.RUN = audit
    token_file = Path(config['token_file'])
    if token_file.stat().st_mode & 0o077:
        raise ValueError('Private model-service token required')
    token = token_file.read_text().strip()
    if len(token) < 24:
        raise ValueError('Empty or weak model-service token')

    def stop(*_):
        raise KeyboardInterrupt('Owned central ACWM stop')

    signal.signal(signal.SIGTERM, stop)
    with session(args.name + '_acwm', 'test', 'central_lingbot_server'):
        backend = load_backend(config['backend'], config['options'])
        (audit / 'ready.json').write_text(json.dumps(backend.capabilities, indent=2, default=str))
        base = handler_for(backend, token, audit, lambda: check_budget('test'))
        server = ThreadingHTTPServer((config['bind'], config['port']),
                                     serialized_handler(base, threading.Lock(), audit / 'queue.jsonl'))
        server.daemon_threads = True
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == '__main__':
    raise SystemExit(main())
