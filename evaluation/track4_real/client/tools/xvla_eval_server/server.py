"""XVLA trained real3 absolute EE20 server; shares the evaluator JSON transport."""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import sys

from tools.openwam_eval_server.server import OpenWAMEEJSONServer, MAX_MESSAGE_BYTES
from .adapter import XVLAChunkAdapter, TRAINING_DURATION_SEC


async def serve(adapter, host, port):
    import websockets
    server = OpenWAMEEJSONServer(adapter, action_dt=TRAINING_DURATION_SEC / 30)
    async with websockets.serve(server.handle_connection, host, port,
                                max_size=MAX_MESSAGE_BYTES, max_queue=1,
                                compression=None, ping_interval=None):
        logging.info('XVLA EE server ready %s:%s metadata=%s', host, port, server.metadata)
        await asyncio.Future()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xvla-root', required=True, help='source xvla directory containing models/')
    parser.add_argument('--ckpt-dir', required=True)
    parser.add_argument('--processor-path', required=True)
    parser.add_argument('--training-metadata', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8850)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(args.xvla_root).resolve()))
    import torch
    from models.modeling_xvla import XVLA
    from models.processing_xvla import XVLAProcessor
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    processor = XVLAProcessor.from_pretrained(args.processor_path, local_files_only=True)
    model = XVLA.from_pretrained(args.ckpt_dir, torch_dtype=torch.float32,
                                local_files_only=True).to(args.device).eval()
    adapter = XVLAChunkAdapter(model, processor, args.ckpt_dir, args.processor_path,
                              args.training_metadata, args.xvla_root,
                              args.device, args.steps, args.seed)
    try:
        asyncio.run(serve(adapter, args.host, args.port))
    finally:
        adapter.shutdown()


if __name__ == '__main__':
    main()
