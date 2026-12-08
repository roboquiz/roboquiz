"""Serve the reviewed FastWAM real3 checkpoint using joint14 JSON WebSockets.

Import and model inference never command the robot. AHA-WAM first-chunk audits
are intentionally excluded from this server until online history is integrated.
"""
import argparse
import asyncio
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.fastwam_eval_server.adapter import FastWAMAdapter
from tools.pi05_eval_server.server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "checkpoint", "config", "stats", "pretrained-base", "fastwam-assets"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8851)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--text-cache")
    args = vars(parser.parse_args())
    host, port = args.pop("host"), args.pop("port")
    if not 1 <= port <= 65535:
        parser.error("port must be between1 and65535")
    logging.basicConfig(level=logging.INFO)
    adapter = FastWAMAdapter(**args)
    asyncio.run(serve(adapter, host, port))


if __name__ == "__main__":
    main()
