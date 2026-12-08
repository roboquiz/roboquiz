"""Serve a real LingBot-VLA checkpoint through the existing joint14 transport."""
import argparse
import asyncio
import logging
from tools.pi05_eval_server.server import serve
from .adapter import LingBotVLAAdapter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','base-assets','stats','training-config'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8854)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--seed',type=int,default=42)
    args=vars(parser.parse_args());host=args.pop('host');port=args.pop('port')
    if not 1<=port<=65535:parser.error('Invalid port')
    logging.basicConfig(level=logging.INFO)
    adapter=LingBotVLAAdapter(**args)
    asyncio.run(serve(adapter,host,port))


if __name__=='__main__':main()
