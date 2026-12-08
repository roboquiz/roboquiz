"""Uniform entry point; recorder/resource selection remains explicit."""
import argparse
import json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["plan","prepare","read","score","verify","report"])
    p.add_argument("--spec",required=True);p.add_argument("--output")
    p.add_argument("--reader",choices=["A3","A4","A6","flow","mask"])
    p.add_argument("--resume");p.add_argument("--inputs");p.add_argument("--reads");p.add_argument("--review")
    p.add_argument("--metric",choices=["pixel","A3","A4","A6","B2"])
    a=p.parse_args()
    from . import runner
    fn=getattr(runner,a.command)
    result=fn(a)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
