"""Own-trajectory ID24 process VQA: sealed build, first answer, deterministic score."""
import argparse
import json
from pathlib import Path

from ..datapaths import contract
from .manifest import load_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog='agentbench id24 process-vqa', description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    build = sub.add_parser('build', help='freeze one sealed episode without model calls')
    build.add_argument('--manifest', type=Path, default=contract("scenes/unibench-id24-v1.json"))
    build.add_argument('--case', required=True)
    build.add_argument('--episode', type=Path, required=True)
    build.add_argument('--source-run', type=Path)
    build.add_argument('--output', type=Path, required=True)
    validate = sub.add_parser('validate')
    validate.add_argument('--bundle', type=Path, required=True)
    ask = sub.add_parser('ask', help='send fixed process questions and preserve first responses')
    ask.add_argument('--bundle', type=Path, required=True)
    ask.add_argument('--output', type=Path, required=True)
    ask.add_argument('--resume', action='store_true')
    ask.add_argument('--max-calls', type=int)
    ask.add_argument('--question-id', action='append')
    score = sub.add_parser('score', help='grade verified first responses without model calls')
    score.add_argument('--bundle', type=Path, required=True)
    score.add_argument('--campaign', type=Path, required=True)
    score.add_argument('--output', type=Path, required=True)
    verify = sub.add_parser('verify-scores')
    verify.add_argument('--scores', type=Path, required=True)
    batch = sub.add_parser('run', help='build, ask and score every applicable sealed episode of one run; resumable')
    batch.add_argument('--manifest', type=Path, default=contract("scenes/unibench-id24-v1.json"))
    batch.add_argument('--run', type=Path, required=True)
    batch.add_argument('--output', type=Path, required=True)
    batch.add_argument('--max-calls', type=int, help='cap new model dispatches in this invocation (0 = build/score only)')
    args = parser.parse_args(argv)
    try:
        from .process_archive import build_id24_episode, validate_id24_bundle
        if args.operation == 'run':
            from .process_batch import process_run
            result = process_run(args.run, args.output, manifest=load_manifest(args.manifest),
                                 max_calls=args.max_calls)
            print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, ensure_ascii=False, indent=2))
            return 0 if result['counts'].get('error', 0) == 0 else 2
        if args.operation == 'build':
            manifest = load_manifest(args.manifest)
            cases = [c for c in manifest['cases'] if c['case_id'] == args.case]
            if len(cases) != 1:
                raise ValueError('--case must select exactly one frozen case')
            result = build_id24_episode(args.episode, cases[0], args.output, source_run=args.source_run)
        elif args.operation == 'validate':
            result = validate_id24_bundle(args.bundle)
        elif args.operation == 'ask':
            from .process_qa import run_id24_campaign
            result = run_id24_campaign(args.bundle, args.output, resume=args.resume,
                                       max_calls=args.max_calls, question_ids=args.question_id)
        elif args.operation == 'score':
            from .process_scoring import score_id24_campaign
            result = score_id24_campaign(args.bundle, args.campaign, args.output)
        else:
            from .process_scoring import verify_id24_scores
            result = verify_id24_scores(args.scores)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
        print(json.dumps(dict(status='invalid', reason=str(error),
                             model_calls=None if args.operation == 'ask' else 0), ensure_ascii=False))
        return 2
