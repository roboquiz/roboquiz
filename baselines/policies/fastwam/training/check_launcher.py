"""Check the installed Accelerate multi-node path without spawning workers."""
import json
import sys
from pathlib import Path

from accelerate.commands.launch import launch_command_parser, _validate_launch_command
from accelerate.utils.launch import prepare_deepspeed_cmd_env


def validate(argv):
    args = launch_command_parser().parse_args(argv)
    args, defaults, mixed_precision_from_config = _validate_launch_command(args)
    if not args.use_deepspeed or args.cpu:
        raise ValueError('FastWAM requires the configured GPU DeepSpeed backend')
    if (args.num_machines, args.num_processes) != (2, 16):
        raise ValueError('Expected 2 nodes / 16 total workers')
    if args.machine_rank not in (0, 1):
        raise ValueError('Expected machine_rank 0 or 1')
    if args.deepspeed_multinode_launcher != 'standard':
        raise ValueError('Use --deepspeed_multinode_launcher=standard; pdsh/SSH is not supported')
    fields = list(defaults.deepspeed_config.keys()) if defaults else []
    if mixed_precision_from_config:
        fields.append('mixed_precision')
    args.deepspeed_fields_from_accelerate_config = ','.join(fields)
    command, env = prepare_deepspeed_cmd_env(args)
    if command is not None:
        raise RuntimeError('Accelerate unexpectedly prepared an external DeepSpeed command')
    if (int(args.nnodes), int(args.nproc_per_node), int(args.node_rank)) != (2, 8, args.machine_rank):
        raise RuntimeError('Accelerate prepared the wrong torchrun world/node configuration')
    if not Path(args.deepspeed_config_file).is_file():
        raise FileNotFoundError(f'Missing DeepSpeed config: {args.deepspeed_config_file}')
    if env.get('ACCELERATE_USE_DEEPSPEED') != 'true':
        raise RuntimeError('DeepSpeed optimizer environment is not enabled')
    return args


if __name__ == '__main__':
    parsed = validate(sys.argv[1:])
    print('[LAUNCH PREFLIGHT] ' + json.dumps(dict(launcher='standard/torchrun',
          nnodes=int(parsed.nnodes), workers_per_node=int(parsed.nproc_per_node),
          node_rank=int(parsed.node_rank), external_deepspeed_cli=False, ssh=False)), flush=True)
