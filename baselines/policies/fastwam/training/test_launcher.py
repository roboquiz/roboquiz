"""Regression tests for Accelerate's multi-node branch (no model or GPU use).

Run with the shared FastWAM Python. --integration launches two logical nodes
on this one host, 8 CPU workers each, using the actual Accelerate CLI and a
PATH without DeepSpeed. It tests launch topology, not real IB or training.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('FASTWAM_SOURCE', './baselines/third_party_clones/fastwam'))
CONFIG = SOURCE / 'scripts/accelerate_configs/accelerate_zero1_ds.yaml'


@contextmanager
def at_source():
    previous = Path.cwd()
    os.chdir(SOURCE)
    try:
        yield
    finally:
        os.chdir(previous)


def cli(rank):
    return ['--config_file', str(CONFIG), '--num_machines=2', '--num_processes=16',
            f'--machine_rank={rank}', '--main_process_ip=127.0.0.1', '--main_process_port=23456',
            '--deepspeed_multinode_launcher=standard', '--same_network', str(HERE/'launch_cpu_probe.py')]


class LauncherTests(unittest.TestCase):
    def test_installed_accelerate_takes_torchrun_branch_for_both_nodes(self):
        import deepspeed.launcher.runner  # import before blocking child processes
        import accelerate.commands.launch as launch
        import torch.distributed.run as torchrun
        from check_launcher import validate
        for rank in (0, 1):
            with self.subTest(rank=rank), at_source(), patch('accelerate.utils.launch.is_port_in_use', return_value=False):
                args = validate(cli(rank))
                with patch.object(launch, 'check_cuda_p2p_ib_support', return_value=True), \
                     patch.object(torchrun, 'run') as run, \
                     patch.object(launch.subprocess, 'Popen', side_effect=AssertionError('External launcher invoked')) as popen:
                    launch.deepspeed_launcher(args)
                popen.assert_not_called()
                run.assert_called_once()
                worker_args = run.call_args.args[0]
                self.assertEqual((int(worker_args.nnodes), int(worker_args.nproc_per_node), worker_args.node_rank), (2, 8, rank))

    def test_external_or_implicit_launcher_is_rejected(self):
        from check_launcher import validate
        for mode in (None, 'pdsh'):
            values = [v for v in cli(0) if not v.startswith('--deepspeed_multinode_launcher=')]
            if mode:
                values.insert(-1, f'--deepspeed_multinode_launcher={mode}')
            with self.subTest(mode=mode), at_source(), self.assertRaisesRegex(ValueError, 'standard'):
                validate(values)

    def test_shell_command_pins_standard_launcher(self):
        env = dict(os.environ, NODE_RANK='0', NNODES='2', MASTER_ADDR='127.0.0.1',
                   MASTER_PORT='23456', DRY_RUN='1')
        output = subprocess.check_output(['bash', str(HERE/'train_16gpu_ib.sh')], env=env, text=True)
        command = shlex.split(next(line[len('[DRY RUN] '):] for line in output.splitlines() if line.startswith('[DRY RUN] ')))
        self.assertIn('--deepspeed_multinode_launcher=standard', command)
        self.assertIn('--num_machines=2', command)
        self.assertIn('--num_processes=16', command)


def integration():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               GLOO_SOCKET_IFNAME='lo', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                'MASTER_ADDR', 'MASTER_PORT', 'ACCELERATE_USE_DEEPSPEED'):
        env.pop(key, None)
    if shutil.which('deepspeed', path=env['PATH']):
        raise AssertionError('This test requires PATH without the DeepSpeed executable')
    directory = Path(tempfile.mkdtemp(prefix='fastwam_launcher_fix_'))
    processes = []
    try:
        for rank in (0, 1):
            args = [v.replace('23456', str(port)) for v in cli(rank)]
            stream = (directory / f'node{rank}.log').open('w')
            process = subprocess.Popen([sys.executable, '-m', 'accelerate.commands.launch', *args],
                                       cwd=SOURCE, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            stream.close()
            processes.append(process)
        started = time.monotonic()
        while any(p.poll() is None for p in processes):
            if time.monotonic() - started > 180:
                raise TimeoutError(f'CPU launch regression exceeded 180s; logs={directory}')
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError(f'CPU launcher failed; logs={directory}')
            time.sleep(0.2)
        if any(p.returncode != 0 for p in processes):
            raise AssertionError(f'Launcher failure; logs={directory}')
        if '[LAUNCH CPU PASS]' not in (directory/'node0.log').read_text():
            raise AssertionError(f'Missing 16-worker success record; logs={directory}')
        print(f'[INTEGRATION PASS] 2 logical nodes x8 CPU workers, no DeepSpeed CLI in PATH; logs={directory}')
    finally:
        # Only process groups created by this test are eligible for cleanup.
        import signal
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


if __name__ == '__main__':
    if '--integration' in sys.argv:
        integration()
    else:
        unittest.main()
