"""Verify the Mac-owned bmk OCI allocation without inventing an AIHC job ID."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

HELPER=Path('.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--parent-mount-namespace',required=True);p.add_argument('--record',type=Path,required=True)
    p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    spec=importlib.util.spec_from_file_location('bmk_owned_GPU_helpers',HELPER)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    binding=helper.verify_lease(a.gpu_uuid)
    container=os.environ['BENCHMARK_OCI_CONTAINER_ID']
    if not container.startswith('native-ds-bmk-lingbotpool-') or socket.gethostname()!='pyrualean-bmk-isolated':
        raise RuntimeError('Unexpected bmk OCI identity')
    init=Path('/proc/1/cmdline').read_bytes().split(b'\0')
    if b'/opt/benchmark-eval/bmk_entry.py' not in init:
        raise RuntimeError('The bmk protected OCI entry is not the namespace init')
    caps={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in Path('/proc/self/status').read_text().splitlines() if ':' in line}
    if int(caps['CapEff'],16) or int(caps['CapBnd'],16) or caps['NoNewPrivs']!='1':
        raise RuntimeError('bmk evaluation must retain zero capabilities and no-new-privileges')
    mount=os.readlink('/proc/self/ns/mnt');pidns=os.readlink('/proc/self/ns/pid')
    if mount!=a.parent_mount_namespace or os.readlink(f'/proc/{os.getppid()}/ns/mnt')!=mount:
        raise RuntimeError('Worker must inherit the exact bmk OCI mount namespace')
    if os.readlink(f'/proc/{os.getppid()}/ns/pid')!=pidns:
        raise RuntimeError('Unexpected bmk parent PID namespace')
    if a.record.resolve().parent!=Path(binding['job_log_dir']).resolve() or a.record.exists():
        raise RuntimeError('Unexpected evidence destination')
    rows=helper.parse_gpu_nodes(subprocess.check_output(['nvidia-smi','-q','-x'],text=True,timeout=20))
    if len(rows)!=1 or rows[0]['gpu_uuid']!=a.gpu_uuid:
        raise RuntimeError('Exactly the allocated bmk GPU must be exposed')
    devices={str(x) for x in Path('/dev').glob('nvidia*') if re.fullmatch(r'nvidia\d+',x.name)}
    if devices!={rows[0]['device_path']}:raise RuntimeError('Additional numeric NVIDIA device')
    for row in rows:
        row['before']=helper.device_identity(row['device_path']);row['after']=helper.device_identity(row['device_path'])
        if row['before']['minor']!=row['minor_number']:raise RuntimeError('NVML/device minor mismatch')
        if helper.device_identity(f"/proc/{os.getppid()}/root{row['device_path']}")!=row['before']:
            raise RuntimeError('Parent device identity mismatch')
    icd=Path('/etc/vulkan/icd.d/nvidia_icd.json');data=json.loads(icd.read_text())
    if 'nvidia' not in data['ICD']['library_path'].lower():raise RuntimeError('NVIDIA ICD required')
    env=dict(os.environ,VK_ICD_FILENAMES=str(icd),VK_DRIVER_FILES=str(icd))
    probe=subprocess.run(['vulkaninfo','--summary'],env=env,capture_output=True,text=True,timeout=60)
    if probe.returncode:raise RuntimeError('bmk Vulkan probe failed: '+probe.stderr[-1200:])
    renderer,enumerated=helper.renderer_index(probe.stdout,a.gpu_uuid)
    if len(enumerated)!=1:raise RuntimeError('Exactly one NVIDIA renderer required')
    record=dict(schema_version='pyrualean.bmk_OCI_single_GPU_view.v1',passed=True,
        created_unix_seconds=time.time(),source=helper.reference(__file__),helper_source=helper.reference(HELPER),
        gpu_uuid=a.gpu_uuid,parent_mount_namespace=mount,mount_namespace=mount,physical_devices=rows,
        vulkan_devices=enumerated,renderer_index=renderer,parent_devices_unchanged=True,device_mounts_changed=False,
        isolation_mode='bmk_private_OCI_single_GPU',OCI_container_id=container,hostname=socket.gethostname(),
        pid_namespace=pidns,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        nvidia_icd=helper.reference(icd),vulkan_probe=dict(stdout=probe.stdout,stderr=probe.stderr,exit_code=probe.returncode),
        **{k:v for k,v in binding.items() if k!='gpu_uuid'})
    helper.write_new(a.record,record)
    env['BENCHMARK_GPU_DEVICE_VIEW']=str(a.record)
    command=[x.replace('__RENDERER_GPU_INDEX__',str(renderer)) for x in command]
    os.execvpe(command[0],command,env)


if __name__=='__main__':main()
