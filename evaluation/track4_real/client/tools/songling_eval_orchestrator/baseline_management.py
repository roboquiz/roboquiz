"""Catalog-backed policy selection. No ROS publishing or robot initialization."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import shlex
import subprocess
import tarfile
import threading
import time
from pathlib import Path, PurePosixPath

try:
    from . import model_catalog as catalog
except ImportError:
    import model_catalog as catalog


def canonical(path):
    return str(PurePosixPath(str(path or '').strip())) if path else ''


class BaselineManager:
    def __init__(self, orchestrator, error_type):
        self.o = orchestrator
        self.Error = error_type
        self.lock = threading.RLock()
        self.cache_path = self.o.config_store.path.with_suffix('.models.json')
        self.cache = None
        self.cache_host = self.host_key()
        self.refresh_error = None
        try:
            saved = json.loads(self.cache_path.read_text())
            if saved.get('host') == self.host_key():
                self.cache = saved.get('catalog')
                if self.cache:
                    self.cache.update(stale=True, source='saved-cache')
        except (OSError, ValueError, TypeError):
            pass

    def host_key(self):
        a = self.o.config_store.get()['a800']
        return [a.get('sshTarget'), a.get('sshPort', 22)]

    def snapshot(self):
        with self.lock:
            if self.cache_host != self.host_key():
                self.cache = None
                self.cache_host = self.host_key()
                self.refresh_error = None
            result = catalog.catalog_snapshot(self.cache)
        result['selected'] = self.selected(result)
        result['loaded'] = self.o.loaded_model()
        if self.refresh_error:
            result['refreshError'] = self.refresh_error
            result['stale'] = True
        return result

    def selected(self, snapshot=None, config=None):
        config = config or self.o.config_store.get()
        a = config['a800']
        snapshot = snapshot or catalog.catalog_snapshot(self.cache)
        wanted = canonical(a.get('checkpoint'))
        matches = []
        for model in snapshot['models']:
            for checkpoint in model['checkpoints']:
                if a.get('modelId') == model['id'] and a.get('checkpointId') == checkpoint['id']:
                    return {'modelId': model['id'], 'checkpointId': checkpoint['id']}
                path = canonical(checkpoint['path'])
                if wanted and (wanted == path or (catalog.policy_family(model['id']) == 'openwam'
                                                 and wanted == str(PurePosixPath(path).parent))):
                    matches.append((model, checkpoint))
        if matches:
            model, checkpoint = next((pair for pair in matches if pair[1].get('recommended')), matches[0])
            return {'modelId': model['id'], 'checkpointId': checkpoint['id']}
        return {'modelId': None, 'checkpointId': None}

    def refresh(self):
        settings = self.o.config_store.get()['a800']
        queried_host = [settings.get('sshTarget'), settings.get('sshPort', 22)]
        try:
            self.o._validate_a800_connection(settings)
            result = catalog.discover_remote_catalog(settings)
            if queried_host != self.host_key():
                raise RuntimeError('刷新期间 SSH 地址已改变，请重新刷新当前服务器。')
        except Exception as exc:
            self.refresh_error = str(exc)
            result = self.snapshot()
            result['message'] = '远端权重目录刷新失败，显示已记录的选项；加载前仍会检查远端文件。'
            return result
        with self.lock:
            self.cache = result
            self.cache_host = self.host_key()
            self.refresh_error = None
            from datetime import datetime
            document = {'host': self.host_key(), 'catalog': result,
                        'savedAt': datetime.now().astimezone().isoformat()}
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.cache_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2))
            temporary.chmod(0o600)
            temporary.replace(self.cache_path)
        return self.snapshot()

    def resolve(self, model_id, checkpoint_id, *, require_available=True):
        try:
            return catalog.resolve_selection(catalog.catalog_snapshot(self.cache), model_id, checkpoint_id,
                                             require_available=require_available)
        except (KeyError, ValueError, TypeError) as exc:
            raise self.Error(str(exc), 400, 'model_selection_invalid')

    def validate_update(self, update):
        """Prevent ordinary config saves from partially replacing a model contract."""
        before = self.o.config_store.get()
        a = before['a800']
        incoming = update.get('a800', {})
        if not isinstance(incoming, dict):
            return  # ConfigStore reports malformed sections.
        for key in ('modelId', 'checkpointId'):
            if incoming.get(key, a.get(key)) != a.get(key):
                raise self.Error('请通过模型与 Checkpoint 选择器切换，不能只改模型标识。', 409, 'model_selection_required')
        if not a.get('modelId'):
            return
        # The connection form edits the selected model's deployment device.
        # Keep its allocation in sync, so reselecting it cannot silently undo
        # the explicit edit. This does not migrate an already-running resident.
        old_devices = a.get('deviceByModel', {})
        new_devices = incoming.get('deviceByModel', {})
        if isinstance(old_devices, dict) and isinstance(new_devices, dict):
            devices = {**old_devices, **new_devices}
            current_model = a['modelId']
            device_changed = 'device' in incoming and incoming['device'] != a.get('device')
            if current_model in devices and device_changed:
                if current_model in new_devices and new_devices[current_model] != incoming['device']:
                    raise self.Error('GPU 字段与当前模型 GPU 分配冲突，请使用相同的 cuda:N。',
                                     400, 'model_device_conflict')
                devices[current_model] = incoming['device']
                incoming = {**incoming, 'deviceByModel': devices}
                update['a800'] = incoming
            elif current_model in new_devices:
                incoming = {**incoming, 'device': devices[current_model]}
                update['a800'] = incoming
        for key in ('remoteRepo', 'checkpoint', 'remotePort', 'localPort'):
            if key in incoming and incoming[key] != a.get(key):
                raise self.Error('模型路径和端口由选择器自动配置，请使用“加载 / 切换并连接”。', 409, 'model_selection_required')
        client = update.get('client', {})
        if not isinstance(client, dict):
            return
        for key in ('script', 'workdir', 'arguments'):
            if key in client and client[key] != before['client'].get(key):
                raise self.Error('当前 Client 参数由模型自动匹配，请通过模型选择器更新。', 409, 'model_profile_managed')
        if not isinstance(client.get('profile', {}), dict):
            return
        for key, value in client.get('profile', {}).items():
            if key not in ('episodeHorizon', 'maxEpisodeSteps') and value != before['client']['profile'].get(key):
                raise self.Error('当前动作协议由模型自动匹配，不能单独修改。', 409, 'model_profile_managed')

    def validate_configuration(self, config):
        settings = config['a800']
        if not settings.get('modelId'):
            return
        # Disk pruning does not change the protocol of an already-loaded
        # resident. Deployment asset presence is checked separately by preflight.
        selection = self.resolve(settings['modelId'], settings.get('checkpointId'), require_available=False)
        expected = catalog.selection_patch(config, selection)
        for key in ('checkpoint', 'remoteRepo', 'remotePort', 'localPort'):
            if settings.get(key) != expected['a800'].get(key):
                raise self.Error('当前服务配置与模型选择不一致，请重新加载所选模型。', 409, 'model_configuration_mismatch')
        if (settings['modelId'] in settings.get('deviceByModel', {})
                and settings.get('device') != expected['a800'].get('device')):
            raise self.Error('当前 GPU 与模型分配不一致，请重新加载所选模型。',
                             409, 'model_device_mismatch')
        if config['client'].get('arguments') != expected['client']['arguments']:
            raise self.Error('Client 参数与所选模型不一致，请重新应用模型选择。', 409, 'model_profile_mismatch')
        for key, value in expected['client']['profile'].items():
            if config['client'].get('profile', {}).get(key) != value:
                raise self.Error('Client 协议与所选模型不一致，请重新应用模型选择。', 409, 'model_profile_mismatch')

    def assert_idle(self):
        o = self.o
        with o.lock:
            if o.current and o.current.get('status') != 'finalized':
                raise self.Error('请先归档或暂存当前评测，再切换模型。', 409, 'rollout_running')
        if o.client.status().get('running') or o.motion_lock.locked():
            raise self.Error('Client 或归位正在运行，不能切换模型。', 409, 'robot_operation_active')
        status = o.dcs.status()
        queue = status.get('mcap_queue') or {}
        if status.get('is_collecting'):
            raise self.Error('录制尚未结束，不能切换模型。', 409, 'collection_active')
        if status.get('is_converting') or queue.get('current_task') or int(queue.get('queue_size', 0) or 0):
            raise self.Error('录制转换尚未结束，不能切换模型。', 409, 'mcap_conversion_active')

    def preflight(self, settings, selection):
        self.o._validate_a800_connection(settings)
        command = self.o._ssh_prefix(settings) + [settings['sshTarget'], 'python3 -']
        try:
            result = subprocess.run(command, input=catalog.remote_preflight_script(selection),
                                    capture_output=True, text=True, timeout=30, check=False)
        except subprocess.TimeoutExpired:
            raise self.Error('A800 连接或权重检查超时，当前模型与 Client 配置未修改。', 504, 'model_preflight_timeout')
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()[-2500:]
            raise self.Error('A800 模型预检查失败，当前模型未切换：' + detail, 502, 'model_preflight_failed')
        return {'success': True, 'detail': result.stdout.strip()[-2500:]}

    def remote_resident_health(self, settings):
        """Read the target's metadata over SSH without starting a model or tunnel."""
        self.o._validate_a800_connection(settings)
        port = int(settings['remotePort'])
        if not 1 <= port <= 65535:
            raise self.Error('远端策略端口无效', 400, 'policy_port_invalid')
        # The deployment host's Python has websockets. A missing dependency or
        # unreachable service falls back to the normal asset preflight; this
        # probe never imports model code, resets an episode, or requests actions.
        script = '''import asyncio,json
async def probe():
    connected=False
    try:
        from websockets.asyncio.client import connect
        async with connect(URL, open_timeout=3, close_timeout=1,
                           max_size=1048576, compression=None) as ws:
            connected=True
            await ws.send(json.dumps({"type":"ping"}))
            response=json.loads(await asyncio.wait_for(ws.recv(),timeout=3))
        return {"active":True,"response":response}
    except Exception as exc:
        return {"active":False,"connected":connected,"error":str(exc)}
print(json.dumps(asyncio.run(probe())))
'''
        script = 'URL=' + repr(f'ws://127.0.0.1:{port}') + '\n' + script
        command = self.o._ssh_prefix(settings) + [settings['sshTarget'], 'python3 -']
        try:
            result = subprocess.run(command, input=script, capture_output=True,
                                    text=True, timeout=20, check=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {'active': False, 'error': str(exc)}
        if result.returncode:
            return {'active': False, 'error': (result.stderr or result.stdout).strip()[-2500:]}
        try:
            health = json.loads(result.stdout)
        except (TypeError, ValueError):
            raise self.Error('远端策略探测返回无效数据，当前模型未切换。', 502,
                             'resident_policy_probe_invalid')
        if not isinstance(health, dict) or type(health.get('active')) is not bool:
            raise self.Error('远端策略探测返回无效数据，当前模型未切换。', 502,
                             'resident_policy_probe_invalid')
        if not health['active'] and health.get('connected'):
            raise self.Error('远端端口已响应但策略身份未能核验，拒绝替换该服务。', 409,
                             'resident_policy_protocol_mismatch')
        if health['active']:
            response = health.get('response')
            if not isinstance(response, dict) or response.get('type') != 'pong':
                raise self.Error('远端端口未返回策略 pong，拒绝替换该服务。', 409,
                                 'resident_policy_protocol_mismatch')
        return health

    def stage_runtime(self, settings):
        """Install only this tool's small runtime; never touch source/checkpoints."""
        root = Path(__file__).resolve().parents[2]
        files = {name: value.encode() for name, value in catalog.launcher_files().items()}
        for name in ('model_catalog.py', 'baseline_launch.py'):
            path = Path(__file__).with_name(name)
            if not path.is_file():
                raise self.Error(f'本机模型启动代码缺失：{name}', 500, 'runtime_source_missing')
            files['runtime/tools/songling_eval_orchestrator/' + name] = path.read_bytes()
        source_dirs = getattr(catalog, 'REQUIRED_SOURCE_DIRS', (
            'tools/pi05_eval_server', 'tools/openwam_eval_server', 'tools/xvla_eval_server',
            'tools/fastwam_eval_server', 'tools/hyvla_eval_server',
            'tools/lingbot_eval_server', 'tools/lingbot_eval_audit'))
        for relative in source_dirs:
            folder = root / relative
            if not folder.is_dir():
                raise self.Error(f'本机模型运行代码缺失：{relative}', 500, 'runtime_source_missing')
            for path in folder.rglob('*.py'):
                if '__pycache__' not in path.parts and not path.name.startswith('test'):
                    files['runtime/' + path.relative_to(root).as_posix()] = path.read_bytes()
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
            for name, content in sorted(files.items()):
                if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
                    raise self.Error('无效的内部运行包路径', 500, 'runtime_path_invalid')
                item = tarfile.TarInfo(name)
                item.size = len(content)
                item.mode = 0o755 if name.endswith('.sh') else 0o644
                archive.addfile(item, io.BytesIO(content))
        payload = buffer.getvalue()
        destination = catalog.RUNTIME_ROOT
        script = (
            'import sys,tarfile,pathlib,os; '
            f'root=pathlib.Path({destination!r}); root.mkdir(parents=True,exist_ok=True); '
            'archive=tarfile.open(fileobj=sys.stdin.buffer,mode="r|gz"); '
            '\nfor member in archive:\n'
            ' p=pathlib.PurePosixPath(member.name)\n'
            ' if p.is_absolute() or ".." in p.parts or not member.isfile(): raise ValueError("invalid runtime member")\n'
            ' target=root/member.name; target.parent.mkdir(parents=True,exist_ok=True)\n'
            ' temporary=target.with_name(target.name+".installing"); temporary.write_bytes(archive.extractfile(member).read())\n'
            ' temporary.chmod(member.mode); os.replace(temporary,target)\n'
            'print("BASELINE_RUNTIME_READY")\n'
        )
        command = self.o._ssh_prefix(settings) + [settings['sshTarget'], 'python3 -c ' + shlex.quote(script)]
        try:
            result = subprocess.run(command, input=payload, capture_output=True, timeout=45, check=False)
        except subprocess.TimeoutExpired:
            raise self.Error('模型运行代码同步超时；当前模型与 Client 配置未修改。', 504, 'runtime_stage_timeout')
        if result.returncode or b'BASELINE_RUNTIME_READY' not in result.stdout:
            detail = (result.stderr or result.stdout).decode(errors='replace')[-2000:]
            raise self.Error('模型运行代码同步失败：' + detail, 502, 'runtime_stage_failed')
        return {'sha256': hashlib.sha256(payload).hexdigest(), 'directory': destination}

    def validate_health(self, settings, health):
        if not settings.get('modelId') or not health.get('active'):
            return
        selection = self.resolve(settings.get('modelId'), settings.get('checkpointId'), require_available=False)
        model, checkpoint = selection['model'], selection['checkpoint']
        reply = health.get('response') or {}
        actual_model = str(reply.get('model_name', reply.get('model', ''))).casefold().replace('-', '_')
        # Scale2Act uses the native OpenWAM server. Keep its registry/recording
        # identity separate; the exact checkpoint below distinguishes weights
        # served by the same implementation.
        expected_model = catalog.policy_family(model['id']).casefold().replace('-', '_')
        if actual_model != expected_model:
            raise self.Error('服务返回的模型与所选模型不一致，拒绝执行。', 409, 'policy_model_mismatch')
        advertised_paths = [canonical(reply.get(key)) for key in ('checkpoint', 'checkpoint_file')]
        if canonical(checkpoint['path']) not in advertised_paths:
            raise self.Error('服务返回的 Checkpoint 与所选权重不一致，拒绝执行。', 409, 'policy_checkpoint_mismatch')
        interface = model['actionInterface']
        if reply.get('representation') != interface or reply.get('action_dim') != (20 if interface == 'eef' else 14):
            raise self.Error('服务动作接口与模型预设不一致，拒绝执行。', 409, 'policy_contract_mismatch')
        expected_protocol = 'eef20_chunk_v1' if interface == 'eef' else 'joint14_chunk_v1'
        preset = catalog.selection_patch(self.o.config_store.get(), selection)['client']['profile']
        try:
            dt = float(reply.get('action_dt'))
            timing_matches = math.isfinite(dt) and math.isclose(dt, float(preset['modelWaypointDtSec']), rel_tol=1e-6)
        except (TypeError, ValueError):
            timing_matches = False
        if reply.get('action_chunk_protocol') != expected_protocol or not timing_matches:
            raise self.Error('服务动作块协议或时间间隔与 Client 预设不一致，拒绝执行。', 409, 'policy_timing_mismatch')

    def select(self, model_id, checkpoint_id, start=True):
        if self.o.robot_code != 'songling':
            raise self.Error('此模型目录当前适用于松灵 Client。', 409, 'robot_catalog_unsupported')
        if start is not True:
            raise self.Error('选择器通过加载按钮一次应用模型和 Client 配置。', 400, 'model_start_required')
        o = self.o
        if not o.start_lock.acquire(blocking=False):
            raise self.Error('另一项启动或配置操作正在处理，请稍候。', 409, 'server_operation_in_progress')
        reconnect_locked = False
        try:
            # Serialize with automatic recovery from status polling. Otherwise
            # it can restart the old forward after stop() but before save(), or
            # start the new forward before our explicit resident attachment.
            # Recovery uses an RLock so the same thread can reconnect below.
            reconnect_locked = o._a800_reconnect_lock.acquire(timeout=15)
            if not reconnect_locked:
                raise self.Error('策略连接恢复正在处理，请稍后重试切换。', 409, 'server_operation_in_progress')
            self.assert_idle()
            before = o.config_store.get()
            # A reviewed checkpoint may still be loaded in a verified resident
            # after its disk file was pruned. Never mark that file available;
            # an actual deployment below still requires the disk preflight.
            selection = self.resolve(model_id, checkpoint_id, require_available=False)
            try:
                update = catalog.selection_patch(before, selection)
            except (ValueError, TypeError) as exc:
                raise self.Error(str(exc), 400, 'model_profile_invalid')
            settings = {**before['a800'], **update['a800']}
            owned = o.a800.status()
            health = o._policy_health_raw()
            desired_url = f"ws://127.0.0.1:{settings['localPort']}"
            target_health = health if desired_url == o.policy_url() else o._policy_health_raw(url=desired_url)
            target_is_owned = owned.get('running') and desired_url == o.policy_url()
            if (target_is_owned and getattr(o, '_a800_tunnel_only', False)
                    and target_health.get('active')
                    and o._a800_identity(settings) == o._a800_identity(before['a800'])):
                # Reapplying the selected resident is an idempotent connection
                # check. The owned process is only an SSH forward, not a model
                # deployment: keep it running and never require pruned weights.
                o._assert_a800_launch_settings(settings)
                self.validate_health(settings, target_health)
                self.validate_configuration(before)
                return {'process': owned, 'health': target_health, 'config': before,
                        'selected': {'modelId': model_id, 'checkpointId': checkpoint_id},
                        'connectedResidentService': True, 'reusedConnection': True,
                        'preflight': {'success': True, 'connectedServiceIdentityVerified': True,
                                      'connectedResidentService': True, 'diskAssetsRevalidated': False,
                                      'restartabilityVerified': False},
                        'runtime': {'skipped': '保留当前已核验的驻留模型连接'},
                        'stopped': None, 'hotReload': False,
                        'message': '当前驻留模型身份已核验，保留现有连接；未重新部署，磁盘权重是否可重启未核验。'}
            remote_resident = False
            if not target_health.get('active') and before['a800'].get('allowExternalServer'):
                resident_health = self.remote_resident_health(settings)
                if resident_health.get('active'):
                    # Check identity before changing configuration or stopping
                    # the working connection, including when disk weights have
                    # been pruned since this resident loaded them.
                    self.validate_health(settings, resident_health)
                    target_health = resident_health
                    remote_resident = True
            attach = bool(remote_resident or (target_health.get('active') and not target_is_owned))
            if attach:
                if not before['a800'].get('allowExternalServer'):
                    raise self.Error('目标端口已有外部策略服务；确认独占使用后，可在连接设置中启用连接已有外部服务。', 409, 'external_policy_server_requires_confirmation')
                self.validate_health(settings, target_health)
                settings['allowExternalServer'] = True
                update['a800'] = settings
            elif health.get('active') and not owned.get('running'):
                raise self.Error('当前服务由外部进程管理；本工具不会停止或替换它。', 409, 'external_process')
            # Preserve the working server/config on missing assets or failed SSH.
            preflight = ({'success': True, 'connectedServiceIdentityVerified': True,
                          'connectedResidentService': remote_resident,
                          'diskAssetsRevalidated': False, 'restartabilityVerified': False}
                         if attach else self.preflight(settings, selection))
            runtime = {'skipped': '连接已核验的外部服务'} if attach else self.stage_runtime(settings)
            self.assert_idle()
            previous_external = o.external_server
            previous_tunnel_only = getattr(o, '_a800_tunnel_only', False)
            stopped = o.a800.stop() if owned.get('running') else None
            o.a800_launch_settings = None
            o._a800_tunnel_only = False
            o.external_server = attach
            try:
                saved = o.config_store.save(update)
                o._last_policy_health = None
                o.refresh_config()
                if remote_resident:
                    # Only reconnect this verified resident. If it disappeared
                    # after the probe, restore the previous connection rather
                    # than falling through to a new model deployment.
                    connected = o._recover_a800_tunnel(settings)
                    if not connected or not connected.get('active'):
                        raise self.Error('已核验的驻留策略连接失败，已保留原模型配置；未重新部署。',
                                         502, 'resident_policy_connection_failed')
                    started = {'process': o.a800.status(), 'health': connected,
                               'connectedResidentService': True}
                else:
                    started = o.start_a800()
                if not started.get('process', {}).get('running') and not started.get('health', {}).get('active'):
                    raise self.Error('新模型启动进程已退出，请查看服务日志。', 502, 'model_launch_failed')
            except Exception:
                # A failed local launch must not leave half-switched Client args.
                o.a800.stop()
                o.a800_launch_settings = None
                o._a800_tunnel_only = previous_tunnel_only
                o.external_server = previous_external
                o.config_store.replace(before)
                o.refresh_config()
                if owned.get('running'):
                    try:
                        o.start_a800()
                    except Exception:
                        pass  # Original launch error remains authoritative.
                raise
            return {**started, 'config': saved, 'selected': {'modelId': model_id, 'checkpointId': checkpoint_id},
                    'preflight': preflight, 'runtime': runtime, 'stopped': stopped,
                    'message': ('已连接身份核验通过的驻留模型并应用 Client 配置；未重新检查磁盘权重，不保证可重新部署。'
                                if remote_resident else
                                '模型与 Client 配置已一起应用；服务完成加载并核验权重后即可使用。'),
                    'hotReload': False}
        finally:
            if reconnect_locked:
                o._a800_reconnect_lock.release()
            o.start_lock.release()
