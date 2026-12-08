"""Scoped analysis tools for the Kimi policy; never grant simulator/source access."""
from __future__ import annotations

import ast
import base64
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile

from .io import InputError


MAX_TEXT = 32768
MAX_IMAGE = 10 * 1024 * 1024
PUBLIC_FILE = re.compile(r'(?:history|progress)\.json|(?:request|response|edit)_\d+\.json|execution_\d+\.npz')


def safe_calculate(expression):
    """Small numeric evaluator: no Python attributes, imports, comprehensions or IO."""
    if not isinstance(expression, str) or len(expression) > 4096:
        raise InputError('Calculation must be a string of at most 4096 characters')
    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError as error:
        raise InputError('Invalid numeric expression') from error
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise InputError('Calculation is too complex')
    functions = {name: getattr(math, name) for name in (
        'sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2', 'radians',
        'degrees', 'hypot', 'ceil', 'floor', 'exp', 'log', 'log10')}
    functions.update(abs=abs, min=min, max=max, sum=sum, len=len, round=round)

    def checked(value):
        if isinstance(value, (tuple, list)):
            if len(value) > 64:
                raise InputError('Numeric arrays are limited to 64 entries')
            return [checked(item) for item in value]
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100:
            raise InputError('Calculation must produce finite bounded numbers')
        return value

    def evaluate(node):
        if isinstance(node, ast.Constant):
            return checked(node.value)
        if isinstance(node, (ast.List, ast.Tuple)):
            return checked([evaluate(item) for item in node.elts])
        if isinstance(node, ast.Name) and node.id in ('pi', 'e', 'tau'):
            return getattr(math, node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return checked(value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if type(left) not in (int, float) or type(right) not in (int, float):
                raise InputError('Arithmetic operands must be numbers')
            if isinstance(node.op, ast.Add): value = left + right
            elif isinstance(node.op, ast.Sub): value = left - right
            elif isinstance(node.op, ast.Mult): value = left * right
            elif isinstance(node.op, ast.Div): value = left / right
            elif isinstance(node.op, ast.FloorDiv): value = left // right
            elif isinstance(node.op, ast.Mod): value = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > 100 or abs(left) > 1e6:
                    raise InputError('Exponentiation exceeds numeric bounds')
                value = left ** right
            else: raise InputError('Unsupported arithmetic operation')
            return checked(value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            if node.keywords or len(node.args) > 64:
                raise InputError('Only positional numeric function arguments are supported')
            return checked(functions[node.func.id](*(evaluate(arg) for arg in node.args)))
        if isinstance(node, ast.Subscript):
            sequence, index = evaluate(node.value), evaluate(node.slice)
            if not isinstance(sequence, list) or type(index) is not int:
                raise InputError('Only literal numeric-array integer indexing is supported')
            return checked(sequence[index])
        raise InputError('Only numeric arithmetic, arrays and the documented math functions are allowed')
    try:
        return evaluate(tree.body)
    except (ArithmeticError, IndexError, TypeError, ValueError) as error:
        if isinstance(error, InputError): raise
        raise InputError('Invalid numeric calculation') from error


def image_attachment(path):
    path = Path(path)
    try:
        if path.stat().st_size > MAX_IMAGE:
            raise InputError('Image exceeds 10 MiB')
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
            kind = image.format
    except (OSError, ValueError) as error:
        if isinstance(error, InputError): raise
        raise InputError('Path must be a readable image') from error
    mime = {'PNG': 'image/png', 'JPEG': 'image/jpeg', 'WEBP': 'image/webp'}.get(kind)
    if not mime:
        raise InputError('Use PNG, JPEG or WebP images')
    data = path.read_bytes()
    return dict(type='image_url', image_url=dict(url=f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')))


class ScopedWorkspace:
    """Host-enforced allowlist, and optional network-free Linux namespace analysis."""
    def __init__(self, controller, agent, *, python=None, probe=True):
        self.controller = Path(controller).resolve()
        self.agent = Path(agent).resolve()
        self.python = Path(python or sys.executable).absolute()
        self.bwrap = shutil.which('bwrap') if sys.platform.startswith('linux') else None
        self.sandbox_ready = False
        self.sandbox_reason = 'bubblewrap unavailable; execute_python disabled'
        if self.bwrap and probe:
            try:
                result = self._execute('print("sandbox_ready")', timeout=10)
                self.sandbox_ready = result['returncode'] == 0 and result['stdout'].strip() == 'sandbox_ready'
                self.sandbox_reason = 'Linux bubblewrap namespaces verified' if self.sandbox_ready else 'bubblewrap probe failed; execute_python disabled'
            except (OSError, subprocess.SubprocessError, InputError):
                self.sandbox_reason = 'bubblewrap probe failed; execute_python disabled'

    def path(self, value, *, write=False):
        if not isinstance(value, str) or not value or '\x00' in value:
            raise InputError('A valid scoped path is required')
        candidate = Path(value)
        if not candidate.is_absolute(): candidate = self.agent / candidate
        # Reject symlinks even when the current target happens to be permitted.
        for item in (candidate, *candidate.parents):
            if item.is_symlink(): raise InputError('Symlinks are not allowed in analysis paths')
        candidate = candidate.resolve()
        agent_read = candidate.is_relative_to(self.agent)
        agent_write = candidate == self.agent/'NOTES.md' or candidate.is_relative_to(self.agent/'scratch')
        evidence = (candidate.is_relative_to(self.controller/'observations') or
                    candidate.is_relative_to(self.controller/'proposals') or
                    candidate.parent == self.controller and PUBLIC_FILE.fullmatch(candidate.name))
        if not (agent_write if write else agent_read or evidence):
            raise InputError('Path is outside the permitted episode evidence and analysis workspace')
        return candidate

    def read_file(self, path, offset=0, max_chars=MAX_TEXT):
        if type(offset) is not int or offset < 0 or type(max_chars) is not int or not 1 <= max_chars <= MAX_TEXT:
            raise InputError('Use a nonnegative offset and 1..32768 max_chars')
        source = self.path(path)
        if not source.is_file() or source.stat().st_size > 8 * 1024 * 1024:
            raise InputError('Read a regular UTF-8 file of at most 8 MiB; use sandbox analysis for arrays')
        try: value = source.read_text(encoding='utf-8')
        except UnicodeError as error: raise InputError('Binary file; use sandbox analysis for NPZ data') from error
        return dict(path=str(source), text=value[offset:offset+max_chars], total_chars=len(value), next_offset=offset+max_chars if len(value)>offset+max_chars else None)

    def list_files(self, path):
        folder = self.path(path)
        if not folder.is_dir(): raise InputError('Path is not a permitted directory')
        values = []
        for item in sorted(folder.iterdir()):
            try: allowed = self.path(str(item))
            except InputError: continue
            values.append(dict(path=str(allowed), directory=allowed.is_dir()))
            if len(values) >= 200: break
        return dict(entries=values, limit=200)

    def write_file(self, path, content):
        if not isinstance(content, str) or len(content.encode()) > 128 * 1024:
            raise InputError('Write at most 128 KiB UTF-8 text')
        destination = self.path(path, write=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding='utf-8')
        return dict(path=str(destination), bytes=len(content.encode()))

    def view_image(self, path):
        source = self.path(path)
        return dict(path=str(source)), [image_attachment(source)]

    def calculate(self, expression):
        return dict(expression=expression, result=safe_calculate(expression))

    def _mounts(self):
        # Runtime only, never /home, /root, /bh, /media, credentials or project source.
        paths = [Path(p) for p in ('/usr', '/lib', '/lib64', '/bin') if Path(p).exists()]
        paths += [Path(sys.prefix), Path(sys.base_prefix), self.python, self.python.resolve()]
        result = []
        for path in sorted(set(paths), key=lambda p: len(p.parts)):
            if not any(path.is_relative_to(parent) for parent in result): result.append(path)
        return result

    def _argv(self, script):
        if not self.bwrap: raise InputError('Sandboxed Python is unavailable; use calculate/read_file/view_image')
        argv = [self.bwrap, '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
                '--dev', '/dev', '--tmpfs', '/tmp']
        for path in self._mounts(): argv += ['--ro-bind', str(path), str(path)]
        # The entire controller is NEVER mounted. Only public per-episode data.
        for name in ('observations', 'proposals'):
            folder = self.controller/name
            if folder.is_dir():
                self.path(str(folder))
                argv += ['--ro-bind', str(folder), str(folder)]
        for path in self.controller.iterdir():
            if path.is_file() and PUBLIC_FILE.fullmatch(path.name):
                self.path(str(path))
                argv += ['--ro-bind', str(path), str(path)]
        argv += ['--ro-bind', str(self.agent), str(self.agent),
                 '--bind', str(self.agent/'scratch'), str(self.agent/'scratch'),
                 '--bind', str(self.agent/'NOTES.md'), str(self.agent/'NOTES.md'),
                 '--chdir', str(self.agent), '--setenv', 'HOME', str(self.agent),
                 '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'LANG', 'C.UTF-8',
                 '--setenv', 'OPENBLAS_NUM_THREADS', '1', '--setenv', 'OMP_NUM_THREADS', '1',
                 str(self.python), '-I', '-B', '-c', script]
        return argv

    def _execute(self, code, *, timeout=30):
        if not isinstance(code, str) or len(code.encode()) > 32768:
            raise InputError('Python analysis code is limited to 32 KiB')
        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (timeout+1, timeout+1))
            resource.setrlimit(resource.RLIMIT_FSIZE, (32*1024*1024, 32*1024*1024))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_AS, (4*1024**3, 4*1024**3))
            resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
        # File-backed output cannot grow Python host memory without bound.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(self._argv(code), stdin=subprocess.DEVNULL, stdout=stdout,
                stderr=stderr, env={}, start_new_session=True, preexec_fn=limits)
            try: returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise InputError('Sandboxed analysis exceeded its time limit; no robot action was executed')
            stdout.seek(0); stderr.seek(0)
            return dict(returncode=returncode, stdout=stdout.read(MAX_TEXT).decode(errors='replace'),
                        stderr=stderr.read(MAX_TEXT).decode(errors='replace'), output_limit_bytes=MAX_TEXT)

    def execute_python(self, code):
        if not self.sandbox_ready: raise InputError(self.sandbox_reason)
        return self._execute(code)

    def specs(self):
        def spec(name, description, properties, required=None):
            return dict(type='function', function=dict(name=name, description=description,
                parameters=dict(type='object', additionalProperties=False, properties=properties,
                                required=list(properties) if required is None else required)))
        string = dict(type='string')
        result = [
            spec('read_file', 'Read UTF-8 episode observations, proposals, history, notes or analysis files. No source, private evidence or other episodes.', dict(path=string, offset=dict(type='integer',minimum=0), max_chars=dict(type='integer',minimum=1,maximum=MAX_TEXT)), ['path']),
            spec('list_files', 'List files within an observation/proposal directory or your agent workspace.', dict(path=string)),
            spec('write_file', 'Write only NOTES.md or a file under scratch/. Evidence is read-only.', dict(path=string, content=string)),
            spec('view_image', 'Inspect an original episode image or a scratch crop; returns unmodified image bytes.', dict(path=string)),
            spec('calculate', 'Evaluate bounded numeric arithmetic, literal arrays and math functions: sqrt,sin,cos,tan,asin,acos,atan,atan2,radians,degrees,hypot,ceil,floor,exp,log,log10,abs,min,max,sum,len,round; constants pi,e,tau. No imports, attributes or IO.', dict(expression=string)),
        ]
        if self.sandbox_ready:
            result.append(spec('execute_python', 'Run Python analysis for up to30seconds in verified Linux bubblewrap namespaces. Only scoped episode evidence and agent context are readable; only NOTES.md/scratch writable. Network, credentials, simulator, source and other episodes unavailable. numpy/PIL may be imported if installed. Never use this to control robots.', dict(code=string)))
        return result
