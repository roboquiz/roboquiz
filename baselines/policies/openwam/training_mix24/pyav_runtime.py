"""Keep FFmpeg decoder teardown out of Python's logging/GIL callback.

Some upstream imports enable the PyAV Python callback (even with FATAL level).
Reset it immediately before every real camera decode, including forked/spawned
workers. This does not change frames, timestamps, codec threads or sampling.
"""
import functools
import os

_announced = set()


def configure_logging(env_key='OPENWAM_PYAV_LOGGING'):
    import av

    mode = os.environ.get(env_key, 'disabled')
    if mode not in ('disabled', 'original'):
        raise ValueError(f'Invalid {env_key}={mode!r}; use disabled or original')
    before = av.logging.get_level()
    if mode == 'disabled':
        # Set unconditionally: later imports can reinstall the Python callback.
        # Checking get_level() alone is not a reliable callback-pointer check.
        av.logging.set_level(None)
        if av.logging.get_level() is not None:
            raise RuntimeError('Failed to disable the PyAV Python logging callback')
    identity = (os.getpid(), env_key, mode)
    if identity not in _announced:
        _announced.add(identity)
        os.write(1, (f'[PYAV GUARD] pid={os.getpid()} rank={os.environ.get("RANK", "unset")} '
                     f'policy={mode} env={env_key} level_before={before} level_after={av.logging.get_level()} '
                     'decoder_threads=unchanged\n').encode())
    return mode


def install_decoder_guard(reader, env_key='OPENWAM_PYAV_LOGGING'):
    original = reader.decode_frames
    if getattr(original, '_mix24_pyav_guard_env', None) == env_key:
        return
    if getattr(original, '_openwam_pyav_guard', False):
        original = original.__wrapped__

    @functools.wraps(original)
    def decode(*args, **kwargs):
        configure_logging(env_key)
        return original(*args, **kwargs)

    decode._openwam_pyav_guard = True
    decode._mix24_pyav_guard_env = env_key
    reader.decode_frames = decode
