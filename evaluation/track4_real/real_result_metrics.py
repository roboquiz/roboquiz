"""Presentation aggregates of the archived per-case T4 percentages."""


def subtask_mean(task, scope=None):
    """Average saved percentages across cases, including mixed towel catalogs.

    This preserves each recording's original denominator; it does not rescore
    the checklist or treat three-item and four-item catalogs as identical.
    The manuscript documents the catalogs and retains their separate results.
    """
    if scope is None:
        assert sum(v['n'] for v in task['scopes'].values()) == task['n']
        return sum(v['n'] * subtask_mean(task, name)
                   for name, v in task['scopes'].items()) / task['n']
    aggregate = task['scopes'][scope]
    if aggregate['subtask'] is not None:
        return aggregate['subtask']
    catalogs = [v for v in task['versioned'] if v['scope'] == scope]
    assert catalogs and sum(v['n'] for v in catalogs) == aggregate['n']
    assert all(v['subtask'] is not None for v in catalogs)
    return sum(v['n'] * v['subtask'] for v in catalogs) / aggregate['n']
