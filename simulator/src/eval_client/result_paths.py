"""One result layout for simulator reports and restart manifests."""

import os


def result_group(benchmark, task, policy, config, seed, label):
    root = os.environ.get("ROBOQUIZ_EVAL_RESULTS_DIR") or "eval_result"
    return os.path.join(root, benchmark, task, policy, config, f"{seed}_{label}")
