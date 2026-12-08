"""Observe the single native fluid initialization without replaying its work."""

from copy import deepcopy
import math

from ..id24.runtime import ID24RuntimeError


CLOUD_MOTION_ERROR = "single canonical cloud unstable after commit"


def canonical_fluid_once(initializer, env, reference):
    """Keep the native post-commit result, including its failed proximity check.

    The locked owner raises immediately after its comparator returns false. Its
    exception traceback contains that original result and the seed it actually
    installed. Reading that exact function's frame adds no simulator operation,
    replaces no function, and does not rerun the native comparison.
    """
    try:
        seed, verification = initializer(env, reference=deepcopy(reference))
    except ValueError as error:
        if type(error) is not ValueError or error.args != (CLOUD_MOTION_ERROR,):
            raise
        code = getattr(initializer, "__code__", None)
        frames, trace = [], error.__traceback__
        while trace is not None:
            if code is not None and trace.tb_frame.f_code is code:
                frames.append(trace.tb_frame)
            trace = trace.tb_next
        if len(frames) != 1:
            raise ID24RuntimeError("pour_native_post_commit_result_unavailable") from error
        seed = deepcopy(frames[0].f_locals.get("seed"))
        same = deepcopy(frames[0].f_locals.get("same"))
        # The owner's structural-error result has no count/matching metrics.
        # Only its actual finite-cloud proximity result can be continued.
        if (not isinstance(seed, dict) or not isinstance(same, dict)
                or same.get("passed") is not False
                or type(same.get("count")) is not int or same["count"] <= 0
                or same["count"] != reference.get("particle_count")
                or type(same.get("one_to_one_matched")) is not int
                or not 0 <= same["one_to_one_matched"] < same["count"]
                or any(type(same.get(key)) not in (int, float) or not math.isfinite(same[key])
                       or same[key] < 0 for key in (
                           "tolerance_m", "pointwise_row_error_m", "symmetric_nearest_max_m"))
                or same["tolerance_m"] <= 0):
            raise ID24RuntimeError("pour_native_post_commit_result_invalid") from error
        verification = dict(passed=False, version=seed.get("version"),
                            unrecorded_commit_steps=1, post_step_stability=same)
        diagnostic = dict(native_initializer_returned=False,
                          native_exception={"type": "ValueError", "message": str(error)},
                          native_comparison_observed_from="original_initializer_exception_frame",
                          checker_recomputed=False, native_functions_replaced=False)
    else:
        diagnostic = dict(native_initializer_returned=True, native_exception=None,
                          native_comparison_observed_from="original_initializer_return",
                          checker_recomputed=False, native_functions_replaced=False)
    return seed, verification, diagnostic
