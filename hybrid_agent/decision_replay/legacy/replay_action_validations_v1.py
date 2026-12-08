"""Opt-in execution rules for two isolated replay validations."""
import math
import json


DIAGNOSTIC = "execution_opportunity_v1"
PILOT = "single_view_paired_v1"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")

DIAGNOSTIC_PROMPT = (
    "You have one final response. Execute the immediate physical step now using one Python tool cell "
    "(multiple real robot controls and their feedback are allowed in that cell), or call finish to "
    "explicitly abandon this step. Use the observations already shown. Do not request a forecast or "
    "use a separate observation-only tool cell."
)
PILOT_PROMPT = (
    "Work on the immediate physical step from this decision point. The initial forecast is already shown. "
    "You have two responses. Round 1 may execute, request a fresh forecast, or use one optional extra frame "
    "view. For the extra view use view_prediction(f, [t1, t2]) once with the forecast variable f and times "
    "in seconds. This returns the head, left wrist and right wrist together for each time. Direct frame "
    "access is disabled. A fresh forecast already returns all three panels. If round 1 requests a forecast, "
    "round 2 is for execution or explicit abandonment. Otherwise round 2 may execute or request one fresh "
    "forecast. Round 3 is available only if round 2 returns and presents a valid fresh forecast before "
    "attempting the physical step. On your final response use one Python cell for execution with any "
    "feedback needed in that cell, or call finish to explicitly abandon the step."
)
FINAL_PROMPT = (
    "This is your final response. Execute the immediate physical step in one Python cell, "
    "or explicitly abandon it with finish. No further forecast or observation-only turn is available."
)


class PairedViews:
    def __init__(self, toolkit, forecast_request, state_path):
        self.toolkit = toolkit
        self.forecast_request = forecast_request
        self.native_frame = forecast_request.frame
        self.state_path = state_path
        self.initial_forecasts = toolkit.calls_used
        self.round = 1
        self.used = False
        self.view_allowed = False
        self.records = []

    def install(self):
        def blocked_frame(*_args, **_kwargs):
            raise ValueError("Use view_prediction(f, times) for the optional extra three-camera view.")
        self.forecast_request.frame = blocked_frame
        self.toolkit._globals["view_prediction"] = self.view

    def close(self):
        self.forecast_request.frame = self.native_frame

    def view(self, forecast, times):
        if (not self.view_allowed or self.used or self.toolkit.calls_used != self.initial_forecasts
                or json.loads(self.state_path.read_text())["actions_executed"] != 0):
            print("Prediction view denied: the optional view is available once in round 1 before a forecast or motion.")
            return None
        if not isinstance(forecast, self.forecast_request) or not isinstance(times, (list, tuple)) or not 1 <= len(times) <= 9:
            raise ValueError("Supply a forecast variable and 1 to 9 times in seconds.")
        if not all(type(t) in (int, float) and math.isfinite(t) for t in times):
            raise ValueError("Prediction times must be finite numbers.")
        frames = [self.native_frame(forecast, camera, t) for t in times for camera in CAMERAS]
        self.used = True
        self.records.append(dict(round=self.round, cameras=list(CAMERAS), requested_times_s=list(times),
                                 delivered_images=len(frames)))
        for frame in frames:
            self.toolkit._display(frame)
