import json
from types import SimpleNamespace

from pyrualean_full.decision_replay.legacy.replay_action_validations_v1 import CAMERAS, PairedViews


def test_single_view_delivers_all_cameras_and_blocks_direct_frame(tmp_path):
    class Forecast:
        def frame(self, camera, time):
            return camera, time

    image = []
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"actions_executed": 0}))
    toolkit = SimpleNamespace(calls_used=3, _globals={}, _display=image.append)
    views = PairedViews(toolkit, Forecast, state)
    forecast = Forecast()
    views.install()
    try:
        views.view_allowed = True
        toolkit._globals["view_prediction"](forecast, [0, 1.2])
        toolkit._globals["view_prediction"](forecast, [2.4])
        assert image == [(c, t) for t in (0, 1.2) for c in CAMERAS]
        assert len(views.records) == 1 and views.records[0]["delivered_images"] == 6
        try:
            forecast.frame("cam_head", 0)
        except ValueError:
            pass
        else:
            raise AssertionError("Direct prediction view should be blocked")
    finally:
        views.close()
    assert forecast.frame("cam_head", 0) == ("cam_head", 0)


def test_single_view_cannot_follow_a_forecast_or_motion(tmp_path):
    class Forecast:
        def frame(self, camera, time):
            raise AssertionError("Invalid view reached the model output")

    state = tmp_path / "state.json"
    state.write_text(json.dumps({"actions_executed": 1}))
    toolkit = SimpleNamespace(calls_used=3, _globals={}, _display=lambda frame: None)
    views = PairedViews(toolkit, Forecast, state)
    views.view_allowed = True
    assert views.view(Forecast(), [0]) is None
    state.write_text(json.dumps({"actions_executed": 0}))
    toolkit.calls_used += 1
    assert views.view(Forecast(), [0]) is None
    assert not views.used and views.records == []
