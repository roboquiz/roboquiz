"""Failure paths must not admit unbound predictions or execute stale controls."""
import numpy as np
import pytest

from .planning import CAMS,Snapshot,StalePlanError,execute_prefix
from .run_loop import obtain_previews
from .test_planning import make_plan
from .agent import call,tool_result


class BrokenWorld:
    def preview(self,*args):
        raise RuntimeError("Stale/misbound ACWM response")


def test_preview_failure_returns_only_real_images_and_leaves_robot_untouched(tmp_path):
    env,snapshot,plan=make_plan()
    previews,mode=obtain_previews(BrokenWorld(),snapshot,[plan]*3,tmp_path,"correct","real-only")
    assert mode=="without" and env.steps==0
    for preview in previews:
        for camera in CAMS:
            assert not preview["frames"][camera].any()  # Fake real observation is black.
    assert (tmp_path/"preview_failure.json").exists()


def test_diagnostic_or_strict_preview_failure_cannot_be_recorded_as_full_pass(tmp_path):
    _,snapshot,plan=make_plan()
    for mode,policy in [("shuffled","real-only"),("correct","stop")]:
        with pytest.raises(RuntimeError,match="misbound"):
            obtain_previews(BrokenWorld(),snapshot,[plan]*3,tmp_path,mode,policy)


def test_stale_controls_can_be_recompiled_only_after_new_perception():
    env,snapshot,plan=make_plan();env.steps=1
    with pytest.raises(StalePlanError):execute_prefix(env,snapshot,plan)
    fresh=Snapshot.capture(env,snapshot.grips)
    assert fresh.fingerprint!=snapshot.fingerprint and env.steps==1


def test_automatic_tool_route_still_requires_native_call():
    class Fake:
        def complete(self,*args,**kwargs):
            assert kwargs["tool_choice"]=="auto"
            return {"choices":[{"message":{"content":"I choose zero"}}]}
    response=call(Fake(),"select_candidate","select",{},[],"test")
    with pytest.raises(RuntimeError,match="absent"):
        tool_result(response,"select_candidate")


def test_reused_attempt_cannot_overwrite_existing_evidence(tmp_path,monkeypatch):
    import sys
    from . import run_loop
    previous=tmp_path/"old_run";previous.mkdir()
    evidence=previous/"loop_result.json";evidence.write_text('{"status":"old evidence"}')
    monkeypatch.setattr(run_loop,"DEFAULT_RUN",tmp_path)
    monkeypatch.setattr(sys,"argv",["run_loop","--name","old_run"])
    with pytest.raises(FileExistsError):run_loop.main()
    assert evidence.read_text()=='{"status":"old evidence"}'
