"""EE20 server boundary using an independent uv Python; no conda activation."""
import argparse
import os
from pathlib import Path
import sys

P=Path(__file__).resolve().parent
XPL=P.parents[1]
BENCH=XPL.parent


def main():
    parser=argparse.ArgumentParser(__doc__)
    for name in ("bench","task","checkpoint","robot","action","seed","gpu","uv_env","port"):
        parser.add_argument(name)
    parser.add_argument("host",nargs="?",default="localhost")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if args.robot!="arx_x5" or args.action not in ("ee","joint"):
        raise ValueError("Prepared Pi05 server requires arx_x5 and ee or joint")
    expected=Path("./runs")
    env=expected if args.uv_env=="uv" else Path(args.uv_env).resolve()
    if env!=expected:
        raise ValueError("EE20 deployment must use its independent GPU uv environment")
    sys.path.insert(0,str(BENCH))
    from XPolicyLab.utils.process_data import get_robot_action_dim_info
    dimensions=get_robot_action_dim_info(args.robot)
    if dimensions["arm_dim"] != [6,6] or dimensions["ee_dim"] != [1,1]:
        raise ValueError("EE20 deployment requires the registered dual-arm/gripper layout")
    joint=args.action=="joint"
    action_width=(sum(dimensions["arm_dim"])+sum(dimensions["ee_dim"])
                  if joint else 7*len(dimensions["arm_dim"])+sum(dimensions["ee_dim"]))
    config=os.environ.get("OPENPI_DEPLOY_CONFIG",
                          str(P/("deploy.joint14.yml" if joint else "deploy.ee20.yml")))
    profile=os.environ.get("OPENPI_TRAIN_CONFIG_NAME",
                           "pi05_joint14_mix24_sdk_v1" if joint else "pi05_ee20_official26")
    allowed=(("pi05_joint14_mix24_sdk_v1", "pi05_joint14_mix24_chunkquantile_v2") if joint
             else ("pi05_ee20_official26","pi05_ee20_curated25_v4","pi05_ee20_mix24_sdk_v1"))
    if profile not in allowed:
        raise ValueError("Requested Pi05 training profile/action type mismatch")
    command=[str(env/"bin/python"),str(XPL/"setup_policy_server.py"),
             "--config_path",config,"--overrides",
             f"port={args.port}",f"host={args.host}",f"bench_name={args.bench}",
             f"task_name={args.task}",f"ckpt_name={args.checkpoint}",
             f"env_cfg_type={args.robot}",f"seed={args.seed}","policy_name=Pi_05",
             f"action_type={args.action}",f"action_dim={action_width}",f"train_config_name={profile}"]
    if args.dry_run:
        import json
        print(json.dumps(dict(command=command,RGB="already_decoded",
                              action_packet=("joint14" if joint else "xyz+wxyz"),
                              action_packet_width=action_width,training_started=False),indent=2))
        return
    if not Path(command[0]).is_file():
        raise FileNotFoundError(env)
    os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
    os.environ["PYTHONNOUSERSITE"]="1"
    os.environ["PYTHONPATH"]=":".join(map(str,[BENCH,P/"openpi/src",P/"openpi/packages/openpi-client/src"]))
    os.execv(command[0],command)


if __name__=="__main__":
    main()
