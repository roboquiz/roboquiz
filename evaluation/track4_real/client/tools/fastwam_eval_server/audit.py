"""Load one reviewed checkpoint and infer from a saved real observation; no IO to robots."""
import argparse
import json
import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.fastwam_eval_server.adapter import FastWAMAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "checkpoint", "config", "stats", "pretrained-base", "fastwam-assets", "observation", "output"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--kind", choices=("fastwam", "ahawam"), default="fastwam")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--text-cache")
    args = vars(parser.parse_args())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    observation, output = Path(args.pop("observation")), Path(args.pop("output"))
    started = time.perf_counter()
    adapter = FastWAMAdapter(**args)
    loaded = time.perf_counter()
    payload = json.loads(observation.read_text())
    payload["state"] = payload.get("state", payload.get("joint14"))
    actions = adapter.predict(payload)
    record = {"metadata": adapter.metadata, "loadSeconds": loaded - started,
              "prediction": adapter.last_prediction_metadata, "actions": actions.tolist(),
              "shape": list(actions.shape), "hardwareCommandsSent": 0,
              "observation": str(observation)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps({"output": str(output), "shape": list(actions.shape),
                      "loadSeconds": loaded - started,
                      "inferenceSeconds": record["prediction"]["inferenceSeconds"]}), flush=True)


if __name__ == "__main__":
    main()
