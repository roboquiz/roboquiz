import copy
from pathlib import Path

import pytest

from agentbench.id24.manifest import load_manifest
from agentbench.id24.planning import make_plan, run_config_from_plan, validate_legacy
from agentbench.storage import read_json

ROOT = Path(__file__).resolve().parents[1]






