"""OpenWAM -> Agilex evaluation client helpers.

The package deliberately keeps the wire/geometry portion independent from ROS.
This lets the evaluator validate the server contract and EEF20 conversion on a
workstation before enabling robot publishers.
"""

from .client import (
    ACTION_DIMS,
    ActionContractError,
    ActionInterface,
    OpenWAMAgilexClient,
    RosActionPublisher,
    action_to_commands,
    check_server_contract,
    eef20_to_poscmd,
    validate_action,
)

__all__ = [
    "ACTION_DIMS",
    "ActionContractError",
    "ActionInterface",
    "OpenWAMAgilexClient",
    "RosActionPublisher",
    "action_to_commands",
    "check_server_contract",
    "eef20_to_poscmd",
    "validate_action",
]
