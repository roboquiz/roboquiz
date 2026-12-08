"""Finite owner-side RPC wait for native planner initialization and CUDA calls."""

from .runtime.goal_planner import validate_goal_planner_config


class GoalDeadlineRPC:
    """Bound the read, never retry it; normal owner cleanup stops a hung server.

    The server's Python signal cannot interrupt every CUDA/native call. A socket
    deadline makes that failure observable by the controller; the underlying
    pinned client closes itself on timeout, and NativeSession owns process exit.
    """

    def __init__(self, client, config):
        self.client = client
        frozen = validate_goal_planner_config(config)
        self.deadline_seconds = (
            frozen["max_initialization_seconds"] + frozen["max_plan_seconds"] + 15
        )

    def request(self, operation, **arguments):
        if operation != "goal_plan":
            return self.client.request(operation, **arguments)
        sock = self.client.sock
        if sock is None:
            raise RuntimeError("Planner RPC is closed; an uncertain call cannot replay")
        old = sock.gettimeout()
        sock.settimeout(self.deadline_seconds)
        try:
            return self.client.request(operation, **arguments)
        finally:
            if self.client.sock is sock:
                sock.settimeout(old)

    def close(self):
        return self.client.close()
