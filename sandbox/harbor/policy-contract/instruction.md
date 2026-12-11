# Implement a RoboQuiz policy adapter

Write `/app/server.py`, a Python WebSocket server that implements a hold-position policy for synthetic robot observations. It must accept `--port PORT --interface joint14` or `--port PORT --interface eef20` and listen on `127.0.0.1` at that port. Use the installed `websockets` package. All requests and responses are JSON objects sent as text frames.

- A `{"type":"ping"}` request returns a `pong` with `representation` set to `joint` for `joint14` or `eef` for `eef20`, and `action_dim` set to 14 or 20, respectively.
- A `{"type":"reset"}` request returns `{"type":"reset_ack"}`. The next observation is from a new episode.
- An `obs` request contains `state`, a vector of 14 or 20 finite numbers in the negotiated interface. Return `{"type":"action_chunk","actions":[...]}` with exactly three copies of the current state in order. Use the state from each new request. Extra observation fields, such as the camera images and language prompt, may be ignored.

Support both interfaces with the same script. The server needs no model, credentials, external network, or physical hardware.
