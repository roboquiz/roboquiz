"""The e²RUA benchmark: every model from one config file, one pinned suite, one results store, one board.

* ``catalog``  model configs (configs/models/<slug>.json)
* ``suite``    the 600 shared RoboQuiz cases and their documented exclusions
* ``runner``   GPU lanes that run the engine on the model's missing cases
* ``store``    the results store (one selected episode per model and case)
* ``probes``   post-episode probes (VQA v3 bank, C2/C3)
* ``board``    the board: the paper's scoring (the only one)
* ``records``  per-episode verification and in-episode probe grades used by the board
"""
