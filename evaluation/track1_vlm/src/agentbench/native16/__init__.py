"""Native milestone C2/C3 evaluation, independent of legacy snapshot scoring."""

PROTOCOL = "agentbench.native16.c2c3.v1"
CATALOGUE_SCHEMA = "agentbench.native16.catalogue.v1"
SCORE_SCHEMA = "agentbench.native16.score.v1"
AGGREGATION_SCHEMA = "agentbench.native16.aggregation.v1"


class Native16Invalid(ValueError):
    """An evaluation artifact is invalid and must not become a candidate error."""
