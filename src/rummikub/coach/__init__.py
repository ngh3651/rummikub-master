"""Real-time coach (M6): read the phone screen, advise, guide one drag at a time."""

import os
from typing import Optional

MODELS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")


def default_model(players: int) -> str:
    """The strongest trained model for this player count (docs/EVALUATION.md):
    m5 is the strongest with 2 players (55% vs m4, 81% vs tactician); with 3-4 players
    m3_v2 is still at least as good (4-player Elo m3_v2 1178, m5 1161, m4 1153, overlapping intervals)."""
    return os.path.join(MODELS, "m5.npz" if players == 2 else "m3_v2.npz")


def default_agent(players: int, models_dir: Optional[str] = None):
    """The coach's AI for this player count: the value agent on :func:`default_model`.

    ``models_dir``: where the model files are, when not in the repository's ``models/``
    (the phone app packs them elsewhere); the file name still comes from
    :func:`default_model`, so changing the default model there changes it everywhere.
    """
    from ..agents.value import ValueAgent
    from ..mlp import MLP

    path = default_model(players)
    if models_dir is not None:
        path = os.path.join(models_dir, os.path.basename(path))
    return ValueAgent(MLP.load(path))
