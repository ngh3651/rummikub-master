"""Real-time coach (M6): read the phone screen, advise, guide one drag at a time."""

import os

MODELS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")


def default_model(players: int) -> str:
    """The strongest trained model for this player count (docs/EVALUATION.md):
    m5 is the strongest with 2 players (55% vs m4, 81% vs tactician); with 3-4 players
    m3_v2 is still at least as good (4-player Elo m3_v2 1178, m5 1161, m4 1153, overlapping intervals)."""
    return os.path.join(MODELS, "m5.npz" if players == 2 else "m3_v2.npz")
