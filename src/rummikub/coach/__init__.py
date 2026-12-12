"""Real-time coach (M6): read the phone screen, advise, guide one drag at a time."""

import os

MODELS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")


def default_model(players: int) -> str:
    """The strongest trained model for this player count (docs/EVALUATION.md):
    m4 is clearly stronger with 2 players; with 3-4 players m3_v2 is at least as good
    (4-player Elo 1187 vs 1158, overlapping intervals)."""
    return os.path.join(MODELS, "m4.npz" if players == 2 else "m3_v2.npz")
