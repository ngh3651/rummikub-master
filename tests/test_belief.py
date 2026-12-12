import random

from rummikub.belief import uniform_beliefs
from rummikub.game import GameState, Rules
from rummikub.tiles import NUM_TYPES, parse_tile


def test_uniform_beliefs_match_simulation():
    g = GameState.new(Rules(num_players=3), seed=5)
    obs = g.observation(0)
    beliefs = uniform_beliefs(obs)
    unseen_tiles = [t for t in range(NUM_TYPES) for _ in range(obs.unseen[t])]
    sizes = [obs.hand_sizes[1], obs.hand_sizes[2]]
    rng = random.Random(0)
    target = parse_tile("R5")
    hits = [0, 0]
    pool_first = 0
    trials = 20000
    for _ in range(trials):
        rng.shuffle(unseen_tiles)
        a = unseen_tiles[: sizes[0]]
        b = unseen_tiles[sizes[0]: sizes[0] + sizes[1]]
        pool = unseen_tiles[sizes[0] + sizes[1]:]
        hits[0] += target in a
        hits[1] += target in b
        pool_first += pool[0] == target
    bel = beliefs[target]
    assert abs(bel.p_held[1] - hits[0] / trials) < 0.015
    assert abs(bel.p_held[2] - hits[1] / trials) < 0.015
    assert abs(bel.p_next_draw - pool_first / trials) < 0.01


def test_probabilities_are_consistent():
    g = GameState.new(Rules(num_players=4), seed=1)
    obs = g.observation(2)
    beliefs = uniform_beliefs(obs)
    assert abs(sum(b.p_next_draw for b in beliefs) - 1.0) < 1e-9
    for b in beliefs:
        if b.unseen == 0:
            assert b.p_next_draw == 0 and all(v == 0 for v in b.p_held.values())
