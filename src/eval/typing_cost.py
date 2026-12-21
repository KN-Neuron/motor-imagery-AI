"""
Expected cost of typing one character with the BrainBoard speller driven by a binary MI decoder.

Speller mechanics (KN-Neuron/BrainBoard-Keyboard, ``src/speller/state.py``): left / right motor
imagery moves a cursor around a RING of sectors, a deliberate blink selects the sector; inside the
sector left / right moves around a ring of letters, a blink commits the letter. Both cursors start
at position 0 every time (sector navigation restarts after each committed letter).

Model (stated in the paper as assumptions, nothing here is fitted to data):
- every left / right command is decoded correctly with probability ``p`` (the subject's offline
  accuracy), independently of everything else; an error moves the cursor the other way;
- the user always intends the shorter way round to the target and stops as soon as the cursor is on
  it, so errors are corrected by further moves; no wrong letter is ever committed;
- a blink is detected with probability ``p_blink`` (missed blinks are repeated); no false blinks;
- every action (move or blink) costs one decision period ``t_action`` seconds (the BrainBoard
  pipeline classifies one 4 s epoch per action).
The expected number of moves on a ring is solved exactly as a Markov chain hitting time.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np

# Layouts of KN-Neuron/BrainBoard-Keyboard (MIT licence, KN Neuron): sector -> letters, ring order.
BRAINBOARD_STATIC = (  # src/speller/static_layout.py, the original 5 x 6 grid
    tuple("abcdef"),
    tuple("ghijkl"),
    tuple("mnopqr"),
    tuple("stuvwx"),
    ("y", "z", " ", ".", ",", "?"),
)
BRAINBOARD_HEX_EN = (  # src/speller/hex_layout.py, 6 x 6, frequent English letters first
    tuple("etaoin"),
    tuple("shrdlc"),
    tuple("umwfgy"),
    tuple("pbvkjx"),
    ("q", "z", " ", ".", ",", "?"),
    ("'", "·", "·", "·", "·", "·"),
)
LAYOUTS = {"brainboard_static": BRAINBOARD_STATIC, "brainboard_hex_en": BRAINBOARD_HEX_EN}
PLACEHOLDER = "·"


@lru_cache(maxsize=4096)
def _ring_hitting_times(n: int, p: float) -> tuple[float, ...]:
    """Expected moves to reach position 0 from each position of an n-ring, shortest-way policy."""
    if n == 1:
        return (0.0,)
    A, b = np.zeros((n, n)), np.zeros(n)
    A[0, 0] = 1.0
    for x in range(1, n):
        d = -1 if x <= n - x else 1  # toward 0 the shorter way; tie (antipode) -> any side
        A[x, x] += 1.0
        A[x, (x + d) % n] -= p
        A[x, (x - d) % n] -= 1.0 - p
        b[x] = 1.0
    return tuple(np.linalg.solve(A, b))


def ring_moves(n: int, start: int, target: int, p: float) -> float:
    """Expected number of left/right commands to bring the cursor from ``start`` to ``target``."""
    if not 0.0 < p <= 1.0:
        raise ValueError(f"p must be in (0, 1], got {p}")
    return _ring_hitting_times(n, round(float(p), 12))[(start - target) % n]


def char_costs(layout, p: float, p_blink: float = 1.0) -> dict[str, float]:
    """Expected actions (moves + blinks) to commit each character of ``layout``."""
    if not 0.0 < p_blink <= 1.0:
        raise ValueError(f"p_blink must be in (0, 1], got {p_blink}")
    blink = 1.0 / p_blink
    out = {}
    for s, letters in enumerate(layout):
        to_sector = ring_moves(len(layout), 0, s, p) + blink
        for j, ch in enumerate(letters):
            if ch != PLACEHOLDER:
                out.setdefault(ch, to_sector + ring_moves(len(letters), 0, j, p) + blink)
    return out


def char_weights(text: str | None, layout) -> dict[str, float]:
    """Character frequencies of ``text`` restricted to the layout (lower-cased); uniform if None."""
    chars = [c for row in layout for c in row if c != PLACEHOLDER]
    if text is None:
        return {c: 1.0 / len(chars) for c in chars}
    counts = Counter(c for c in text.lower() if c in set(chars))
    if not counts:
        raise ValueError("text has no character of the layout")
    total = sum(counts.values())
    return {c: n / total for c, n in counts.items()}


def expected_actions(layout, p: float, weights: dict[str, float], p_blink: float = 1.0) -> float:
    costs = char_costs(layout, p, p_blink)
    return float(sum(w * costs[c] for c, w in weights.items()))


def chars_per_minute(actions_per_char, t_action: float = 4.0):
    return 60.0 / (np.asarray(actions_per_char, float) * t_action)
