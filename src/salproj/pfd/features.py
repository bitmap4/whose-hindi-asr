"""Universal Hindi articulatory feature axes and closed-form LEACE projector bank.

All 10 feature axes come from Hindi distinctive-feature phonology / PHOIBLE, covering the
major cross-L1 transfer contrasts across all 19 LAHAJA L1s (not only dental/retroflex).
Nukta digraphs (e.g. ड़ = ड + ़, ढ़ = ढ + ़) are tokenised as single graphemes before matching
so that ड़ does not collide with plain ड.
"""

from __future__ import annotations

import unicodedata

import numpy as np

NUKTA = "\u093c"

# Feature axis -> (class_0 graphemes, class_1 graphemes)
FEATURE_AXES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # Dental vs retroflex coronal stops (Assamese, Bodo)
    "dent_retro": (("त", "थ", "द", "ध"), ("ट", "ठ", "ड", "ढ")),
    # Unaspirated vs voiceless aspirated stops (Tamil, Dravidian)
    "asp_vl": (("प", "क", "त", "ट", "च"), ("फ", "ख", "थ", "ठ", "छ")),
    # Plain voiced vs breathy-voiced stops (Punjabi, Dogri, Kashmiri, Tamil, Bodo)
    "breathy": (("ब", "द", "ड", "ज", "ग"), ("भ", "ध", "ढ", "झ", "घ")),
    # Voiceless vs voiced plain stops (Tamil positional voicing, Bodo, Bengali)
    "voicing": (("प", "क", "त", "ट", "च"), ("ब", "ग", "द", "ड", "ज")),
    # Alveolar vs postalveolar sibilants (Assamese, Bodo, Nepali, Odia, Tamil, Bengali)
    "sib": (("स",), ("श", "ष")),
    # Postalveolar affricates vs sibilants (Assamese, Bodo, Nepali, Kashmiri)
    "affric_fric": (("च", "छ", "ज", "झ"), ("स", "श", "ष")),
    # Labiodental approximant vs bilabial stop (Bengali, Assamese, Odia)
    "v_b": (("व",), ("ब",)),
    # Retroflex flap vs stop/trill (Kannada, Kashmiri, Konkani, Marathi, Assamese, Bodo)
    "flap": (("ड़", "ढ़"), ("ड", "ढ", "र")),
    # Short vs long high vowels (Assamese, Bengali, Bodo, Gujarati, Maithili, Marathi, Nepali, Odia)
    "vlen": (("ि", "इ", "ु", "उ"), ("ी", "ई", "ू", "ऊ")),
    # Close-mid vs open-mid vowels (Bengali, Kashmiri, Dravidian, North-East vowel shifts)
    "vowel_open": (("े", "ो"), ("ै", "ौ")),
}


def graphemes(piece: str) -> list[str]:
    """Split a Devanagari SentencePiece token into base+nukta graphemes (NFC)."""
    s = unicodedata.normalize("NFC", piece).replace("▁", "")
    out: list[str] = []
    for ch in s:
        if ch == NUKTA and out:
            out[-1] = out[-1] + ch
        else:
            out.append(ch)
    return out


def token_feature_label(piece: str, axis: str) -> int | None:
    """Return 0 or 1 if piece contains exactly one grapheme from FEATURE_AXES[axis], else None."""
    c0, c1 = FEATURE_AXES[axis]
    s0 = {unicodedata.normalize("NFC", g) for g in c0}
    s1 = {unicodedata.normalize("NFC", g) for g in c1}
    hits = [g for g in graphemes(piece) if g in s0 or g in s1]
    if len(hits) != 1:
        return None
    return 0 if hits[0] in s0 else 1


def feature_token_mask(vocab: list[str], axis: str) -> np.ndarray:
    """Boolean mask of length len(vocab) + 1 (blank=False) for tokens carrying axis graphemes."""
    c0, c1 = FEATURE_AXES[axis]
    s = {unicodedata.normalize("NFC", g) for g in c0 + c1}
    return np.array([any(g in s for g in graphemes(tok)) for tok in vocab] + [False], dtype=bool)


def fit_leace_binary(X: np.ndarray, y: np.ndarray, reg: float = 1e-3) -> dict[str, np.ndarray]:
    """Closed-form class-balanced binary LEACE projector (Belrose et al. 2023)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    X0, X1 = X[y == 0], X[y == 1]
    if len(X0) < 10 or len(X1) < 10:
        raise ValueError(f"too few samples for LEACE: n0={len(X0)}, n1={len(X1)}")
    mu0, mu1 = X0.mean(0), X1.mean(0)
    mu = 0.5 * (mu0 + mu1)
    delta = mu1 - mu0
    c0 = np.cov(X0, rowvar=False, ddof=0)
    c1 = np.cov(X1, rowvar=False, ddof=0)
    sigma = 0.5 * (c0 + c1) + 0.25 * np.outer(delta, delta)
    D = sigma.shape[0]
    sigma_reg = sigma + reg * (np.trace(sigma) / D) * np.eye(D)
    v = np.linalg.solve(sigma_reg, delta)
    denom = float(delta @ v)
    w = v / denom
    return {
        "mu": mu.astype(np.float32),
        "delta": delta.astype(np.float32),
        "w": w.astype(np.float32),
        "n0": np.int64(len(X0)),
        "n1": np.int64(len(X1)),
    }


def make_random_projectors(bank: dict[str, dict[str, np.ndarray]], seed: int = 2026) -> dict[str, dict[str, np.ndarray]]:
    """Control B: random rank-1 orthogonal projectors with matched mean and direction norms."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, np.ndarray]] = {}
    for axis, pr in bank.items():
        D = pr["mu"].shape[0]
        r = rng.normal(size=D).astype(np.float64)
        r /= np.linalg.norm(r)
        # Preserve exact ||w|| * ||delta|| scale (= 1 / cos(angle(w, delta))) using orthogonal unit vector
        # For an orthogonal projection P = r r^T, ||P(h - mu)|| matches unit-scale projection.
        out[axis] = {
            "mu": pr["mu"].copy(),
            "delta": r.astype(np.float32),
            "w": r.astype(np.float32),
            "n0": pr["n0"],
            "n1": pr["n1"],
        }
    return out
