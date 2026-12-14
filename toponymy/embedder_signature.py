"""Signatures that check whether two embedders embed text into the same space.

A signature is a small set of fixed probe texts and the vectors an embedder gave
them. Saving a signature with a model lets a later session tell whether the
embedder it was handed is the one that made the saved vectors, whatever kind of
object that embedder is, as long as it has ``encode``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np

# Bump when PROBE_TEXTS changes. A saved signature carries its own probes, so old
# signatures stay checkable.
PROBE_VERSION = 1

# Short and long text, other languages, and the numbered names the pipeline
# embeds. Avoid empty text, which some embedding services reject.
PROBE_TEXTS: Tuple[str, ...] = (
    "cat",
    "Topic 12",
    "A collection of short documents about machine learning and statistics.",
    "The quick brown fox jumps over the lazy dog, and then the dog wakes up.",
    "Le chat dort sur le canapé pendant que la pluie tombe dehors.",
    "きつねうどんを食べているたぬきを、キツネが森の奥からじっと見ていた。",
    "def add(a, b):\n    return a + b",
    "2021-03-14: revenue grew 7.5% to $1,234,567 (see Table 3).",
)

# Measured on all-MiniLM-L6-v2: a reload, bfloat16 and float16 copies agree to
# 0.9999 or better, an aggressively int8 quantised copy to about 0.85, while other
# models of the same dimension fall to 0.38 or below. This sits between the two.
DEFAULT_THRESHOLD = 0.9


class EmbedderMismatchError(ValueError):
    """The embedder does not embed text into the space of a saved signature."""


@dataclass(frozen=True, eq=False)
class EmbedderSignature:
    """The probe texts and the vectors an embedder gave them.

    Parameters
    ----------
    version : int
        The version of the probe set.
    probes : tuple of str
        The probe texts, in order.
    vectors : np.ndarray
        One row per probe. Stored read-only as float32.
    """

    version: int
    probes: Tuple[str, ...]
    vectors: np.ndarray

    def __post_init__(self):
        probes = tuple(str(p) for p in self.probes)
        vectors = np.array(self.vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(probes) or len(probes) == 0:
            raise ValueError(
                f"a signature needs one vector per probe, got {len(probes)} probes "
                f"and vectors of shape {vectors.shape}"
            )
        if not np.all(np.isfinite(vectors)):
            raise ValueError("signature vectors must be finite")
        vectors.setflags(write=False)
        object.__setattr__(self, "probes", probes)
        object.__setattr__(self, "vectors", vectors)

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1])

    def to_dict(self) -> Dict[str, Any]:
        """A JSON-serialisable form of the signature."""
        return {
            "version": self.version,
            "probes": list(self.probes),
            "vectors": self.vectors.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbedderSignature":
        return cls(
            version=int(data["version"]),
            probes=tuple(data["probes"]),
            vectors=np.asarray(data["vectors"], dtype=np.float32),
        )


@dataclass(frozen=True)
class SignatureComparison:
    """The outcome of comparing two signatures.

    Attributes
    ----------
    compatible : bool
        Whether the embedders embed into the same space.
    reason : str
        Why not, or a short summary if compatible.
    expected_dimension, actual_dimension : int
        The vector dimensions of the two signatures.
    cosines : tuple of float
        The cosine similarity of each probe's vectors, empty if the signatures
        could not be compared.
    threshold : float
        The smallest cosine counted as the same space.
    """

    compatible: bool
    reason: str
    expected_dimension: int
    actual_dimension: int
    cosines: Tuple[float, ...]
    threshold: float

    @property
    def min_cosine(self):
        return min(self.cosines) if self.cosines else None

    def raise_if_incompatible(self) -> None:
        if not self.compatible:
            raise EmbedderMismatchError(self.reason)


def _embed(embedder, probes: Sequence[str]) -> np.ndarray:
    vectors = np.asarray(embedder.encode(list(probes), show_progress_bar=False))
    if vectors.ndim != 2 or vectors.shape[0] != len(probes):
        raise ValueError(
            f"the embedder returned vectors of shape {vectors.shape} for "
            f"{len(probes)} texts, expected one row per text"
        )
    if not np.all(np.isfinite(vectors)):
        raise ValueError("the embedder returned vectors that are not finite")
    return vectors


def compute_signature(
    embedder, probes: Sequence[str] = PROBE_TEXTS
) -> EmbedderSignature:
    """Embed the probe texts with an embedder.

    Parameters
    ----------
    embedder : TextEmbedderProtocol
        Anything with ``encode(texts, show_progress_bar)`` that returns one vector
        per text.
    probes : sequence of str, optional
        The probe texts, by default ``PROBE_TEXTS``.

    Returns
    -------
    EmbedderSignature
        Its version is ``PROBE_VERSION`` for the default probes and 0 for any others.
    """
    probes = tuple(probes)
    version = PROBE_VERSION if probes == PROBE_TEXTS else 0
    return EmbedderSignature(version, probes, _embed(embedder, probes))


def _row_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    dots = np.einsum("ij,ij->i", a, b)
    # A zero vector is not similar to anything
    return np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 0)


def compare_signatures(
    expected: EmbedderSignature,
    actual: EmbedderSignature,
    threshold: float = DEFAULT_THRESHOLD,
) -> SignatureComparison:
    """Compare a saved signature with another made from the same probes.

    The dimension is compared first, then the cosine similarity of each probe's
    vectors. Vectors are compared directly, not through their similarity matrices,
    because vectors saved with a model are only comparable with new ones if the
    space is the same.

    Parameters
    ----------
    expected : EmbedderSignature
        The saved signature.
    actual : EmbedderSignature
        The signature of the embedder being checked.
    threshold : float, optional
        The smallest cosine counted as the same space, by default 0.9.
    """
    if not -1.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (-1, 1], got {threshold}")

    def outcome(compatible, reason, cosines=()):
        return SignatureComparison(
            compatible,
            reason,
            expected.dimension,
            actual.dimension,
            tuple(float(c) for c in cosines),
            threshold,
        )

    if expected.probes != actual.probes:
        return outcome(False, "the signatures were made from different probe texts")
    if expected.dimension != actual.dimension:
        return outcome(
            False,
            f"the embedder embeds into {actual.dimension} dimensions, but the saved "
            f"vectors have {expected.dimension}",
        )
    cosines = _row_cosines(expected.vectors, actual.vectors)
    worst = int(np.argmin(cosines))
    if cosines[worst] < threshold:
        return outcome(
            False,
            f"the embedder does not match the saved one: the cosine similarity of "
            f"{expected.probes[worst]!r} is {cosines[worst]:.3f}, below {threshold}",
            cosines,
        )
    return outcome(
        True,
        f"the embedder matches, with a minimum cosine of {cosines.min():.4f}",
        cosines,
    )


def check_embedder(
    embedder, expected: EmbedderSignature, threshold: float = DEFAULT_THRESHOLD
) -> SignatureComparison:
    """Embed a saved signature's probes with an embedder and compare the results.

    Parameters
    ----------
    embedder : TextEmbedderProtocol
        The embedder to check.
    expected : EmbedderSignature
        The saved signature.
    threshold : float, optional
        The smallest cosine counted as the same space, by default 0.9.

    Returns
    -------
    SignatureComparison
        Call ``raise_if_incompatible`` to turn a mismatch into an error.
    """
    return compare_signatures(
        expected, compute_signature(embedder, expected.probes), threshold
    )
