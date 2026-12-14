import json

import numpy as np
import pytest

from toponymy.embedder_signature import (
    DEFAULT_THRESHOLD,
    PROBE_TEXTS,
    PROBE_VERSION,
    EmbedderMismatchError,
    EmbedderSignature,
    check_embedder,
    compare_signatures,
    compute_signature,
)
from toponymy.tests.helpers.seeded_embedder import SeededEmbedder


def test_the_same_embedder_matches_itself():
    signature = compute_signature(SeededEmbedder())

    comparison = check_embedder(SeededEmbedder(), signature)

    assert comparison.compatible
    assert comparison.min_cosine == pytest.approx(1.0)
    assert len(comparison.cosines) == len(PROBE_TEXTS)
    comparison.raise_if_incompatible()


def test_the_default_signature_uses_the_probe_set():
    signature = compute_signature(SeededEmbedder(dimension=16))

    assert signature.probes == PROBE_TEXTS
    assert signature.version == PROBE_VERSION
    assert signature.dimension == 16
    assert signature.vectors.dtype == np.float32
    assert not signature.vectors.flags.writeable


def test_a_noisy_copy_of_the_embedder_still_matches():
    signature = compute_signature(SeededEmbedder())

    comparison = check_embedder(SeededEmbedder(noise=0.1), signature)

    assert 0.9 < comparison.min_cosine < 1.0
    assert comparison.compatible


def test_a_different_embedder_of_the_same_dimension_does_not_match():
    signature = compute_signature(SeededEmbedder(salt="a"))

    comparison = check_embedder(SeededEmbedder(salt="b"), signature)

    assert not comparison.compatible
    assert comparison.min_cosine < DEFAULT_THRESHOLD
    assert "cosine" in comparison.reason
    with pytest.raises(EmbedderMismatchError, match="cosine"):
        comparison.raise_if_incompatible()


def test_a_mismatch_is_a_value_error():
    assert issubclass(EmbedderMismatchError, ValueError)


def test_a_different_dimension_is_reported_without_cosines():
    signature = compute_signature(SeededEmbedder(dimension=32))

    comparison = check_embedder(SeededEmbedder(dimension=64), signature)

    assert not comparison.compatible
    assert comparison.cosines == ()
    assert comparison.min_cosine is None
    assert (comparison.expected_dimension, comparison.actual_dimension) == (32, 64)
    assert "64" in comparison.reason and "32" in comparison.reason


def test_the_threshold_decides_how_much_drift_is_accepted():
    signature = compute_signature(SeededEmbedder())
    noisy = SeededEmbedder(noise=0.1)

    assert check_embedder(noisy, signature, threshold=0.9).compatible
    assert not check_embedder(noisy, signature, threshold=0.9999).compatible


@pytest.mark.parametrize("threshold", [1.5, -1.0, -2.0])
def test_an_invalid_threshold_is_rejected(threshold):
    signature = compute_signature(SeededEmbedder())

    with pytest.raises(ValueError, match="threshold"):
        compare_signatures(signature, signature, threshold=threshold)


def test_check_embedder_embeds_the_saved_probes_not_the_current_ones():
    signature = compute_signature(SeededEmbedder(), probes=["alpha", "beta"])
    embedder = SeededEmbedder()

    comparison = check_embedder(embedder, signature)

    assert comparison.compatible
    assert signature.version == 0
    assert embedder.calls == [(["alpha", "beta"], False)]


def test_signatures_of_different_probes_cannot_be_compared():
    first = compute_signature(SeededEmbedder(), probes=["alpha", "beta"])
    second = compute_signature(SeededEmbedder(), probes=["alpha", "gamma"])

    comparison = compare_signatures(first, second)

    assert not comparison.compatible
    assert "probe" in comparison.reason


def test_a_zero_vector_never_matches():
    signature = compute_signature(SeededEmbedder())
    zeroed = EmbedderSignature(
        signature.version, signature.probes, np.zeros_like(signature.vectors)
    )

    comparison = compare_signatures(signature, zeroed)

    assert not comparison.compatible
    assert comparison.min_cosine == 0.0


def test_a_signature_survives_json():
    signature = compute_signature(SeededEmbedder(dimension=24))

    restored = EmbedderSignature.from_dict(json.loads(json.dumps(signature.to_dict())))

    assert restored.version == signature.version
    assert restored.probes == signature.probes
    assert np.array_equal(restored.vectors, signature.vectors)
    assert compare_signatures(signature, restored).compatible


def test_a_signature_needs_one_vector_per_probe():
    with pytest.raises(ValueError, match="one vector per probe"):
        EmbedderSignature(1, ("a", "b"), np.zeros((3, 4)))
    with pytest.raises(ValueError, match="one vector per probe"):
        EmbedderSignature(1, (), np.zeros((0, 4)))


def test_a_signature_needs_finite_vectors():
    with pytest.raises(ValueError, match="finite"):
        EmbedderSignature(1, ("a",), np.array([[1.0, np.nan]]))


class BrokenEmbedder:
    def __init__(self, output):
        self.output = output

    def encode(self, texts, show_progress_bar=None):
        return self.output


@pytest.mark.parametrize(
    "output, message",
    [
        (np.zeros(len(PROBE_TEXTS)), "expected one row per text"),
        (np.zeros((len(PROBE_TEXTS) - 1, 4)), "expected one row per text"),
        (np.full((len(PROBE_TEXTS), 4), np.nan), "not finite"),
    ],
)
def test_an_embedder_with_unusable_output_is_rejected(output, message):
    with pytest.raises(ValueError, match=message):
        compute_signature(BrokenEmbedder(output))
