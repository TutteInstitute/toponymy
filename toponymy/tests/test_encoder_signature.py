import json
import zlib

import numpy as np
import pytest

from toponymy.encoder_signature import (
    DEFAULT_THRESHOLD,
    PROBE_TEXTS,
    PROBE_VERSION,
    EncoderMismatchError,
    EncoderSignature,
    check_encoder,
    compare_signatures,
    compute_signature,
)


class SeededEncoder:
    """Embeds each text as a random vector seeded by the salt and the text."""

    def __init__(self, salt="", dimension=64, noise=0.0):
        self.salt = salt
        self.dimension = dimension
        self.noise = noise
        self.calls = []

    def encode(self, texts, show_progress_bar=None):
        self.calls.append((list(texts), show_progress_bar))
        vectors = np.array(
            [
                np.random.default_rng(zlib.crc32((self.salt + text).encode())).normal(
                    size=self.dimension
                )
                for text in texts
            ]
        )
        if self.noise:
            vectors += np.random.default_rng(0).normal(
                scale=self.noise, size=vectors.shape
            )
        return vectors


def test_the_same_encoder_matches_itself():
    signature = compute_signature(SeededEncoder())

    comparison = check_encoder(SeededEncoder(), signature)

    assert comparison.compatible
    assert comparison.min_cosine == pytest.approx(1.0)
    assert len(comparison.cosines) == len(PROBE_TEXTS)
    comparison.raise_if_incompatible()


def test_the_default_signature_uses_the_probe_set():
    signature = compute_signature(SeededEncoder(dimension=16))

    assert signature.probes == PROBE_TEXTS
    assert signature.version == PROBE_VERSION
    assert signature.dimension == 16
    assert signature.vectors.dtype == np.float32
    assert not signature.vectors.flags.writeable


def test_a_noisy_copy_of_the_encoder_still_matches():
    signature = compute_signature(SeededEncoder())

    comparison = check_encoder(SeededEncoder(noise=0.1), signature)

    assert 0.9 < comparison.min_cosine < 1.0
    assert comparison.compatible


def test_a_different_encoder_of_the_same_dimension_does_not_match():
    signature = compute_signature(SeededEncoder(salt="a"))

    comparison = check_encoder(SeededEncoder(salt="b"), signature)

    assert not comparison.compatible
    assert comparison.min_cosine < DEFAULT_THRESHOLD
    assert "cosine" in comparison.reason
    with pytest.raises(EncoderMismatchError, match="cosine"):
        comparison.raise_if_incompatible()


def test_a_mismatch_is_a_value_error():
    assert issubclass(EncoderMismatchError, ValueError)


def test_a_different_dimension_is_reported_without_cosines():
    signature = compute_signature(SeededEncoder(dimension=32))

    comparison = check_encoder(SeededEncoder(dimension=64), signature)

    assert not comparison.compatible
    assert comparison.cosines == ()
    assert comparison.min_cosine is None
    assert (comparison.expected_dimension, comparison.actual_dimension) == (32, 64)
    assert "64" in comparison.reason and "32" in comparison.reason


def test_the_threshold_decides_how_much_drift_is_accepted():
    signature = compute_signature(SeededEncoder())
    noisy = SeededEncoder(noise=0.1)

    assert check_encoder(noisy, signature, threshold=0.9).compatible
    assert not check_encoder(noisy, signature, threshold=0.9999).compatible


@pytest.mark.parametrize("threshold", [1.5, -1.0, -2.0])
def test_an_invalid_threshold_is_rejected(threshold):
    signature = compute_signature(SeededEncoder())

    with pytest.raises(ValueError, match="threshold"):
        compare_signatures(signature, signature, threshold=threshold)


def test_check_encoder_embeds_the_saved_probes_not_the_current_ones():
    signature = compute_signature(SeededEncoder(), probes=["alpha", "beta"])
    encoder = SeededEncoder()

    comparison = check_encoder(encoder, signature)

    assert comparison.compatible
    assert signature.version == 0
    assert encoder.calls == [(["alpha", "beta"], False)]


def test_signatures_of_different_probes_cannot_be_compared():
    first = compute_signature(SeededEncoder(), probes=["alpha", "beta"])
    second = compute_signature(SeededEncoder(), probes=["alpha", "gamma"])

    comparison = compare_signatures(first, second)

    assert not comparison.compatible
    assert "probe" in comparison.reason


def test_a_zero_vector_never_matches():
    signature = compute_signature(SeededEncoder())
    zeroed = EncoderSignature(
        signature.version, signature.probes, np.zeros_like(signature.vectors)
    )

    comparison = compare_signatures(signature, zeroed)

    assert not comparison.compatible
    assert comparison.min_cosine == 0.0


def test_a_signature_survives_json():
    signature = compute_signature(SeededEncoder(dimension=24))

    restored = EncoderSignature.from_dict(json.loads(json.dumps(signature.to_dict())))

    assert restored.version == signature.version
    assert restored.probes == signature.probes
    assert np.array_equal(restored.vectors, signature.vectors)
    assert compare_signatures(signature, restored).compatible


def test_a_signature_needs_one_vector_per_probe():
    with pytest.raises(ValueError, match="one vector per probe"):
        EncoderSignature(1, ("a", "b"), np.zeros((3, 4)))
    with pytest.raises(ValueError, match="one vector per probe"):
        EncoderSignature(1, (), np.zeros((0, 4)))


def test_a_signature_needs_finite_vectors():
    with pytest.raises(ValueError, match="finite"):
        EncoderSignature(1, ("a",), np.array([[1.0, np.nan]]))


class BrokenEncoder:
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
def test_an_encoder_with_unusable_output_is_rejected(output, message):
    with pytest.raises(ValueError, match=message):
        compute_signature(BrokenEncoder(output))
