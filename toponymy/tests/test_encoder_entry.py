import json

import numpy as np
import pytest

from toponymy.annotation import AnnotationTree, EntryState, Store
from toponymy.encoder_entry import (
    EncoderEntry,
    extract_encoder_metadata,
)
from toponymy.encoder_signature import EncoderMismatchError, compute_signature
from toponymy.tests.helpers.seeded_encoder import SeededEncoder


@pytest.fixture
def store(valid_cluster_tree):
    return Store(AnnotationTree(valid_cluster_tree))


def test_an_entry_made_with_a_model_is_bound_and_has_a_signature():
    model = SeededEncoder()

    entry = EncoderEntry("name_embedder", model, description="seeded, for tests")

    assert entry.state is EntryState.COMPUTED
    assert entry.value is model
    assert entry.description == "seeded, for tests"
    assert entry.signature.dimension == 64
    assert entry.metadata["class"].endswith("SeededEncoder")


def test_encode_is_passed_through_to_the_model():
    model = SeededEncoder(dimension=8)
    entry = EncoderEntry("name_embedder", model)
    model.calls.clear()

    vectors = entry.encode(["a", "b"], show_progress_bar=False)

    assert vectors.shape == (2, 8)
    assert model.calls == [(["a", "b"], False)]


def test_an_empty_entry_has_no_value_and_cannot_encode():
    entry = EncoderEntry("name_embedder")

    assert entry.state is EntryState.EMPTY
    assert entry.signature is None
    with pytest.raises(KeyError):
        entry.value
    with pytest.raises(RuntimeError, match="no model bound"):
        entry.encode(["a"])


def test_the_first_model_bound_sets_the_signature():
    entry = EncoderEntry("name_embedder")

    comparison = entry.bind(SeededEncoder(dimension=16))

    assert comparison is None
    assert entry.state is EntryState.COMPUTED
    assert entry.signature.dimension == 16


def test_what_is_saved_survives_json_without_the_model():
    entry = EncoderEntry("name_embedder", SeededEncoder(), description="note")

    saved = json.loads(json.dumps(entry.to_dict()))
    restored = EncoderEntry.from_dict(saved)

    assert "model" not in saved
    assert restored.state is EntryState.EMPTY
    assert restored.name == "name_embedder"
    assert restored.description == "note"
    assert restored.metadata == entry.metadata
    assert np.array_equal(restored.signature.vectors, entry.signature.vectors)
    assert restored.signature.probes == entry.signature.probes


def test_a_restored_entry_accepts_a_matching_model():
    restored = EncoderEntry.from_dict(EncoderEntry("e", SeededEncoder()).to_dict())

    comparison = restored.bind(SeededEncoder())

    assert comparison.compatible
    assert restored.state is EntryState.COMPUTED


def test_a_restored_entry_rejects_a_different_model_and_stays_empty():
    restored = EncoderEntry.from_dict(EncoderEntry("e", SeededEncoder("a")).to_dict())

    with pytest.raises(EncoderMismatchError, match="encoder 'e'"):
        restored.bind(SeededEncoder("b"))

    assert restored.state is EntryState.EMPTY


def test_a_restored_entry_rejects_a_model_of_another_dimension():
    restored = EncoderEntry.from_dict(
        EncoderEntry("e", SeededEncoder(dimension=32)).to_dict()
    )

    with pytest.raises(EncoderMismatchError, match="dimensions"):
        restored.bind(SeededEncoder(dimension=64))


def test_warn_binds_a_different_model_and_keeps_the_saved_signature():
    entry = EncoderEntry("e", SeededEncoder("a"))
    saved = entry.signature
    entry.reset()
    other = SeededEncoder("b")

    with pytest.warns(UserWarning, match="encoder 'e'"):
        entry.bind(other, on_mismatch="warn")

    assert entry.value is other
    assert entry.signature is saved


def test_an_unknown_mismatch_policy_is_rejected():
    with pytest.raises(ValueError, match="on_mismatch"):
        EncoderEntry("e").bind(SeededEncoder(), on_mismatch="ignore")


def test_write_checks_the_model_like_bind():
    entry = EncoderEntry("e", SeededEncoder("a"))

    with pytest.raises(EncoderMismatchError):
        entry.write(SeededEncoder("b"))

    assert entry.value.salt == "a"


def test_reset_unbinds_the_model_but_keeps_the_signature():
    entry = EncoderEntry("e", SeededEncoder())

    entry.reset()

    assert entry.state is EntryState.EMPTY
    assert entry.signature is not None
    entry.bind(SeededEncoder())
    assert entry.state is EntryState.COMPUTED


class Described:
    """Looks like an API client: the secrets must not reach the metadata."""

    model = "text-embed-1"
    base_url = "https://user:hunter2@api.example.com/v1?api_key=abc#frag"
    api_key = "sk-secret"
    client = object()

    def encode(self, texts, show_progress_bar=None):
        return np.zeros((len(texts), 4))


def test_metadata_keeps_the_model_name_and_drops_credentials():
    metadata = extract_encoder_metadata(Described())

    assert metadata["model_name"] == "text-embed-1"
    assert metadata["url"] == "https://api.example.com/v1"
    assert set(metadata) == {"class", "model_name", "url"}
    text = json.dumps(metadata)
    assert "hunter2" not in text and "sk-secret" not in text and "api_key" not in text


@pytest.mark.parametrize(
    "host, expected",
    [
        ("user:pw@localhost:11434", "localhost:11434"),
        ("localhost:11434", "localhost:11434"),
        ("http://localhost:11434/api", "http://localhost:11434/api"),
    ],
)
def test_metadata_urls_without_a_scheme_are_cleaned_too(host, expected):
    class Local:
        pass

    model = Local()
    model.host = host

    assert extract_encoder_metadata(model)["url"] == expected


def test_metadata_finds_the_name_sentence_transformers_keeps():
    class Card:
        base_model = "sentence-transformers/all-MiniLM-L6-v2"

    class SentenceTransformerLike:
        model_card_data = Card()

    metadata = extract_encoder_metadata(SentenceTransformerLike())

    assert metadata["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_metadata_survives_attributes_that_raise():
    class Awkward:
        @property
        def model(self):
            raise RuntimeError("not loaded")

    assert extract_encoder_metadata(Awkward()) == {
        "class": f"{Awkward.__module__}.{Awkward.__qualname__}"
    }


def test_add_encoder_adds_a_bound_entry(store):
    model = SeededEncoder()

    entry = store.add_encoder("name_embedder", model, "for naming")

    assert store["name_embedder"] is entry
    assert store.name_embedder.value is model
    assert entry.description == "for naming"
    assert entry.state is EntryState.COMPUTED


def test_add_encoder_does_not_replace_a_name_that_is_taken(store):
    store.add_encoder("name_embedder", SeededEncoder())
    other = SeededEncoder("b")

    with pytest.raises(ValueError, match="already in the store"):
        store.add_encoder("name_embedder", other)

    assert other.calls == []


def test_add_encoder_can_replace_when_asked(store):
    store.add_encoder("name_embedder", SeededEncoder("a"))

    entry = store.add_encoder("name_embedder", SeededEncoder("b"), replace=True)

    assert store.name_embedder is entry
    assert entry.value.salt == "b"


def test_add_encoder_binds_a_model_to_a_restored_entry(store):
    saved = EncoderEntry(
        "name_embedder", SeededEncoder(), description="saved"
    ).to_dict()
    store.add(EncoderEntry.from_dict(saved))

    entry = store.add_encoder("name_embedder", SeededEncoder())

    assert store["name_embedder"] is entry
    assert entry.state is EntryState.COMPUTED
    assert entry.description == "saved"


def test_add_encoder_checks_a_restored_entry_and_leaves_it_empty_on_mismatch(store):
    saved = EncoderEntry("name_embedder", SeededEncoder("a")).to_dict()
    store.add(EncoderEntry.from_dict(saved))

    with pytest.raises(EncoderMismatchError):
        store.add_encoder("name_embedder", SeededEncoder("b"))

    assert store.name_embedder.state is EntryState.EMPTY


def test_add_encoder_passes_the_threshold_and_policy_to_a_restored_entry(store):
    saved = EncoderEntry("name_embedder", SeededEncoder()).to_dict()
    store.add(EncoderEntry.from_dict(saved))
    noisy = SeededEncoder(noise=0.1)

    with pytest.raises(EncoderMismatchError):
        store.add_encoder("name_embedder", noisy, threshold=0.9999)
    with pytest.warns(UserWarning):
        entry = store.add_encoder(
            "name_embedder", noisy, threshold=0.9999, on_mismatch="warn"
        )

    assert entry.state is EntryState.COMPUTED


def test_add_encoder_keeps_the_signature_of_the_bound_model(store):
    model = SeededEncoder(dimension=24)

    entry = store.add_encoder("name_embedder", model)

    expected = compute_signature(SeededEncoder(dimension=24))
    assert np.array_equal(entry.signature.vectors, expected.vectors)
