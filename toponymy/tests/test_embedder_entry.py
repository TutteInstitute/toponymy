import json

import numpy as np
import pytest

from toponymy.annotation import AnnotationTree, EntryState, Store
from toponymy.embedder_entry import (
    EmbedderEntry,
    extract_embedder_metadata,
)
from toponymy.embedder_signature import EmbedderMismatchError, compute_signature
from toponymy.tests.helpers.seeded_embedder import SeededEmbedder


@pytest.fixture
def store(valid_cluster_tree):
    return Store(AnnotationTree(valid_cluster_tree))


def test_an_entry_made_with_a_model_is_bound_and_has_a_signature():
    model = SeededEmbedder()

    entry = EmbedderEntry("name_embedder", model, description="seeded, for tests")

    assert entry.state is EntryState.COMPUTED
    assert entry.value is model
    assert entry.description == "seeded, for tests"
    assert entry.signature.dimension == 64
    assert entry.metadata["class"].endswith("SeededEmbedder")


def test_encode_is_passed_through_to_the_model():
    model = SeededEmbedder(dimension=8)
    entry = EmbedderEntry("name_embedder", model)
    model.calls.clear()

    vectors = entry.encode(["a", "b"], show_progress_bar=False)

    assert vectors.shape == (2, 8)
    assert model.calls == [(["a", "b"], False)]


def test_an_empty_entry_has_no_value_and_cannot_encode():
    entry = EmbedderEntry("name_embedder")

    assert entry.state is EntryState.EMPTY
    assert entry.signature is None
    with pytest.raises(KeyError):
        entry.value
    with pytest.raises(RuntimeError, match="no model bound"):
        entry.encode(["a"])


def test_the_first_model_bound_sets_the_signature():
    entry = EmbedderEntry("name_embedder")

    comparison = entry.bind(SeededEmbedder(dimension=16))

    assert comparison is None
    assert entry.state is EntryState.COMPUTED
    assert entry.signature.dimension == 16


def test_what_is_saved_survives_json_without_the_model():
    entry = EmbedderEntry("name_embedder", SeededEmbedder(), description="note")

    saved = json.loads(json.dumps(entry.to_dict()))
    restored = EmbedderEntry.from_dict(saved)

    assert "model" not in saved
    assert restored.state is EntryState.EMPTY
    assert restored.name == "name_embedder"
    assert restored.description == "note"
    assert restored.metadata == entry.metadata
    assert np.array_equal(restored.signature.vectors, entry.signature.vectors)
    assert restored.signature.probes == entry.signature.probes


def test_a_restored_entry_accepts_a_matching_model():
    restored = EmbedderEntry.from_dict(EmbedderEntry("e", SeededEmbedder()).to_dict())

    comparison = restored.bind(SeededEmbedder())

    assert comparison.compatible
    assert restored.state is EntryState.COMPUTED


def test_a_restored_entry_rejects_a_different_model_and_stays_empty():
    restored = EmbedderEntry.from_dict(
        EmbedderEntry("e", SeededEmbedder("a")).to_dict()
    )

    with pytest.raises(EmbedderMismatchError, match="embedder 'e'"):
        restored.bind(SeededEmbedder("b"))

    assert restored.state is EntryState.EMPTY


def test_a_restored_entry_rejects_a_model_of_another_dimension():
    restored = EmbedderEntry.from_dict(
        EmbedderEntry("e", SeededEmbedder(dimension=32)).to_dict()
    )

    with pytest.raises(EmbedderMismatchError, match="dimensions"):
        restored.bind(SeededEmbedder(dimension=64))


def test_warn_binds_a_different_model_and_keeps_the_saved_signature():
    entry = EmbedderEntry("e", SeededEmbedder("a"))
    saved = entry.signature
    entry.reset()
    other = SeededEmbedder("b")

    with pytest.warns(UserWarning, match="embedder 'e'"):
        entry.bind(other, on_mismatch="warn")

    assert entry.value is other
    assert entry.signature is saved


def test_an_unknown_mismatch_policy_is_rejected():
    with pytest.raises(ValueError, match="on_mismatch"):
        EmbedderEntry("e").bind(SeededEmbedder(), on_mismatch="ignore")


def test_write_checks_the_model_like_bind():
    entry = EmbedderEntry("e", SeededEmbedder("a"))

    with pytest.raises(EmbedderMismatchError):
        entry.write(SeededEmbedder("b"))

    assert entry.value.salt == "a"


def test_reset_unbinds_the_model_but_keeps_the_signature():
    entry = EmbedderEntry("e", SeededEmbedder())

    entry.reset()

    assert entry.state is EntryState.EMPTY
    assert entry.signature is not None
    entry.bind(SeededEmbedder())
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
    metadata = extract_embedder_metadata(Described())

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

    assert extract_embedder_metadata(model)["url"] == expected


def test_metadata_finds_the_name_sentence_transformers_keeps():
    class Card:
        base_model = "sentence-transformers/all-MiniLM-L6-v2"

    class SentenceTransformerLike:
        model_card_data = Card()

    metadata = extract_embedder_metadata(SentenceTransformerLike())

    assert metadata["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_metadata_survives_attributes_that_raise():
    class Awkward:
        @property
        def model(self):
            raise RuntimeError("not loaded")

    assert extract_embedder_metadata(Awkward()) == {
        "class": f"{Awkward.__module__}.{Awkward.__qualname__}"
    }


def test_add_embedder_adds_a_bound_entry(store):
    model = SeededEmbedder()

    entry = store.add_embedder("name_embedder", model, "for naming")

    assert store["name_embedder"] is entry
    assert store.name_embedder.value is model
    assert entry.description == "for naming"
    assert entry.state is EntryState.COMPUTED


def test_add_embedder_does_not_replace_a_name_that_is_taken(store):
    store.add_embedder("name_embedder", SeededEmbedder())
    other = SeededEmbedder("b")

    with pytest.raises(ValueError, match="already in the store"):
        store.add_embedder("name_embedder", other)

    assert other.calls == []


def test_add_embedder_can_replace_when_asked(store):
    store.add_embedder("name_embedder", SeededEmbedder("a"))

    entry = store.add_embedder("name_embedder", SeededEmbedder("b"), replace=True)

    assert store.name_embedder is entry
    assert entry.value.salt == "b"


def test_add_embedder_binds_a_model_to_a_restored_entry(store):
    saved = EmbedderEntry(
        "name_embedder", SeededEmbedder(), description="saved"
    ).to_dict()
    store.add(EmbedderEntry.from_dict(saved))

    entry = store.add_embedder("name_embedder", SeededEmbedder())

    assert store["name_embedder"] is entry
    assert entry.state is EntryState.COMPUTED
    assert entry.description == "saved"


def test_add_embedder_checks_a_restored_entry_and_leaves_it_empty_on_mismatch(store):
    saved = EmbedderEntry("name_embedder", SeededEmbedder("a")).to_dict()
    store.add(EmbedderEntry.from_dict(saved))

    with pytest.raises(EmbedderMismatchError):
        store.add_embedder("name_embedder", SeededEmbedder("b"))

    assert store.name_embedder.state is EntryState.EMPTY


def test_add_embedder_passes_the_threshold_and_policy_to_a_restored_entry(store):
    saved = EmbedderEntry("name_embedder", SeededEmbedder()).to_dict()
    store.add(EmbedderEntry.from_dict(saved))
    noisy = SeededEmbedder(noise=0.1)

    with pytest.raises(EmbedderMismatchError):
        store.add_embedder("name_embedder", noisy, threshold=0.9999)
    with pytest.warns(UserWarning):
        entry = store.add_embedder(
            "name_embedder", noisy, threshold=0.9999, on_mismatch="warn"
        )

    assert entry.state is EntryState.COMPUTED


def test_add_embedder_keeps_the_signature_of_the_bound_model(store):
    model = SeededEmbedder(dimension=24)

    entry = store.add_embedder("name_embedder", model)

    expected = compute_signature(SeededEmbedder(dimension=24))
    assert np.array_equal(entry.signature.vectors, expected.vectors)
