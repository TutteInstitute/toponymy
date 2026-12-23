import json
from types import SimpleNamespace

import numpy as np
import pytest

from toponymy import embedder_recipe, store_io
from toponymy.annotation import (
    Annotation,
    AnnotationTree,
    CorpusEntry,
    EntryState,
    IndexedAnnotation,
    NodeId,
    Store,
)
from toponymy.embedder_entry import EmbedderEntry
from toponymy.embedder_recipe import EmbedderRecipe
from toponymy.embedder_signature import EmbedderMismatchError
from toponymy.store_io import (
    ARRAYS_FILE,
    STORE_FILE,
    StoreCodecError,
    StoreFormatError,
    load_store,
    save_store,
)
from toponymy.tests.helpers.seeded_embedder import SeededEmbedder

TREE = {(1, 0): [(0, 0), (0, 1)], (1, 1): [(0, 2)], (2, 0): [(1, 0), (1, 1)]}


class RecipeEmbedder(SeededEmbedder):
    def get_recipe(self):
        return EmbedderRecipe(
            "seeded", {"salt": self.salt, "dimension": self.dimension}
        )


@pytest.fixture
def seeded_kind(monkeypatch):
    monkeypatch.setitem(embedder_recipe._REGISTRY, "seeded", RecipeEmbedder)


@pytest.fixture
def tree():
    return AnnotationTree(TREE)


@pytest.fixture
def fitted_store():
    """A store the way a fit leaves it: results, indices, data and an embedder."""
    clusterer = SimpleNamespace(
        cluster_tree_=TREE,
        cluster_layers_=[
            SimpleNamespace(cluster_labels=np.array([0, 0, 1, 1, 2, 2])),
            SimpleNamespace(cluster_labels=np.array([0, 0, 0, 0, 1, 1])),
        ],
    )
    objects = [f"text {i}" for i in range(6)]
    vectors = np.arange(24, dtype=np.float32).reshape(6, 4)
    store = Store.from_clusterer(clusterer, objects, vectors)
    names = Annotation("topic_names", store.tree)
    keyphrases = Annotation("keyphrases", store.tree)
    embeddings = Annotation("topic_name_embeddings", store.tree)
    for node in store.tree.nodes:
        names[node] = f"Topic {node.layer}-{node.cluster}"
        keyphrases[node] = [f"phrase {node.cluster}", "shared"]
        embeddings[node] = np.full(4, node.cluster, dtype=np.float32)
    for annotation in (names, keyphrases, embeddings):
        store.add(annotation)
    return store


def test_the_tree_root_is_public(tree):
    assert tree.root == NodeId(2, 0)


def test_a_saved_store_loads_with_the_same_tree_and_values(fitted_store, tmp_path):
    result = save_store(fitted_store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")

    assert loaded.tree == fitted_store.tree
    assert loaded.tree.root == fitted_store.tree.root
    assert set(result.saved) == set(loaded)
    for name in result.saved:
        for node in fitted_store.tree.nodes:
            before, after = fitted_store[name][node], loaded[name][node]
            if isinstance(before, np.ndarray):
                assert after.dtype == before.dtype
                np.testing.assert_array_equal(after, before)
            else:
                assert after == before


def test_arrays_of_different_shapes_and_numpy_scalars_round_trip(tree, tmp_path):
    store = Store(tree)
    ragged = Annotation("ragged", tree)
    members = Annotation("members", tree)
    for node in tree.nodes:
        ragged[node] = np.arange(node.cluster + 1)
        members[node] = [np.int64(node.cluster), np.float32(0.5)]
    store.add(ragged)
    store.add(members)

    save_store(store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")

    for node in tree.nodes:
        np.testing.assert_array_equal(loaded.ragged[node], store.ragged[node])
        assert loaded.members[node] == [node.cluster, 0.5]


def test_empty_and_failed_nodes_keep_their_state(tree, tmp_path):
    store = Store(tree)
    annotation = Annotation("names", tree)
    annotation[NodeId(0, 0)] = "kept"
    annotation.fail(NodeId(0, 1))
    store.add(annotation)

    save_store(store, tmp_path / "saved")
    states = load_store(tmp_path / "saved").names.states

    assert states[NodeId(0, 0)] is EntryState.COMPUTED
    assert states[NodeId(0, 1)] is EntryState.FAILED
    assert states[NodeId(0, 2)] is EntryState.EMPTY


def test_a_tuple_comes_back_as_a_list(tree, tmp_path):
    store = Store(tree)
    annotation = Annotation("pairs", tree)
    annotation[NodeId(0, 0)] = ("a", 1)
    store.add(annotation)

    save_store(store, tmp_path / "saved")

    assert load_store(tmp_path / "saved").pairs[NodeId(0, 0)] == ["a", 1]


def test_data_is_left_out_and_reported(fitted_store, tmp_path):
    fitted_store.add(CorpusEntry("aligned_texts", ["a", "b"]))

    result = save_store(fitted_store, tmp_path / "saved")

    assert isinstance(fitted_store["cluster_objects"], IndexedAnnotation)
    assert {"cluster_objects", "cluster_object_vectors", "objects"} <= set(
        result.skipped
    )
    assert "aligned_texts" in result.skipped
    assert not set(result.skipped) & set(load_store(tmp_path / "saved"))


def test_a_json_corpus_entry_is_saved_when_named(fitted_store, tmp_path):
    fitted_store.add(CorpusEntry("keyphrase_list", ["a", "b"]))
    failed = CorpusEntry("failed_entry")
    failed.fail("no data")
    fitted_store.add(failed)

    save_store(
        fitted_store, tmp_path / "saved", corpus=["keyphrase_list", "failed_entry"]
    )
    loaded = load_store(tmp_path / "saved")

    assert loaded.keyphrase_list.value == ["a", "b"]
    assert loaded.failed_entry.state is EntryState.FAILED
    assert loaded.failed_entry.failure_reason == "no data"


def test_exclude_leaves_entries_out_and_unknown_names_are_an_error(
    fitted_store, tmp_path
):
    result = save_store(fitted_store, tmp_path / "saved", exclude=["keyphrases"])

    assert "keyphrases" not in result.saved
    assert "keyphrases" not in load_store(tmp_path / "saved")
    with pytest.raises(ValueError, match="exclude.*typo"):
        save_store(fitted_store, tmp_path / "other", exclude=["typo"])
    with pytest.raises(ValueError, match="corpus.*typo"):
        save_store(fitted_store, tmp_path / "other", corpus=["typo"])
    assert not (tmp_path / "other").exists()


def test_an_unsavable_value_raises_by_name_and_writes_nothing(tree, tmp_path):
    store = Store(tree)
    annotation = Annotation("odd", tree)
    annotation[NodeId(0, 0)] = {"a", "set"}
    store.add(annotation)

    with pytest.raises(StoreCodecError, match="'odd'.*set.*exclude"):
        save_store(store, tmp_path / "saved")
    assert not (tmp_path / "saved").exists()
    assert not list(tmp_path.iterdir())


def test_arrays_of_python_objects_are_refused_not_pickled(tree, tmp_path):
    store = Store(tree)
    annotation = Annotation("objects", tree)
    annotation[NodeId(0, 0)] = np.array(["a", None], dtype=object)
    store.add(annotation)

    with pytest.raises(StoreCodecError, match="'objects'.*pickle"):
        save_store(store, tmp_path / "saved")


def test_the_arrays_file_needs_no_pickle(fitted_store, tmp_path):
    save_store(fitted_store, tmp_path / "saved")

    with np.load(tmp_path / "saved" / ARRAYS_FILE, allow_pickle=False) as arrays:
        assert arrays.files


def test_an_embedder_entry_is_saved_without_its_model_and_rebuilt(
    fitted_store, tmp_path, seeded_kind
):
    fitted_store.add_embedder("embedder", RecipeEmbedder(salt="a"))

    save_store(fitted_store, tmp_path / "saved")
    document = json.loads((tmp_path / "saved" / STORE_FILE).read_text())
    loaded = load_store(tmp_path / "saved")

    record = next(e for e in document["entries"] if e["kind"] == "embedder")
    assert set(record) == {
        "kind",
        "name",
        "description",
        "metadata",
        "recipe",
        "signature",
    }
    entry = loaded.embedder
    assert isinstance(entry, EmbedderEntry)
    assert entry.state is EntryState.EMPTY
    assert entry.recipe == EmbedderRecipe("seeded", {"salt": "a", "dimension": 64})
    assert entry.rebuild().compatible
    assert entry.value.salt == "a"


def test_a_loaded_embedder_refuses_a_different_model(
    fitted_store, tmp_path, seeded_kind
):
    fitted_store.add_embedder("embedder", RecipeEmbedder(salt="a"))
    save_store(fitted_store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")

    with pytest.raises(EmbedderMismatchError):
        loaded.add_embedder("embedder", RecipeEmbedder(salt="b"))
    assert loaded.embedder.state is EntryState.EMPTY
    assert loaded.add_embedder("embedder", RecipeEmbedder(salt="a")).value is not None


def test_an_existing_directory_is_not_replaced_without_overwrite(
    fitted_store, tmp_path
):
    save_store(fitted_store, tmp_path / "saved")

    with pytest.raises(FileExistsError, match="overwrite"):
        save_store(fitted_store, tmp_path / "saved")


def test_overwrite_replaces_a_saved_store_and_leaves_no_leftovers(
    fitted_store, tmp_path
):
    save_store(fitted_store, tmp_path / "saved")
    fitted_store.topic_names[NodeId(0, 0)] = "Changed"

    save_store(fitted_store, tmp_path / "saved", overwrite=True)

    assert load_store(tmp_path / "saved").topic_names[NodeId(0, 0)] == "Changed"
    assert [p.name for p in tmp_path.iterdir()] == ["saved"]


def test_overwrite_never_replaces_a_directory_that_is_not_a_saved_store(
    fitted_store, tmp_path
):
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep me")

    with pytest.raises(FileExistsError, match="not replaced"):
        save_store(fitted_store, folder, overwrite=True)
    assert (folder / "notes.txt").read_text() == "keep me"


def test_a_failed_write_keeps_the_old_store_and_leaves_no_leftovers(
    fitted_store, tmp_path, monkeypatch
):
    save_store(fitted_store, tmp_path / "saved")
    before = (tmp_path / "saved" / STORE_FILE).read_text()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store_io.np, "savez_compressed", fail)
    with pytest.raises(OSError, match="disk full"):
        save_store(fitted_store, tmp_path / "saved", overwrite=True)

    assert (tmp_path / "saved" / STORE_FILE).read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["saved"]


def test_loading_something_that_is_not_a_store_says_so(tmp_path):
    with pytest.raises(StoreFormatError, match="readable store"):
        load_store(tmp_path)


def test_a_newer_format_version_is_refused(fitted_store, tmp_path):
    save_store(fitted_store, tmp_path / "saved")
    path = tmp_path / "saved" / STORE_FILE
    document = json.loads(path.read_text())
    document["version"] = 99
    path.write_text(json.dumps(document))

    with pytest.raises(StoreFormatError, match="version 99"):
        load_store(tmp_path / "saved")


def test_an_unknown_entry_kind_and_a_missing_arrays_file_are_refused(
    fitted_store, tmp_path
):
    save_store(fitted_store, tmp_path / "saved")
    path = tmp_path / "saved" / STORE_FILE
    document = json.loads(path.read_text())
    document["entries"].append({"kind": "mystery", "name": "x"})
    path.write_text(json.dumps(document))

    with pytest.raises(StoreFormatError, match="mystery"):
        load_store(tmp_path / "saved")

    (tmp_path / "saved" / ARRAYS_FILE).unlink()
    with pytest.raises(StoreFormatError, match=ARRAYS_FILE):
        load_store(tmp_path / "saved")
