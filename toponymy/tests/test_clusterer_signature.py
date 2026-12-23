import json
import warnings

import numpy as np
import pytest

from toponymy import clusterer_recipe
from toponymy.annotation import Annotation, AnnotationTree, EntryState, NodeId, Store
from toponymy.clusterer_entry import ClustererEntry, ClustererMismatchError
from toponymy.clusterer_recipe import (
    ClustererRecipe,
    ClustererRecipeError,
    build_clusterer,
    recipe_for,
    register_clusterer_kind,
    registered_clusterer_kinds,
)
from toponymy.clusterers import KMeansClusterer, PLSCANClusterer
from toponymy.store_io import STORE_FILE, StoreFormatError, load_store, save_store
from toponymy.tree_fingerprint import (
    TreeFingerprint,
    compare_fingerprints,
    tree_fingerprint,
)

TREE = {(1, 0): [(0, 0), (0, 1)], (1, 1): [(0, 2)], (2, 0): [(1, 0), (1, 1)]}
MEMBERS = {
    NodeId(0, 0): [0, 1],
    NodeId(0, 1): [2, 3],
    NodeId(0, 2): [4, 5],
    NodeId(1, 0): [0, 1, 2, 3],
    NodeId(1, 1): [4, 5],
}


@pytest.fixture
def tree():
    return AnnotationTree(TREE)


@pytest.fixture(scope="module")
def vectors():
    return np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32)


def fitted_kmeans(vectors, **params):
    clusterer = KMeansClusterer(
        min_clusters=2, base_n_clusters=8, random_state=0, **params
    )
    clusterer.fit_predict(vectors)
    return clusterer


@pytest.fixture
def kmeans(vectors):
    return fitted_kmeans(vectors)


@pytest.fixture
def kmeans_store(kmeans, vectors):
    return Store.from_clusterer(kmeans, [f"text {i}" for i in range(60)], vectors)


# --- the tree fingerprint


def test_the_fingerprint_of_a_tree_does_not_depend_on_member_order(tree):
    shuffled = {node: members[::-1] for node, members in MEMBERS.items()}

    assert tree_fingerprint(tree, MEMBERS) == tree_fingerprint(tree, shuffled)
    assert tree_fingerprint(tree).members is None
    assert tree_fingerprint(tree).layer_sizes == (3, 2)


def test_a_fingerprint_notices_a_different_tree_or_members(tree):
    expected = tree_fingerprint(tree, MEMBERS)
    moved = {**MEMBERS, NodeId(0, 0): [0, 2], NodeId(0, 1): [1, 3]}
    other_tree = AnnotationTree(
        {(1, 0): [(0, 0)], (1, 1): [(0, 1), (0, 2)], (2, 0): [(1, 0), (1, 1)]}
    )

    members = compare_fingerprints(expected, tree_fingerprint(tree, moved))
    structure = compare_fingerprints(expected, tree_fingerprint(other_tree, MEMBERS))

    assert not members.compatible and members.differences == ("cluster members",)
    assert not structure.compatible
    assert "tree structure" in structure.differences
    assert compare_fingerprints(expected, expected).compatible


def test_members_are_only_compared_when_both_fingerprints_have_them(tree):
    comparison = compare_fingerprints(
        tree_fingerprint(tree, MEMBERS), tree_fingerprint(tree)
    )

    assert comparison.compatible and not comparison.members_compared


def test_members_must_cover_every_node(tree):
    with pytest.raises(ValueError, match="missing for 1 of 5 nodes"):
        tree_fingerprint(tree, {k: v for k, v in MEMBERS.items() if k != NodeId(1, 1)})


def test_a_fingerprint_survives_json_and_refuses_an_unknown_version(tree):
    fingerprint = tree_fingerprint(tree, MEMBERS)

    assert (
        TreeFingerprint.from_dict(json.loads(json.dumps(fingerprint.to_dict())))
        == fingerprint
    )
    with pytest.raises(ValueError, match="version"):
        TreeFingerprint.from_dict({**fingerprint.to_dict(), "version": 99})


# --- the recipe


def test_a_toponymy_clusterer_is_described_by_its_parameters():
    recipe = recipe_for(KMeansClusterer(min_clusters=3, random_state=7))

    assert recipe.kind == "kmeans"
    assert recipe.params["min_clusters"] == 3 and recipe.params["random_state"] == 7
    rebuilt = recipe.build()
    assert isinstance(rebuilt, KMeansClusterer)
    assert (
        rebuilt.get_params()
        == KMeansClusterer(min_clusters=3, random_state=7).get_params()
    )
    assert ClustererRecipe.from_dict(json.loads(json.dumps(recipe.to_dict()))) == recipe


def test_each_builtin_clusterer_kind_is_registered_by_class():
    assert {"kmeans", "plscan", "toponymy", "evoc"} <= set(registered_clusterer_kinds())
    assert recipe_for(PLSCANClusterer(min_samples=3)).kind == "plscan"


def test_a_clusterer_with_a_setting_that_is_not_json_has_no_recipe():
    assert recipe_for(KMeansClusterer(random_state=np.random.RandomState(0))) is None
    assert recipe_for(object()) is None


def test_a_clusterers_own_recipe_is_used_and_checked():
    class Mine:
        def get_recipe(self):
            return ("kmeans", {"min_clusters": 2})

    class Broken:
        def get_recipe(self):
            return "kmeans"

    assert recipe_for(Mine()) == ClustererRecipe("kmeans", {"min_clusters": 2})
    with pytest.raises(ClustererRecipeError, match="get_recipe must return"):
        recipe_for(Broken())


def test_the_recipe_refuses_what_it_cannot_save_or_build():
    with pytest.raises(ClustererRecipeError, match="plain JSON"):
        ClustererRecipe("kmeans", {"random_state": np.random.RandomState(0)})
    with pytest.raises(ClustererRecipeError, match="needs a kind"):
        ClustererRecipe(" ")
    with pytest.raises(ClustererRecipeError, match="no clusterer kind 'nope'"):
        build_clusterer(ClustererRecipe("nope"))
    with pytest.raises(ClustererRecipeError, match="cannot build"):
        build_clusterer(ClustererRecipe("kmeans", {"no_such_setting": 1}))


def test_registering_a_kind_twice_needs_replace(monkeypatch):
    monkeypatch.setattr(clusterer_recipe, "_REGISTRY", dict(clusterer_recipe._REGISTRY))

    register_clusterer_kind("mine", KMeansClusterer)
    with pytest.raises(ClustererRecipeError, match="already registered"):
        register_clusterer_kind("mine", KMeansClusterer)
    register_clusterer_kind("mine", PLSCANClusterer, replace=True)

    assert build_clusterer(ClustererRecipe("mine")).__class__ is PLSCANClusterer


# --- the entry and the store


def test_add_clusterer_records_the_recipe_and_the_fingerprint_with_members(
    kmeans, kmeans_store
):
    entry = kmeans_store.add_clusterer("clusterer", kmeans, "the clusterer")

    assert isinstance(entry, ClustererEntry) and entry.value is kmeans
    assert entry.recipe == recipe_for(kmeans)
    assert entry.fingerprint.members is not None
    assert entry.description == "the clusterer"
    assert entry.metadata["class"].endswith("KMeansClusterer")
    assert entry.check(
        kmeans_store.tree, kmeans_store.cluster_object_indices.computed()
    ).compatible
    assert isinstance(entry.new_clusterer(), KMeansClusterer)
    assert not hasattr(entry.new_clusterer(), "cluster_layers_")


def test_an_entry_without_a_recipe_cannot_make_a_clusterer(vectors):
    clusterer = fitted_kmeans(vectors)
    clusterer.set_params(random_state=np.random.RandomState(0))
    entry = ClustererEntry("clusterer", clusterer)

    assert entry.recipe is None
    with pytest.raises(ClustererRecipeError, match="no recipe"):
        entry.new_clusterer()


def test_a_saved_clusterer_entry_loads_empty_and_keeps_what_it_saved(
    kmeans, kmeans_store, tmp_path
):
    kmeans_store.add_clusterer("clusterer", kmeans)
    saved = kmeans_store.clusterer

    save_store(kmeans_store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")

    entry = loaded.clusterer
    assert isinstance(entry, ClustererEntry) and entry.state is EntryState.EMPTY
    assert entry.recipe == saved.recipe and entry.fingerprint == saved.fingerprint
    assert entry.check(
        loaded.tree, loaded.cluster_object_indices.computed()
    ).members_compared
    assert loaded.add_clusterer("clusterer", kmeans).state is EntryState.COMPUTED


def test_a_loaded_entry_refuses_a_clusterer_with_other_settings(
    kmeans, kmeans_store, vectors, tmp_path
):
    kmeans_store.add_clusterer("clusterer", kmeans)
    save_store(kmeans_store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")
    other = fitted_kmeans(vectors, verbose=True)

    with pytest.raises(ClustererMismatchError, match=r"other settings: \['verbose'\]"):
        loaded.add_clusterer("clusterer", other)
    assert loaded.clusterer.state is EntryState.EMPTY
    with pytest.warns(UserWarning, match="other settings"):
        loaded.add_clusterer("clusterer", other, on_mismatch="warn")
    assert loaded.clusterer.value is other


def test_a_loaded_entry_refuses_a_clusterer_of_another_kind_or_tree(
    kmeans, kmeans_store, vectors, tmp_path
):
    kmeans_store.add_clusterer("clusterer", kmeans)
    save_store(kmeans_store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")

    with pytest.raises(ClustererMismatchError, match="'kmeans' but this is 'plscan'"):
        loaded.add_clusterer("clusterer", PLSCANClusterer())

    same_settings_other_tree = fitted_kmeans(vectors)
    same_settings_other_tree.cluster_tree_ = {(1, 0): [(0, 0)], (2, 0): [(1, 0)]}
    with pytest.raises(ClustererMismatchError, match="not the one"):
        loaded.add_clusterer("clusterer", same_settings_other_tree)
    assert loaded.clusterer.state is EntryState.EMPTY


def test_loading_refuses_a_tree_that_does_not_match_the_saved_fingerprint(
    kmeans, kmeans_store, tmp_path
):
    kmeans_store.add_clusterer("clusterer", kmeans)
    save_store(kmeans_store, tmp_path / "saved")
    path = tmp_path / "saved" / STORE_FILE
    document = json.loads(path.read_text())
    record = next(r for r in document["entries"] if r.get("name") == "clusterer")
    record["fingerprint"]["layer_sizes"] = [1, 1]
    path.write_text(json.dumps(document))

    with pytest.raises(StoreFormatError, match="damaged or was edited.*layer sizes"):
        load_store(tmp_path / "saved")


def test_a_store_saved_without_member_indices_checks_the_structure_only(
    kmeans, kmeans_store, tmp_path
):
    kmeans_store.add_clusterer("clusterer", kmeans)

    save_store(kmeans_store, tmp_path / "saved", exclude=["cluster_object_indices"])
    loaded = load_store(tmp_path / "saved")

    assert "cluster_object_indices" not in loaded
    comparison = loaded.clusterer.check(loaded.tree)
    assert comparison.compatible and not comparison.members_compared


def test_an_entry_without_a_fingerprint_has_nothing_to_check(tree):
    assert ClustererEntry("clusterer").check(tree) is None


def test_binding_a_fitted_clusterer_to_a_new_entry_records_its_tree(kmeans):
    entry = ClustererEntry("clusterer")

    entry.bind(kmeans)

    assert entry.fingerprint == tree_fingerprint(AnnotationTree.from_clusterer(kmeans))
    assert entry.recipe == recipe_for(kmeans)
    with pytest.raises(ValueError, match="on_mismatch"):
        entry.bind(kmeans, on_mismatch="ignore")


def test_the_check_can_warn_instead_of_raising(kmeans_store, kmeans, tree):
    kmeans_store.add_clusterer("clusterer", kmeans)

    with pytest.raises(ClustererMismatchError):
        kmeans_store.clusterer.check(tree)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comparison = kmeans_store.clusterer.check(tree, on_mismatch="warn")
    assert not comparison.compatible and len(caught) == 1
