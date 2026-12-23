import json

import numpy as np
import pytest

from toponymy import embedder_recipe
from toponymy.annotation import AnnotationTree, EntryState, Store
from toponymy.embedder_entry import EmbedderEntry
from toponymy.embedder_recipe import (
    EmbedderRecipe,
    EmbedderRecipeError,
    build_embedder,
    recipe_for,
    register_embedder_kind,
    registered_embedder_kinds,
)
from toponymy.embedder_signature import EmbedderMismatchError
from toponymy.tests.helpers.seeded_embedder import SeededEmbedder


class RecipeEmbedder(SeededEmbedder):
    """A seeded embedder that knows how to be made again."""

    def get_recipe(self):
        return EmbedderRecipe(
            "seeded", {"salt": self.salt, "dimension": self.dimension}
        )


@pytest.fixture
def seeded_kind(monkeypatch):
    monkeypatch.setitem(embedder_recipe._REGISTRY, "seeded", RecipeEmbedder)


@pytest.mark.parametrize(
    "params",
    [
        {"api_key": "sk-123"},
        {"apiKey": "sk-123"},
        {"hf_token": "hf_abc"},
        {"password": "hunter2"},
        {"client": {"headers": {"Authorization": "Bearer abc"}}},
        {"options": [{"secret": "x"}]},
        {"base_url": "https://user:pass@example.com/v1"},
        {"base_url": "https://example.com/v1?api_key=abc"},
        {"passphrase": "x"},
        {"connection_string": "x"},
        {"AWS_SECRET_ACCESS_KEY": "x"},
        {"secretkey": "x"},
        {"jwt": "x"},
        {"base_url": "https://x.example.net/api?code=abc"},
        {"base_url": "https://acct.blob.core.windows.net/c?sv=2020&sig=abc"},
        {"extra": "Bearer abcdefghijkl"},
        {"model": "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"},
        {"revision": "hf_abcdefghijklmnopqrstuvwxyz0123456789"},
    ],
)
def test_a_recipe_refuses_anything_that_looks_like_a_credential(params):
    with pytest.raises(EmbedderRecipeError, match="credential|credentials"):
        EmbedderRecipe("openai", params)


def test_a_recipe_accepts_ordinary_params_including_token_counts():
    recipe = EmbedderRecipe(
        "openai",
        {
            "model": "text-embedding-3-small",
            "max_tokens": 512,
            "max_tokens_cluster_names": 1024,
            "tokenizer_kwargs": {"padding": True},
            "author": "someone",
            "base_url": "http://localhost:8000/v1",
            "contact": "name@example.com",
        },
    )

    assert recipe.params["max_tokens"] == 512


def test_params_must_be_json_and_are_copied():
    with pytest.raises(EmbedderRecipeError, match="plain JSON"):
        EmbedderRecipe("openai", {"dimensions": np.arange(3)})
    params = {"model": "a", "options": {"n": 1}}

    recipe = EmbedderRecipe("openai", params)
    params["options"]["n"] = 2

    assert recipe.params["options"]["n"] == 1
    assert EmbedderRecipe.from_dict(json.loads(json.dumps(recipe.to_dict()))) == recipe


def test_a_recipe_needs_a_kind():
    with pytest.raises(EmbedderRecipeError, match="needs a kind"):
        EmbedderRecipe(" ")


def test_building_uses_only_registered_kinds(seeded_kind):
    model = build_embedder(EmbedderRecipe("seeded", {"salt": "a", "dimension": 8}))

    assert isinstance(model, RecipeEmbedder)
    assert model.dimension == 8
    with pytest.raises(EmbedderRecipeError, match="no embedder kind 'os.system'"):
        build_embedder(EmbedderRecipe("os.system", {}))


def test_a_factory_that_rejects_the_params_gives_a_recipe_error(seeded_kind):
    with pytest.raises(EmbedderRecipeError, match="cannot build a 'seeded'"):
        build_embedder(EmbedderRecipe("seeded", {"unknown": 1}))


def test_registering_a_kind_twice_needs_replace(monkeypatch):
    monkeypatch.setattr(embedder_recipe, "_REGISTRY", dict(embedder_recipe._REGISTRY))
    register_embedder_kind("mine", SeededEmbedder)

    with pytest.raises(EmbedderRecipeError, match="already registered"):
        register_embedder_kind("mine", SeededEmbedder)
    register_embedder_kind("mine", RecipeEmbedder, replace=True)

    assert "mine" in registered_embedder_kinds()
    assert "sentence-transformers" in registered_embedder_kinds()


def test_the_sentence_transformers_kind_cannot_ask_for_remote_code():
    recipe = EmbedderRecipe(
        "sentence-transformers",
        {"model_name_or_path": "some/model", "trust_remote_code": True},
    )

    with pytest.raises(EmbedderRecipeError, match="trust_remote_code"):
        recipe.build()


def test_recipe_for_uses_a_models_own_recipe_in_either_form():
    class Tuple(SeededEmbedder):
        def get_recipe(self):
            return ("seeded", {"salt": "t"})

    class Nothing(SeededEmbedder):
        def get_recipe(self):
            return None

    assert recipe_for(RecipeEmbedder(salt="a")) == EmbedderRecipe(
        "seeded", {"salt": "a", "dimension": 64}
    )
    assert recipe_for(Tuple()) == EmbedderRecipe("seeded", {"salt": "t"})
    assert recipe_for(Nothing()) is None


def test_recipe_for_a_model_that_cannot_describe_itself_is_none():
    assert recipe_for(SeededEmbedder()) is None


def test_a_bad_recipe_from_a_model_is_an_error_not_silently_dropped():
    class Keyed(SeededEmbedder):
        def get_recipe(self):
            return ("openai", {"api_key": "sk-123"})

    class Malformed(SeededEmbedder):
        def get_recipe(self):
            return "openai"

    with pytest.raises(EmbedderRecipeError, match="credential"):
        recipe_for(Keyed())
    with pytest.raises(EmbedderRecipeError, match="get_recipe must return"):
        recipe_for(Malformed())


def test_a_sentence_transformers_model_is_described_by_its_model_card(embedder):
    recipe = recipe_for(embedder)

    assert recipe.kind == "sentence-transformers"
    assert recipe.params["model_name_or_path"].endswith("all-MiniLM-L6-v2")
    assert recipe.params["revision"]
    assert "truncate_dim" not in recipe.params


def test_a_truncated_sentence_transformers_model_keeps_its_dimension_in_the_recipe(
    embedder,
):
    from sentence_transformers import SentenceTransformer

    truncated = SentenceTransformer("all-MiniLM-L6-v2", truncate_dim=128)
    entry = EmbedderEntry("embedder", truncated)

    assert entry.recipe.params["truncate_dim"] == 128
    restored = EmbedderEntry.from_dict(json.loads(json.dumps(entry.to_dict())))
    assert restored.rebuild().compatible
    assert restored.value.get_sentence_embedding_dimension() == 128


def test_an_entry_takes_the_recipe_from_its_model(seeded_kind):
    entry = EmbedderEntry("name_embedder", RecipeEmbedder(salt="a"))

    assert entry.recipe == EmbedderRecipe("seeded", {"salt": "a", "dimension": 64})
    assert EmbedderEntry("other", SeededEmbedder()).recipe is None


def test_an_entry_is_rebuilt_from_a_saved_recipe_and_checked(seeded_kind):
    saved = json.loads(
        json.dumps(EmbedderEntry("name_embedder", RecipeEmbedder(salt="a")).to_dict())
    )
    entry = EmbedderEntry.from_dict(saved)
    assert entry.state is EntryState.EMPTY

    comparison = entry.rebuild()

    assert comparison.compatible
    assert entry.state is EntryState.COMPUTED
    assert isinstance(entry.value, RecipeEmbedder)
    assert entry.value.salt == "a"


def test_a_rebuild_that_gives_a_different_model_is_refused_or_warned_about(
    seeded_kind,
):
    entry = EmbedderEntry("name_embedder", RecipeEmbedder(salt="a"))
    drifted = EmbedderEntry.from_dict(entry.to_dict())
    drifted.recipe = EmbedderRecipe("seeded", {"salt": "b", "dimension": 64})

    with pytest.raises(EmbedderMismatchError):
        drifted.rebuild()
    assert drifted.state is EntryState.EMPTY
    with pytest.warns(UserWarning, match="name_embedder"):
        drifted.rebuild(on_mismatch="warn")
    assert drifted.state is EntryState.COMPUTED


def test_rebuilding_without_a_recipe_says_what_to_do():
    entry = EmbedderEntry.from_dict(
        EmbedderEntry("name_embedder", SeededEmbedder()).to_dict()
    )

    with pytest.raises(EmbedderRecipeError, match="no recipe"):
        entry.rebuild()


def test_a_recipe_is_saved_without_the_model_and_restored_in_a_store(
    seeded_kind, valid_cluster_tree
):
    store = Store(AnnotationTree(valid_cluster_tree))
    store.add_embedder("name_embedder", RecipeEmbedder(salt="a"))

    saved = json.dumps(store["name_embedder"].to_dict())
    restored = EmbedderEntry.from_dict(json.loads(saved))

    assert json.loads(saved)["recipe"]["kind"] == "seeded"
    assert restored.recipe == store["name_embedder"].recipe
    restored.rebuild()
    assert restored.encode(["x"]).shape == (1, 64)


def test_the_recipe_can_only_be_an_embedder_recipe():
    entry = EmbedderEntry("name_embedder")

    with pytest.raises(TypeError, match="EmbedderRecipe"):
        entry.recipe = {"kind": "seeded"}
