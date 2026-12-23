import json
import textwrap
import warnings

import pytest

from toponymy import llm_recipe
from toponymy.annotation import EntryState, Store
from toponymy.llm_entry import LLMChangedWarning, LLMEntry
from toponymy.llm_recipe import (
    LLMRecipe,
    LLMRecipeError,
    build_llm,
    recipe_for,
    register_llm_kind,
    registered_llm_kinds,
)
from toponymy.llm_wrappers import AsyncLiteLLMNamer, LiteLLMNamer
from toponymy.recipe_secrets import check_for_secrets, looks_like_secret_name
from toponymy.annotation import AnnotationTree
from toponymy.store_io import STORE_FILE, load_store, save_store

SECRET = "sk-this-is-not-a-real-key-0123456789"


@pytest.fixture
def namer():
    return LiteLLMNamer(
        model="openai/gpt-5.4-nano",
        api_key=SECRET,
        llm_specific_instructions="Be brief",
        temperature_override=0.2,
        provider_kwargs={"timeout": 30},
    )


@pytest.fixture
def store():
    return Store(AnnotationTree({(1, 0): [(0, 0), (0, 1)], (2, 0): [(1, 0)]}))


# --- the shared secret check


def test_the_shared_secret_check_raises_what_it_is_given():
    class Mine(Exception):
        pass

    with pytest.raises(Mine, match="params.api_key"):
        check_for_secrets({"api_key": "x"}, "params", Mine)
    with pytest.raises(ValueError):
        check_for_secrets({"headers": {"x": "Bearer abcdefghij"}}, "params")
    check_for_secrets({"max_tokens": 5, "timeout": 30}, "params")
    assert looks_like_secret_name("hf_token") and not looks_like_secret_name(
        "max_tokens"
    )


# --- the recipe


def test_a_litellm_wrapper_is_described_by_its_settings_and_never_its_key(namer):
    recipe = recipe_for(namer)

    assert recipe.kind == "litellm"
    assert recipe.params["model"] == "openai/gpt-5.4-nano"
    assert recipe.params["llm_specific_instructions"] == "Be brief"
    assert recipe.params["temperature_override"] == 0.2
    assert recipe.params["provider_kwargs"] == {"timeout": 30}
    assert "api_key" not in recipe.params
    assert SECRET not in json.dumps(recipe.to_dict())
    assert LLMRecipe.from_dict(json.loads(json.dumps(recipe.to_dict()))) == recipe


def test_a_recipe_builds_a_wrapper_with_the_same_settings(namer):
    recipe = recipe_for(namer)

    rebuilt = recipe.build()

    assert isinstance(rebuilt, LiteLLMNamer)
    assert rebuilt.model == namer.model
    assert rebuilt.extra_prompting == namer.extra_prompting
    assert rebuilt.provider_kwargs == {"timeout": 30}
    assert rebuilt.api_key is None
    assert recipe_for(rebuilt) == recipe


def test_a_wrapper_without_instructions_round_trips():
    recipe = recipe_for(LiteLLMNamer(model="ollama/llama3"))

    assert recipe.params["llm_specific_instructions"] is None
    assert recipe.build().extra_prompting == ""


def test_an_async_wrapper_has_its_own_kind_and_keeps_its_concurrency():
    recipe = recipe_for(
        AsyncLiteLLMNamer(model="openai/gpt-5.4-nano", max_concurrent_requests=3)
    )

    assert recipe.kind == "litellm-async"
    assert recipe.params["max_concurrent_requests"] == 3
    assert isinstance(recipe.build(), AsyncLiteLLMNamer)
    assert recipe.build()._max_concurrent == 3


@pytest.mark.parametrize(
    "provider_kwargs",
    [
        {"api_key": "x"},
        {"extra_headers": {"Authorization": "Bearer abcdefghijkl"}},
        {"organization": SECRET},
        {"http_client": object()},
    ],
)
def test_a_wrapper_with_a_credential_or_an_object_in_its_settings_has_no_recipe(
    provider_kwargs,
):
    assert recipe_for(LiteLLMNamer(provider_kwargs=provider_kwargs)) is None


def test_the_builtin_kinds_are_registered_and_other_objects_have_no_recipe():
    assert {"litellm", "litellm-async"} <= set(registered_llm_kinds())
    assert recipe_for(object()) is None


def test_a_wrappers_own_recipe_is_used_and_checked():
    class Mine:
        def get_recipe(self):
            return ("litellm", {"model": "ollama/llama3"})

    class Broken:
        def get_recipe(self):
            return "litellm"

    class Leaky:
        def get_recipe(self):
            return ("litellm", {"api_key": "x"})

    assert recipe_for(Mine()) == LLMRecipe("litellm", {"model": "ollama/llama3"})
    with pytest.raises(LLMRecipeError, match="get_recipe must return"):
        recipe_for(Broken())
    with pytest.raises(LLMRecipeError, match="credential"):
        recipe_for(Leaky())


def test_the_recipe_refuses_what_it_cannot_save_or_build():
    with pytest.raises(LLMRecipeError, match="credential"):
        LLMRecipe("litellm", {"api_key": "x"})
    with pytest.raises(LLMRecipeError, match="plain JSON"):
        LLMRecipe("litellm", {"client": object()})
    with pytest.raises(LLMRecipeError, match="needs a kind"):
        LLMRecipe(" ")
    with pytest.raises(LLMRecipeError, match="no LLM kind 'nope'"):
        build_llm(LLMRecipe("nope"))
    with pytest.raises(LLMRecipeError, match="cannot build"):
        build_llm(LLMRecipe("litellm", {"no_such_setting": 1}))


def test_registering_a_kind_twice_needs_replace(monkeypatch):
    monkeypatch.setattr(llm_recipe, "_REGISTRY", dict(llm_recipe._REGISTRY))

    register_llm_kind("mine", LiteLLMNamer)
    with pytest.raises(LLMRecipeError, match="already registered"):
        register_llm_kind("mine", LiteLLMNamer)
    register_llm_kind("mine", AsyncLiteLLMNamer, replace=True)

    assert isinstance(build_llm(LLMRecipe("mine")), AsyncLiteLLMNamer)


# --- the entry and the store


def test_add_llm_records_the_recipe_and_keeps_the_wrapper_as_the_value(store, namer):
    entry = store.add_llm("llm", namer, "the namer")

    assert isinstance(entry, LLMEntry) and entry.value is namer
    assert entry.recipe == recipe_for(namer)
    assert entry.description == "the namer"
    assert entry.metadata["class"].endswith("LiteLLMNamer")
    assert isinstance(entry.new_llm(), LiteLLMNamer)


def test_an_entry_without_a_recipe_cannot_make_a_wrapper(store):
    entry = store.add_llm("llm", LiteLLMNamer(provider_kwargs={"api_key": "x"}))

    assert entry.recipe is None
    with pytest.raises(LLMRecipeError, match="no recipe"):
        entry.new_llm()


def test_a_saved_llm_entry_has_no_key_and_loads_empty(store, namer, tmp_path):
    store.add_llm("llm", namer)

    save_store(store, tmp_path / "saved")
    text = (tmp_path / "saved" / STORE_FILE).read_text()
    loaded = load_store(tmp_path / "saved")

    assert SECRET not in text
    entry = loaded.llm
    assert isinstance(entry, LLMEntry) and entry.state is EntryState.EMPTY
    assert entry.recipe == recipe_for(namer)
    assert isinstance(entry.new_llm(), LiteLLMNamer)
    assert loaded.add_llm("llm", namer).state is EntryState.COMPUTED


def test_a_different_model_only_warns_and_is_bound(store, tmp_path):
    store.add_llm("llm", LiteLLMNamer(model="openai/gpt-5.4-nano"))
    save_store(store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")
    other = LiteLLMNamer(model="anthropic/claude-haiku-4-5")

    with pytest.warns(LLMChangedWarning, match="harmless") as caught:
        loaded.add_llm("llm", other)

    message = str(caught[0].message)
    assert caught[0].filename == __file__
    assert "model: 'openai/gpt-5.4-nano' -> 'anthropic/claude-haiku-4-5'" in message
    assert "already in the store keep" in message
    assert 'warnings.filterwarnings("ignore", category=LLMChangedWarning)' in message
    assert "from toponymy.llm_entry import LLMChangedWarning" in message
    assert loaded.llm.value is other and loaded.llm.state is EntryState.COMPUTED


def test_a_sync_wrapper_for_an_async_one_also_only_warns(store, tmp_path):
    store.add_llm("llm", AsyncLiteLLMNamer(model="openai/gpt-5.4-nano"))
    save_store(store, tmp_path / "saved")
    loaded = load_store(tmp_path / "saved")

    with pytest.warns(LLMChangedWarning, match="kind: 'litellm-async' -> 'litellm'"):
        loaded.add_llm("llm", LiteLLMNamer(model="openai/gpt-5.4-nano"))


def test_the_snippet_in_the_warning_really_silences_it(store, tmp_path):
    store.add_llm("llm", LiteLLMNamer(model="openai/gpt-5.4-nano"))
    save_store(store, tmp_path / "saved")
    other = LiteLLMNamer(model="anthropic/claude-haiku-4-5")
    with pytest.warns(LLMChangedWarning) as caught:
        load_store(tmp_path / "saved").add_llm("llm", other)
    message = str(caught[0].message)
    snippet = textwrap.dedent(message.split("To silence this warning:\n")[1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exec(snippet, {})
        load_store(tmp_path / "saved").add_llm("llm", other)


def test_the_same_llm_is_silent_and_the_warning_can_be_filtered(store, tmp_path):
    store.add_llm("llm", LiteLLMNamer(model="openai/gpt-5.4-nano"))
    save_store(store, tmp_path / "saved")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_store(tmp_path / "saved").add_llm(
            "llm", LiteLLMNamer(model="openai/gpt-5.4-nano")
        )
        other = LiteLLMNamer(model="anthropic/claude-haiku-4-5")
        warnings.simplefilter("ignore", LLMChangedWarning)
        load_store(tmp_path / "saved").add_llm("llm", other)
