"""A description of how to make an LLM wrapper again, safe to save.

An ``LLMRecipe`` is a registered ``kind`` and a dictionary of ``params``, both plain JSON:
the wrapper's class and the settings it was made with. It never holds a credential: a
setting that looks like one is refused when the recipe is made, so a secret cannot reach a
saved file. A wrapper that needs an API key finds it in the environment (or a dotenv
file) when it is made again.

An LLM cannot be fingerprinted by what it says, as an embedder can by the vectors it
gives: its answers vary and each one costs a call. What a saved store can tell is the
recipe, the provider and model and the settings that go with them, and an entry notes
when a wrapper bound later differs from it.

A recipe names its class through a registry rather than an import path, so loading a file
can only ever construct a kind that the running program has registered.

A wrapper gets a recipe in one of two ways. It can define ``get_recipe()``, returning an
``LLMRecipe`` or ``(kind, params)``. The LiteLLM wrappers, which every provider function
(``OpenAINamer``, ``AnthropicNamer`` and the rest) returns, are also recognised by their
class. A wrapper whose settings include a credential or an object that is not plain JSON,
such as an ``http_client``, has no recipe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional

from toponymy.recipe_secrets import check_for_secrets

_REGISTRY: Dict[str, Callable[..., Any]] = {}
_BUILTINS_REGISTERED = False

# The settings of a LiteLLM wrapper that a recipe keeps. The api_key and the callback are
# left out on purpose: a recipe is saved, and neither is a setting of the model.
_LITELLM_SETTINGS = (
    "model",
    "api_base",
    "use_json_object",
    "disable_system_prompts",
    "max_tokens_topic_name",
    "max_tokens_cluster_names",
    "temperature_override",
)


class LLMRecipeError(ValueError):
    """A recipe is invalid, has no registered kind, or a wrapper has none."""


@dataclass(frozen=True)
class LLMRecipe:
    """A registered kind and the parameters to build it with.

    Parameters
    ----------
    kind : str
        The name the factory is registered under, see ``register_llm_kind``.
    params : dict, optional
        Keyword arguments for the factory, plain JSON, copied when the recipe is made.

    Raises
    ------
    LLMRecipeError
        If the kind is empty, the params are not plain JSON, or a name or value in them
        looks like a credential.
    """

    kind: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise LLMRecipeError("a recipe needs a kind, a non-empty string")
        try:
            params = json.loads(json.dumps(dict(self.params), allow_nan=False))
        except (TypeError, ValueError) as error:
            raise LLMRecipeError(
                f"the params of a {self.kind!r} recipe must be plain JSON: {error}"
            ) from error
        check_for_secrets(params, "params", LLMRecipeError)
        object.__setattr__(self, "params", params)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "params": json.loads(json.dumps(self.params))}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LLMRecipe":
        return cls(data["kind"], data.get("params") or {})

    def build(self) -> Any:
        """Make the LLM wrapper this recipe describes. See ``build_llm``."""
        return build_llm(self)


def register_llm_kind(
    kind: str, factory: Callable[..., Any], *, replace: bool = False
) -> None:
    """Register ``factory`` as the way to build LLM wrappers of ``kind``.

    The factory is called with a recipe's params as keyword arguments and returns a
    wrapper. It should read credentials from the environment.

    Raises
    ------
    LLMRecipeError
        If the kind is already registered and ``replace`` is False.
    """
    _register_builtin_kinds()
    if not replace and kind in _REGISTRY:
        raise LLMRecipeError(
            f"LLM kind {kind!r} is already registered; pass replace=True"
        )
    _REGISTRY[kind] = factory


def _register_builtin_kinds() -> None:
    # Imported on first use, so that this module does not need the wrappers to be imported
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    _BUILTINS_REGISTERED = True
    from toponymy import llm_wrappers

    _REGISTRY.setdefault("litellm", llm_wrappers.LiteLLMNamer)
    _REGISTRY.setdefault("litellm-async", llm_wrappers.AsyncLiteLLMNamer)


def registered_llm_kinds() -> tuple[str, ...]:
    """The kinds a recipe can be built from, sorted."""
    _register_builtin_kinds()
    return tuple(sorted(_REGISTRY))


def build_llm(recipe: LLMRecipe) -> Any:
    """Make an LLM wrapper from a recipe, using only registered factories.

    Raises
    ------
    LLMRecipeError
        If the recipe's kind is not registered, or the factory rejects the params.
    """
    _register_builtin_kinds()
    try:
        factory = _REGISTRY[recipe.kind]
    except KeyError:
        known = ", ".join(map(repr, registered_llm_kinds())) or "none"
        raise LLMRecipeError(
            f"no LLM kind {recipe.kind!r} is registered (registered: {known}); "
            "register it with register_llm_kind"
        ) from None
    try:
        return factory(**recipe.params)
    except TypeError as error:
        raise LLMRecipeError(
            f"cannot build a {recipe.kind!r} LLM from {sorted(recipe.params)}: {error}"
        ) from error


def _litellm_params(llm: Any, kind: str) -> Dict[str, Any]:
    params = {name: getattr(llm, name) for name in _LITELLM_SETTINGS}
    instructions = llm.extra_prompting.removeprefix("\n\n")
    params["llm_specific_instructions"] = instructions or None
    if llm.provider_kwargs:
        params["provider_kwargs"] = llm.provider_kwargs
    if kind == "litellm-async":
        params["max_concurrent_requests"] = llm._max_concurrent
    return params


def _builtin_recipe(llm: Any) -> Optional[LLMRecipe]:
    _register_builtin_kinds()
    for kind in ("litellm", "litellm-async"):
        if type(llm) is _REGISTRY.get(kind):
            try:
                return LLMRecipe(kind, _litellm_params(llm, kind))
            except LLMRecipeError:
                return None
    return None


def recipe_for(llm: Any) -> Optional[LLMRecipe]:
    """The recipe that makes an LLM wrapper like ``llm``, or None if it has none.

    A wrapper with ``get_recipe`` is asked for its own, which may be an ``LLMRecipe`` or
    ``(kind, params)``; a recipe it cannot give raises. Otherwise a LiteLLM wrapper is
    described by its settings, if they are plain JSON and hold no credential.

    Raises
    ------
    LLMRecipeError
        If the wrapper's own recipe is invalid, for example because it has a credential
        in its params.
    """
    get_recipe = getattr(llm, "get_recipe", None)
    if callable(get_recipe):
        recipe = get_recipe()
        if recipe is None or isinstance(recipe, LLMRecipe):
            return recipe
        try:
            kind, params = recipe
        except (TypeError, ValueError):
            raise LLMRecipeError(
                "get_recipe must return an LLMRecipe or (kind, params)"
            ) from None
        return LLMRecipe(kind, params)
    return _builtin_recipe(llm)
