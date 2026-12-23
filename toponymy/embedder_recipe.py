"""A description of how to make an embedder again, safe to save.

An ``EmbedderRecipe`` is a registered ``kind`` and a dictionary of ``params``, both
plain JSON. It never holds a credential: a parameter that looks like one is refused
when the recipe is made, so a secret cannot reach a saved file. A model that needs
an API key reads it from the environment (or a dotenv file) when it is rebuilt.

A recipe names its class through a registry rather than an import path, so loading
a file can only ever construct a kind that the running program has registered.

A model gets a recipe in one of two ways. It can define ``get_recipe()``, returning an
``EmbedderRecipe``, or ``(kind, params)``. A sentence-transformers model is also
recognised from its model card. Anything else has no recipe, and a saved store that
needs it back has to be given the model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional

SENTENCE_TRANSFORMERS = "sentence-transformers"

_SECRET_SEGMENTS = frozenset(
    {
        "key",
        "keys",
        "apikey",
        "token",
        "secret",
        "secrets",
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "credential",
        "credentials",
        "authorization",
        "auth",
        "oauth",
        "bearer",
        "jwt",
        "cookie",
        "cookies",
        "signature",
        "sig",
        "dsn",
    }
)
# Names glued together without a separator, such as ``accesskey`` or ``ACCESSKEY``
_SECRET_COMPOUNDS = (
    "apikey",
    "apitoken",
    "accesskey",
    "secretkey",
    "privatekey",
    "accesstoken",
    "authtoken",
    "connectionstring",
)
# Query parameters that carry a secret in a URL (SAS tokens, function keys)
_SECRET_QUERY_NAMES = frozenset({"code", "sas"})
# Values that are credentials whatever they are called
_SECRET_VALUE = re.compile(
    r"^(?:Bearer\s+\S{8,}"
    r"|Basic\s+[A-Za-z0-9+/=]{8,}"
    r"|sk-[A-Za-z0-9_-]{16,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,})$"
)
_USER_INFORMATION = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:)?//[^/@\s]*@")
_QUERY_NAME = re.compile(r"[?&;]([^=&;#\s]+)=")


class EmbedderRecipeError(ValueError):
    """A recipe is invalid, has no registered kind, or a model has none."""


def _looks_like_secret_name(name: str) -> bool:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()
    segments = re.split(r"[^a-z0-9]+", spaced)
    if any(segment in _SECRET_SEGMENTS for segment in segments):
        return True
    squashed = "".join(segments)
    return any(compound in squashed for compound in _SECRET_COMPOUNDS)


def _check_for_secrets(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise EmbedderRecipeError(
                    f"recipe param names must be strings, got {key!r} in {path}"
                )
            if _looks_like_secret_name(key):
                raise EmbedderRecipeError(
                    f"{path}.{key} looks like a credential, and a recipe is saved. "
                    "Leave it out and give the key through an environment variable "
                    "or a dotenv file"
                )
            _check_for_secrets(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_for_secrets(item, f"{path}[{i}]")
    elif isinstance(value, str):
        if _SECRET_VALUE.match(value.strip()):
            raise EmbedderRecipeError(
                f"{path} looks like a credential, and a recipe is saved. "
                "Leave it out and give it through an environment variable "
                "or a dotenv file"
            )
        if _USER_INFORMATION.match(value):
            raise EmbedderRecipeError(
                f"{path} is a URL with credentials in it, and a recipe is saved. "
                "Leave them out of the URL"
            )
        for name in _QUERY_NAME.findall(value):
            if _looks_like_secret_name(name) or name.lower() in _SECRET_QUERY_NAMES:
                raise EmbedderRecipeError(
                    f"{path} has a {name!r} query parameter that looks like a "
                    "credential, and a recipe is saved. Leave it out of the URL"
                )


@dataclass(frozen=True)
class EmbedderRecipe:
    """A registered kind and the parameters to build it with.

    Parameters
    ----------
    kind : str
        The name the factory is registered under, see ``register_embedder_kind``.
    params : dict, optional
        Keyword arguments for the factory, plain JSON, copied when the recipe is
        made.

    Raises
    ------
    EmbedderRecipeError
        If the kind is empty, the params are not JSON, or a name or value in them
        looks like a credential (an ``api_key``, a ``token``, a password, user
        information in a URL, and so on).
    """

    kind: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise EmbedderRecipeError("a recipe needs a kind, a non-empty string")
        try:
            params = json.loads(json.dumps(dict(self.params), allow_nan=False))
        except (TypeError, ValueError) as error:
            raise EmbedderRecipeError(
                f"the params of a {self.kind!r} recipe must be plain JSON: {error}"
            ) from error
        _check_for_secrets(params, "params")
        object.__setattr__(self, "params", params)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "params": json.loads(json.dumps(self.params))}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EmbedderRecipe":
        return cls(data["kind"], data.get("params") or {})

    def build(self) -> Any:
        """Make the embedder this recipe describes. See ``build_embedder``."""
        return build_embedder(self)


_REGISTRY: Dict[str, Callable[..., Any]] = {}


def register_embedder_kind(
    kind: str, factory: Callable[..., Any], *, replace: bool = False
) -> None:
    """Register ``factory`` as the way to build embedders of ``kind``.

    The factory is called with a recipe's params as keyword arguments and returns
    anything with ``encode``. It should read credentials from the environment.

    Raises
    ------
    EmbedderRecipeError
        If the kind is already registered and ``replace`` is False.
    """
    if not replace and kind in _REGISTRY:
        raise EmbedderRecipeError(
            f"embedder kind {kind!r} is already registered; pass replace=True"
        )
    _REGISTRY[kind] = factory


def registered_embedder_kinds() -> tuple[str, ...]:
    """The kinds a recipe can be built from, sorted."""
    return tuple(sorted(_REGISTRY))


def build_embedder(recipe: EmbedderRecipe) -> Any:
    """Make an embedder from a recipe, using only registered factories.

    Raises
    ------
    EmbedderRecipeError
        If the recipe's kind is not registered, or the factory rejects the params.
    """
    try:
        factory = _REGISTRY[recipe.kind]
    except KeyError:
        known = ", ".join(map(repr, registered_embedder_kinds())) or "none"
        raise EmbedderRecipeError(
            f"no embedder kind {recipe.kind!r} is registered (registered: {known}); "
            "register it with register_embedder_kind or bind a model directly"
        ) from None
    try:
        return factory(**recipe.params)
    except TypeError as error:
        raise EmbedderRecipeError(
            f"cannot build a {recipe.kind!r} embedder from {sorted(recipe.params)}: "
            f"{error}"
        ) from error


# trust_remote_code is left out on purpose: a recipe from a file must not be able to
# run code from a model repository.
_SENTENCE_TRANSFORMERS_PARAMS = (
    "model_name_or_path",
    "revision",
    "device",
    "truncate_dim",
    "default_prompt_name",
)


def _sentence_transformers_factory(**params):
    unknown = sorted(set(params) - set(_SENTENCE_TRANSFORMERS_PARAMS))
    if unknown:
        raise TypeError(
            f"unexpected parameters {unknown}; allowed: {_SENTENCE_TRANSFORMERS_PARAMS}"
        )
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(**params)


register_embedder_kind(SENTENCE_TRANSFORMERS, _sentence_transformers_factory)


def _attribute(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _sentence_transformers_recipe(model: Any) -> Optional[EmbedderRecipe]:
    if not type(model).__module__.startswith("sentence_transformers"):
        return None
    card = _attribute(model, "model_card_data")
    name = _attribute(card, "base_model")
    if not isinstance(name, str) or not name.strip():
        return None
    params = {"model_name_or_path": name.strip()}
    revision = _attribute(card, "base_model_revision")
    if isinstance(revision, str) and revision.strip():
        params["revision"] = revision.strip()
    # Settings that change the vectors and are not in the model card. A model made with
    # others (a dtype, quantization) is caught by the signature when it is rebuilt.
    truncate_dim = _attribute(model, "truncate_dim")
    if isinstance(truncate_dim, int) and not isinstance(truncate_dim, bool):
        params["truncate_dim"] = truncate_dim
    prompt_name = _attribute(model, "default_prompt_name")
    if isinstance(prompt_name, str) and prompt_name.strip():
        params["default_prompt_name"] = prompt_name.strip()
    return EmbedderRecipe(SENTENCE_TRANSFORMERS, params)


def recipe_for(model: Any) -> Optional[EmbedderRecipe]:
    """The recipe that rebuilds ``model``, or None if it has none.

    A model with ``get_recipe`` is asked for its own, which may be an
    ``EmbedderRecipe`` or ``(kind, params)``; a recipe it cannot give raises.
    Otherwise a sentence-transformers model is described by the model and revision
    on its model card.

    Raises
    ------
    EmbedderRecipeError
        If the model's own recipe is invalid, for example because it has a
        credential in its params.
    """
    get_recipe = _attribute(model, "get_recipe")
    if callable(get_recipe):
        recipe = get_recipe()
        if recipe is None or isinstance(recipe, EmbedderRecipe):
            return recipe
        try:
            kind, params = recipe
        except (TypeError, ValueError):
            raise EmbedderRecipeError(
                "get_recipe must return an EmbedderRecipe or (kind, params)"
            ) from None
        return EmbedderRecipe(kind, params)
    return _sentence_transformers_recipe(model)
