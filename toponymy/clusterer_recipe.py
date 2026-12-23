"""A description of how to make a clusterer again, safe to save.

A ``ClustererRecipe`` is a registered ``kind`` and a dictionary of ``params``, both plain
JSON: the clusterer's class and the settings it was made with. It describes an unfitted
clusterer, and fitting it again needs the vectors, which a saved store does not hold.

A recipe names its class through a registry rather than an import path, so loading a file
can only ever construct a kind that the running program has registered.

A clusterer gets a recipe in one of two ways. It can define ``get_recipe()``, returning a
``ClustererRecipe`` or ``(kind, params)``. The clusterers of ``toponymy.clusterers`` are
also recognised by their class, and their recipe is their ``get_params()``. Anything else,
and a clusterer with a setting that is not plain JSON (a ``RandomState``, a sparse
matrix), has no recipe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional

_REGISTRY: Dict[str, Callable[..., Any]] = {}
_BUILTINS_REGISTERED = False


class ClustererRecipeError(ValueError):
    """A recipe is invalid, has no registered kind, or a clusterer has none."""


@dataclass(frozen=True)
class ClustererRecipe:
    """A registered kind and the parameters to build it with.

    Parameters
    ----------
    kind : str
        The name the factory is registered under, see ``register_clusterer_kind``.
    params : dict, optional
        Keyword arguments for the factory, plain JSON, copied when the recipe is made.

    Raises
    ------
    ClustererRecipeError
        If the kind is empty or the params are not plain JSON.
    """

    kind: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ClustererRecipeError("a recipe needs a kind, a non-empty string")
        try:
            params = json.loads(json.dumps(dict(self.params), allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ClustererRecipeError(
                f"the params of a {self.kind!r} recipe must be plain JSON: {error}"
            ) from error
        object.__setattr__(self, "params", params)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "params": json.loads(json.dumps(self.params))}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClustererRecipe":
        return cls(data["kind"], data.get("params") or {})

    def build(self) -> Any:
        """Make the unfitted clusterer this recipe describes."""
        return build_clusterer(self)


def register_clusterer_kind(
    kind: str, factory: Callable[..., Any], *, replace: bool = False
) -> None:
    """Register ``factory`` as the way to build clusterers of ``kind``.

    The factory is called with a recipe's params as keyword arguments and returns an
    unfitted clusterer.

    Raises
    ------
    ClustererRecipeError
        If the kind is already registered and ``replace`` is False.
    """
    _register_builtin_kinds()
    if not replace and kind in _REGISTRY:
        raise ClustererRecipeError(
            f"clusterer kind {kind!r} is already registered; pass replace=True"
        )
    _REGISTRY[kind] = factory


def _register_builtin_kinds() -> None:
    # Imported on first use: toponymy.clusterers pulls in fast_hdbscan, which is slow
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return
    _BUILTINS_REGISTERED = True
    from toponymy import clusterers

    for kind, cls in (
        ("kmeans", clusterers.KMeansClusterer),
        ("plscan", clusterers.PLSCANClusterer),
        ("toponymy", clusterers.ToponymyClusterer),
        ("evoc", clusterers.EVoCClusterer),
    ):
        _REGISTRY.setdefault(kind, cls)


def registered_clusterer_kinds() -> tuple[str, ...]:
    """The kinds a recipe can be built from, sorted."""
    _register_builtin_kinds()
    return tuple(sorted(_REGISTRY))


def build_clusterer(recipe: ClustererRecipe) -> Any:
    """Make an unfitted clusterer from a recipe, using only registered factories.

    Raises
    ------
    ClustererRecipeError
        If the recipe's kind is not registered, or the factory rejects the params.
    """
    _register_builtin_kinds()
    try:
        factory = _REGISTRY[recipe.kind]
    except KeyError:
        known = ", ".join(map(repr, registered_clusterer_kinds())) or "none"
        raise ClustererRecipeError(
            f"no clusterer kind {recipe.kind!r} is registered (registered: {known}); "
            "register it with register_clusterer_kind"
        ) from None
    try:
        return factory(**recipe.params)
    except TypeError as error:
        raise ClustererRecipeError(
            f"cannot build a {recipe.kind!r} clusterer from {sorted(recipe.params)}: "
            f"{error}"
        ) from error


def _builtin_recipe(clusterer: Any) -> Optional[ClustererRecipe]:
    _register_builtin_kinds()
    for kind, factory in _REGISTRY.items():
        if type(clusterer) is factory:
            try:
                return ClustererRecipe(kind, clusterer.get_params(deep=False))
            except ClustererRecipeError:
                return None
    return None


def recipe_for(clusterer: Any) -> Optional[ClustererRecipe]:
    """The recipe that makes a clusterer like ``clusterer``, or None if it has none.

    A clusterer with ``get_recipe`` is asked for its own, which may be a
    ``ClustererRecipe`` or ``(kind, params)``; a recipe it cannot give raises.
    Otherwise a clusterer of ``toponymy.clusterers`` is described by its parameters, if
    they are all plain JSON.

    Raises
    ------
    ClustererRecipeError
        If the clusterer's own recipe is invalid.
    """
    get_recipe = getattr(clusterer, "get_recipe", None)
    if callable(get_recipe):
        recipe = get_recipe()
        if recipe is None or isinstance(recipe, ClustererRecipe):
            return recipe
        try:
            kind, params = recipe
        except (TypeError, ValueError):
            raise ClustererRecipeError(
                "get_recipe must return a ClustererRecipe or (kind, params)"
            ) from None
        return ClustererRecipe(kind, params)
    return _builtin_recipe(clusterer)
