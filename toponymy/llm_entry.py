"""An LLM wrapper in a Store: its recipe, so a loaded store knows which model named it.

The entry keeps what a saved store needs to say which LLM made its annotations:

- the recipe, to make a wrapper like it again (see ``llm_recipe``);
- facts about the wrapper that are safe to save.

There is no signature to check a wrapper against, as an embedder has: an LLM's answers
vary, and asking costs a call. Binding a wrapper whose recipe differs from the saved one,
another model or provider or a sync wrapper where an async one was used, is allowed: it
only warns, with ``LLMChangedWarning``, since annotations already in the store keep what
the earlier LLM wrote and a different LLM does no harm.

The value is the wrapper while it is in hand. A loaded entry is empty and keeps the recipe.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional

from toponymy.annotation import CorpusEntry
from toponymy.llm_recipe import LLMRecipe, LLMRecipeError, recipe_for


class LLMChangedWarning(UserWarning):
    """The LLM bound to an entry differs from the one the entry was saved with.

    This is information, not a problem. Filter it to silence it.
    """


def _differences(saved: LLMRecipe, now: LLMRecipe) -> List[str]:
    found = []
    if saved.kind != now.kind:
        found.append(f"kind: {saved.kind!r} -> {now.kind!r}")
    for key in sorted(set(saved.params) | set(now.params)):
        before, after = saved.params.get(key), now.params.get(key)
        if before != after:
            found.append(f"{key}: {before!r} -> {after!r}")
    return found


def _llm_metadata(llm: Any) -> Dict[str, str]:
    cls = type(llm)
    return {"class": f"{cls.__module__}.{cls.__qualname__}"}


class LLMEntry(CorpusEntry):
    """A named LLM wrapper, with its recipe and a description.

    A new entry made with a wrapper records its recipe, if it has one. An entry made
    without one, which is what loading gives, is empty and keeps the recipe and metadata
    it was saved with. ``bind`` makes a wrapper the value, with a warning if its recipe
    differs from the saved one.

    Parameters
    ----------
    name : str
        The name of the entry.
    llm : Any, optional
        The LLM wrapper. Without one the entry is empty.
    description : str, optional
        A note for people, saved with the entry.
    recipe : LLMRecipe, optional
        How to make the wrapper again. If a wrapper is given and this is not, it is
        taken from the wrapper, and is None if the wrapper has none.
    metadata : dict of str to str, optional
        The saved metadata of an entry that is being restored. If a wrapper is given and
        this is not, it is taken from the wrapper.
    """

    # TODO: change this to kind = "model" together with EmbedderEntry and ClustererEntry
    kind = "corpus"

    def __init__(
        self,
        name: str,
        llm: Any = None,
        *,
        description: Optional[str] = None,
        recipe: Optional[LLMRecipe] = None,
        metadata: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(name)
        self.description = description
        self.recipe = recipe
        self.metadata: Dict[str, str] = dict(metadata) if metadata is not None else {}
        if llm is not None:
            if metadata is None:
                self.metadata = _llm_metadata(llm)
            if recipe is None:
                self.recipe = recipe_for(llm)
            CorpusEntry.write(self, llm)

    @property
    def recipe(self) -> Optional[LLMRecipe]:
        """How to make the wrapper again, None if that is not known."""
        return self._recipe

    @recipe.setter
    def recipe(self, value: Optional[LLMRecipe]) -> None:
        if value is not None and not isinstance(value, LLMRecipe):
            raise TypeError(f"recipe must be an LLMRecipe, got {type(value)}")
        self._recipe = value

    def new_llm(self) -> Any:
        """A new LLM wrapper made from the recipe.

        It is not bound to the entry. A wrapper that needs an API key finds it in the
        environment or a dotenv file, since a recipe never holds one.

        Raises
        ------
        LLMRecipeError
            If the entry has no recipe, or its kind is not registered.
        """
        if self._recipe is None:
            raise LLMRecipeError(
                f"LLM {self.name!r} has no recipe to make a wrapper from"
            )
        return self._recipe.build()

    def bind(self, llm: Any) -> None:
        """Make ``llm`` the value.

        If its recipe differs from the entry's, which happens when a store is loaded and
        another model is bound, ``LLMChangedWarning`` says what differs and why that is
        usually harmless; the wrapper is bound anyway. If the entry has no recipe yet,
        the wrapper's becomes the entry's.

        Parameters
        ----------
        llm : Any
            An LLM wrapper.
        """
        self._bind(llm)

    def _bind(self, llm: Any) -> None:
        # Called by bind, write and Store.add_llm, each one frame above the user's code,
        # so the warning points at the user's line.
        recipe = recipe_for(llm)
        if self._recipe is not None and recipe is not None and recipe != self._recipe:
            warnings.warn(
                f"LLM {self.name!r} was saved with other settings than the one now "
                f"bound ({'; '.join(_differences(self._recipe, recipe))}). That is "
                "usually harmless: annotations already in the store keep what the "
                "earlier LLM wrote, and only the ones made from now on use this one, "
                "so their style may differ.\n"
                "To silence this warning:\n"
                "    import warnings\n"
                "    from toponymy.llm_entry import LLMChangedWarning\n"
                '    warnings.filterwarnings("ignore", category=LLMChangedWarning)',
                LLMChangedWarning,
                stacklevel=3,
            )
        if self._recipe is None:
            self._recipe = recipe
        self.metadata = self.metadata or _llm_metadata(llm)
        CorpusEntry.write(self, llm)

    def write(self, value: Any) -> None:
        """Bind ``value`` as the LLM wrapper, as ``bind`` does."""
        self._bind(value)

    def to_dict(self) -> Dict[str, Any]:
        """The JSON-serialisable parts of the entry. The wrapper is not among them."""
        return {
            "name": self.name,
            "description": self.description,
            "metadata": dict(self.metadata),
            "recipe": None if self._recipe is None else self._recipe.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LLMEntry":
        """An empty entry that remembers what ``to_dict`` saved."""
        recipe = data.get("recipe")
        return cls(
            data["name"],
            description=data.get("description"),
            recipe=None if recipe is None else LLMRecipe.from_dict(recipe),
            metadata=data.get("metadata") or {},
        )

    def __repr__(self) -> str:
        kind = None if self._recipe is None else self._recipe.kind
        detail = f", kind={kind!r}" if kind else ""
        return f"LLMEntry(name={self.name!r}, state={self.state.value}{detail})"
