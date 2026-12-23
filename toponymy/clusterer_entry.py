"""A clusterer in a Store: its recipe and the fingerprint of the tree it made.

The entry keeps what a saved store needs to say which clusterer made its tree, and to
notice when a tree or a clusterer is not that one:

- the recipe, to make an unfitted clusterer like it again (see ``clusterer_recipe``);
- the fingerprint of the tree, to check a tree against (see ``tree_fingerprint``);
- facts about the clusterer that are safe to save.

The value is the fitted clusterer while it is in hand. A loaded entry is empty and keeps
the recipe and the fingerprint.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Mapping, Optional

from toponymy.annotation import AnnotationTree, CorpusEntry, EntryState, NodeId
from toponymy.clusterer_recipe import (
    ClustererRecipe,
    ClustererRecipeError,
    recipe_for,
)
from toponymy.tree_fingerprint import (
    TreeComparison,
    TreeFingerprint,
    compare_fingerprints,
    tree_fingerprint,
)


class ClustererMismatchError(ValueError):
    """The clusterer or the tree is not the one the entry describes."""


def _clusterer_metadata(clusterer: Any) -> Dict[str, str]:
    cls = type(clusterer)
    return {"class": f"{cls.__module__}.{cls.__qualname__}"}


class ClustererEntry(CorpusEntry):
    """A named clusterer, with its recipe, tree fingerprint and a description.

    A new entry made with a clusterer records the clusterer's recipe, if it has one. An
    entry made without one, which is what loading gives, is empty and keeps the recipe,
    fingerprint and metadata it was saved with. ``bind`` checks a clusterer against them
    before it becomes the value, and ``check`` checks a tree.

    Parameters
    ----------
    name : str
        The name of the entry.
    clusterer : Any, optional
        The fitted clusterer. Without one the entry is empty.
    description : str, optional
        A note for people, saved with the entry.
    recipe : ClustererRecipe, optional
        How to make the clusterer again. If a clusterer is given and this is not, it
        is taken from the clusterer, and is None if the clusterer has none.
    fingerprint : TreeFingerprint, optional
        The tree the clusterer made.
    metadata : dict of str to str, optional
        The saved metadata of an entry that is being restored. If a clusterer is given
        and this is not, it is taken from the clusterer.
    """

    # TODO: change this to kind = "model" together with EmbedderEntry
    kind = "corpus"

    def __init__(
        self,
        name: str,
        clusterer: Any = None,
        *,
        description: Optional[str] = None,
        recipe: Optional[ClustererRecipe] = None,
        fingerprint: Optional[TreeFingerprint] = None,
        metadata: Optional[Mapping[str, str]] = None,
    ) -> None:
        super().__init__(name)
        self.description = description
        self.fingerprint = fingerprint
        self.recipe = recipe
        self.metadata: Dict[str, str] = dict(metadata) if metadata is not None else {}
        if clusterer is not None:
            if metadata is None:
                self.metadata = _clusterer_metadata(clusterer)
            if recipe is None:
                self.recipe = recipe_for(clusterer)
            if fingerprint is None and hasattr(clusterer, "cluster_tree_"):
                self.fingerprint = tree_fingerprint(
                    AnnotationTree.from_clusterer(clusterer)
                )
            CorpusEntry.write(self, clusterer)

    @property
    def recipe(self) -> Optional[ClustererRecipe]:
        """How to make the clusterer again, None if that is not known."""
        return self._recipe

    @recipe.setter
    def recipe(self, value: Optional[ClustererRecipe]) -> None:
        if value is not None and not isinstance(value, ClustererRecipe):
            raise TypeError(f"recipe must be a ClustererRecipe, got {type(value)}")
        self._recipe = value

    @property
    def fingerprint(self) -> Optional[TreeFingerprint]:
        """The fingerprint of the tree the clusterer made, None until it has one."""
        return self._fingerprint

    @fingerprint.setter
    def fingerprint(self, value: Optional[TreeFingerprint]) -> None:
        if value is not None and not isinstance(value, TreeFingerprint):
            raise TypeError(f"fingerprint must be a TreeFingerprint, got {type(value)}")
        self._fingerprint = value

    def new_clusterer(self) -> Any:
        """A new, unfitted clusterer made from the recipe.

        It is not bound to the entry: the value is the fitted clusterer, and this one
        has not seen any vectors.

        Raises
        ------
        ClustererRecipeError
            If the entry has no recipe, or its kind is not registered.
        """
        if self._recipe is None:
            raise ClustererRecipeError(
                f"clusterer {self.name!r} has no recipe to make a clusterer from"
            )
        return self._recipe.build()

    def check(
        self,
        tree: AnnotationTree,
        member_indices: Optional[Mapping[NodeId, Any]] = None,
        *,
        on_mismatch: str = "raise",
    ) -> Optional[TreeComparison]:
        """Check a tree against the fingerprint of the tree this clusterer made.

        Parameters
        ----------
        tree : AnnotationTree
            The tree to check.
        member_indices : mapping of NodeId to array-like, optional
            The positions of each node's objects, for every node. Without them only
            the layer sizes and the structure are compared.
        on_mismatch : {"raise", "warn"}, optional
            What to do if the tree differs. "raise" raises ``ClustererMismatchError``
            and "warn" warns.

        Returns
        -------
        TreeComparison or None
            The outcome, None if the entry has no fingerprint to check against.
        """
        if on_mismatch not in ("raise", "warn"):
            raise ValueError(
                f"on_mismatch must be 'raise' or 'warn', got {on_mismatch!r}"
            )
        if self._fingerprint is None:
            return None
        comparison = compare_fingerprints(
            self._fingerprint, tree_fingerprint(tree, member_indices)
        )
        if not comparison.compatible:
            self._report(
                f"the tree is not the one clusterer {self.name!r} made: "
                f"{comparison.reason}",
                on_mismatch,
            )
        return comparison

    def bind(
        self, clusterer: Any, *, on_mismatch: str = "raise"
    ) -> Optional[TreeComparison]:
        """Make ``clusterer`` the value, after checking it against the entry.

        The clusterer's recipe has to be the entry's, if both have one. A fitted
        clusterer's tree is also compared with the fingerprint, by layer sizes and
        structure. If the entry has no recipe or fingerprint yet, the clusterer's
        become the entry's.

        Parameters
        ----------
        clusterer : Any
            A clusterer.
        on_mismatch : {"raise", "warn"}, optional
            What to do if it does not match. "raise" raises ``ClustererMismatchError``
            and leaves the entry as it was. "warn" warns and binds it anyway.

        Returns
        -------
        TreeComparison or None
            The outcome of the tree check, None if there was nothing to compare.
        """
        if on_mismatch not in ("raise", "warn"):
            raise ValueError(
                f"on_mismatch must be 'raise' or 'warn', got {on_mismatch!r}"
            )
        recipe = recipe_for(clusterer)
        if self._recipe is not None and recipe is not None and recipe != self._recipe:
            if recipe.kind != self._recipe.kind:
                message = (
                    f"clusterer {self.name!r} was made as {self._recipe.kind!r} but "
                    f"this is {recipe.kind!r}"
                )
            else:
                changed = sorted(
                    key
                    for key in set(recipe.params) | set(self._recipe.params)
                    if recipe.params.get(key) != self._recipe.params.get(key)
                )
                message = (
                    f"clusterer {self.name!r} was made with other settings: {changed}"
                )
            self._report(message, on_mismatch)
        comparison = None
        if hasattr(clusterer, "cluster_tree_"):
            tree = AnnotationTree.from_clusterer(clusterer)
            if self._fingerprint is None:
                self._fingerprint = tree_fingerprint(tree)
            else:
                comparison = self.check(tree, on_mismatch=on_mismatch)
        if self._recipe is None:
            self._recipe = recipe
        self.metadata = self.metadata or _clusterer_metadata(clusterer)
        CorpusEntry.write(self, clusterer)
        return comparison

    def write(self, value: Any) -> None:
        """Bind ``value`` as the clusterer, checking it like ``bind`` does."""
        self.bind(value)

    @staticmethod
    def _report(message: str, on_mismatch: str) -> None:
        if on_mismatch == "raise":
            raise ClustererMismatchError(message)
        warnings.warn(message, stacklevel=3)

    def to_dict(self) -> Dict[str, Any]:
        """The JSON-serialisable parts of the entry. The clusterer is not among them."""
        return {
            "name": self.name,
            "description": self.description,
            "metadata": dict(self.metadata),
            "recipe": None if self._recipe is None else self._recipe.to_dict(),
            "fingerprint": (
                None if self._fingerprint is None else self._fingerprint.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClustererEntry":
        """An empty entry that remembers what ``to_dict`` saved."""
        recipe, fingerprint = data.get("recipe"), data.get("fingerprint")
        return cls(
            data["name"],
            description=data.get("description"),
            recipe=None if recipe is None else ClustererRecipe.from_dict(recipe),
            fingerprint=(
                None if fingerprint is None else TreeFingerprint.from_dict(fingerprint)
            ),
            metadata=data.get("metadata") or {},
        )

    def __repr__(self) -> str:
        kind = None if self._recipe is None else self._recipe.kind
        detail = f", kind={kind!r}" if kind else ""
        state = self.state.value if isinstance(self.state, EntryState) else self.state
        return f"ClustererEntry(name={self.name!r}, state={state}{detail})"
