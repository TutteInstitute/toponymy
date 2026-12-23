"""A fingerprint of a cluster tree, to tell whether two trees are the same.

A saved store holds a tree and annotations over it. If it is loaded, or run again, against
a tree that is not the one the annotations were made for, the annotations no longer
belong to the nodes they sit on. The fingerprint records the layer sizes, a hash of the
tree's structure and, if the members of each node are known, a hash of those, so a
mismatch is found without keeping the tree.

It is cheap to compute, never holds the objects or their vectors, and does not depend on
the order in which clusters or members were found.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from toponymy.annotation import AnnotationTree, NodeId

FINGERPRINT_VERSION = 1


def _structure_hash(tree: AnnotationTree) -> str:
    top = sorted(node for node in tree.nodes if tree.parent(node) is None)
    edges = [[list(tree.root), [list(node) for node in top]]]
    for node in tree.nodes:
        children = tree.children(node)
        if children:
            edges.append([list(node), [list(child) for child in sorted(children)]])
    return hashlib.sha256(json.dumps(edges).encode()).hexdigest()


def _members_hash(tree: AnnotationTree, member_indices: Mapping[NodeId, Any]) -> str:
    missing = [node for node in tree.nodes if node not in member_indices]
    if missing:
        raise ValueError(
            f"member indices are missing for {len(missing)} of {len(tree)} nodes, "
            f"for example {missing[0]}"
        )
    digest = hashlib.sha256()
    for node in tree.nodes:
        members = np.sort(np.asarray(member_indices[node], dtype=np.int64))
        digest.update(f"{node.layer},{node.cluster}:{len(members)}:".encode())
        digest.update(members.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class TreeFingerprint:
    """What identifies a cluster tree.

    Attributes
    ----------
    layer_sizes : tuple of int
        The number of clusters in each layer, from the bottom.
    structure : str
        A hash of the tree's edges, including the root.
    members : str or None
        A hash of each node's member indices, or None if they were not known.
    """

    layer_sizes: Tuple[int, ...]
    structure: str
    members: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": FINGERPRINT_VERSION,
            "layer_sizes": list(self.layer_sizes),
            "structure": self.structure,
            "members": self.members,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TreeFingerprint":
        if data.get("version") != FINGERPRINT_VERSION:
            raise ValueError(
                f"unsupported tree fingerprint version {data.get('version')!r}"
            )
        return cls(
            tuple(int(size) for size in data["layer_sizes"]),
            data["structure"],
            data.get("members"),
        )


@dataclass(frozen=True)
class TreeComparison:
    """The outcome of comparing two fingerprints.

    Attributes
    ----------
    compatible : bool
        Whether the trees are the same, as far as the fingerprints can tell.
    reason : str
        What differs, or a short summary if nothing does.
    differences : tuple of str
        Which parts differ: "layer sizes", "tree structure" or "cluster members".
    members_compared : bool
        Whether the members were compared; they are not unless both fingerprints
        have them.
    """

    compatible: bool
    reason: str
    differences: Tuple[str, ...]
    members_compared: bool


def tree_fingerprint(
    tree: AnnotationTree,
    member_indices: Optional[Mapping[NodeId, Any]] = None,
) -> TreeFingerprint:
    """The fingerprint of a tree.

    Parameters
    ----------
    tree : AnnotationTree
        The tree.
    member_indices : mapping of NodeId to array-like, optional
        The positions of each node's objects in the corpus, for every node of the
        tree. Their order does not matter. Without them the fingerprint has no
        members hash.

    Raises
    ------
    ValueError
        If ``member_indices`` is missing a node of the tree.
    """
    sizes = tuple(len(tree.layer(layer)) for layer in tree.layer_ids)
    members = None if member_indices is None else _members_hash(tree, member_indices)
    return TreeFingerprint(sizes, _structure_hash(tree), members)


def compare_fingerprints(
    expected: TreeFingerprint, actual: TreeFingerprint
) -> TreeComparison:
    """Compare a saved fingerprint with the fingerprint of the tree in hand."""
    differences = []
    details = []
    if expected.layer_sizes != actual.layer_sizes:
        differences.append("layer sizes")
        details.append(
            f"layer sizes {list(expected.layer_sizes)} became {list(actual.layer_sizes)}"
        )
    if expected.structure != actual.structure:
        differences.append("tree structure")
        details.append("the edges of the tree differ")
    compared = expected.members is not None and actual.members is not None
    if compared and expected.members != actual.members:
        differences.append("cluster members")
        details.append("the objects in the clusters differ")
    if differences:
        return TreeComparison(False, "; ".join(details), tuple(differences), compared)
    summary = "same tree" + ("" if compared else " (members not compared)")
    return TreeComparison(True, summary, (), compared)
