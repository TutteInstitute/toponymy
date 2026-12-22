from __future__ import annotations
from typing import TYPE_CHECKING, Generic
from abc import abstractmethod
from types import MappingProxyType
import asyncio

from concurrent.futures import ThreadPoolExecutor

if TYPE_CHECKING:
    from typing_extensions import Self

from dataclasses import dataclass

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Protocol,
    runtime_checkable,
    Sequence,
    Tuple,
    TypeVar,
)
from collections.abc import (
    Iterator,
    Mapping,
    MutableMapping,
    Sequence as SequenceABC,
)

from collections import defaultdict
from enum import Enum
from warnings import warn

import numpy as np
from sklearn.exceptions import NotFittedError

from toponymy._utils import run_async

T = TypeVar("T")

_RESERVED = {
    "annotate",
    "aannotate",
    "produce",
    "aproduce",
    "inputs",
    "optional_inputs",
    "outputs",
    "input_specs",
    "output_spec",
}


def call_method(annotator, method, *args):
    if method in _RESERVED or not callable(getattr(annotator, method, None)):
        raise AttributeError(f"annotator has no usable method {method!r}")
    return getattr(annotator, method)(*args)


class NotAvailable(Exception):
    """Raised by InputSpec.gather when the value doesn't exist for this unit."""


class NodeId(NamedTuple):
    layer: int
    cluster: int

    def __repr__(self):
        return f"NodeId({self.layer}, {self.cluster})"

    def __str__(self):
        return str(tuple(self))


@runtime_checkable
class _HasClusterAnnotationTree(Protocol):
    """Anything exposing a cluster_tree_."""

    @property
    def cluster_tree_(self) -> Mapping: ...


def _members_by_cluster(
    labels: np.ndarray, cluster_ids: Sequence[int]
) -> dict[int, np.ndarray]:
    """Positions of the objects in each of cluster_ids, in increasing order."""
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    ids = np.asarray(cluster_ids)
    starts = np.searchsorted(sorted_labels, ids, side="left")
    stops = np.searchsorted(sorted_labels, ids, side="right")
    return {int(c): order[a:b] for c, a, b in zip(ids, starts, stops)}


def _check_clusterer_inputs(
    clusterer: Any,
    objects: Iterable[Any] | None,
    object_vectors: np.ndarray | None,
) -> tuple[AnnotationTree, list[np.ndarray], list[Any] | None, np.ndarray | None]:
    """Validate the inputs of Store.from_clusterer.

    Returns the tree, each layer's labels, and the objects and vectors as a list
    and a 2-D array (or None).
    """
    missing = [
        a for a in ("cluster_tree_", "cluster_layers_") if not hasattr(clusterer, a)
    ]
    if missing:
        raise NotFittedError(f"clusterer is missing {missing}; fit it first")

    tree = AnnotationTree.from_clusterer(clusterer)
    layers = clusterer.cluster_layers_
    if len(layers) != tree.n_layers:
        raise ValueError(
            f"the clusterer has {len(layers)} cluster layers but its tree has "
            f"{tree.n_layers}"
        )

    labels_by_layer = [np.asarray(layer.cluster_labels) for layer in layers]
    n_objects = labels_by_layer[0].shape[0]
    for layer_id, labels in enumerate(labels_by_layer):
        if labels.shape[0] != n_objects:
            raise ValueError(
                f"layer {layer_id} has {labels.shape[0]} labels "
                f"but layer 0 has {n_objects}"
            )
        cluster_ids = [node.cluster for node in tree.layer(layer_id)]
        unknown = np.setdiff1d(labels[labels >= 0], cluster_ids)
        if unknown.size:
            raise ValueError(
                f"layer {layer_id} has labels not in the tree: {unknown.tolist()}"
            )

    object_list = None if objects is None else list(objects)
    if object_list is not None and len(object_list) != n_objects:
        raise ValueError(
            f"got {len(object_list)} objects for {n_objects} cluster labels"
        )

    vectors = None if object_vectors is None else np.asarray(object_vectors)
    if vectors is not None and (vectors.ndim != 2 or vectors.shape[0] != n_objects):
        raise ValueError(
            f"expected {n_objects} object vectors in a 2-dimensional "
            f"array, got shape {vectors.shape}"
        )

    return tree, labels_by_layer, object_list, vectors


class InvalidAnnotationTree(ValueError):
    """Raised when the input mapping is not a single well-formed tree."""


class AnnotationTree:
    """Read-only navigation over a hierarchical cluster tree.

    Takes a  {parent: [children]} dict (or Mapping more generally)
    of the edges representing a cluster tree and allows it to be navigated.

    Node ids are (layer, cluster) pairs.

    Here are the assumptions about the cluster tree that must hold.

    * There is exactly one root node.
    * Every non-root node has exactly one parent.
    * Edges may span more than one layer.
    * The root is a catch-all node, and will not be considered a cluster node or a part of a layer.
    * Layer ids are 0-indexed and there are no empty layers
    * Cluster ids are 0-indexed and the indices are contiguous within each layer
    * A parent is in a higher layer than its children.

    Note: the last two assumptions are for backwards compatibility with the list of lists representations.
    Parameters
    ----------
    cluster_tree : Mapping of parent-child adjacencies
        Parent-to-child adjacency, of the condensed cluster treekeyed by (layer, cluster) pairs.

    Attributes
    ----------
    root : NodeId or None
        The unique node with no parent; None for an empty tree.

    Raises
    ------
    InvalidAnnotationTree
        If `validate` is True and the dict is not a single tree: a node
        with more than one parent, more than one root, or a cycle.

    Examples
    --------
    >>> cluster_tree = {(1, 0): [(0, 0)],
    ...         (1, 1): [(0, 1)],
    ...         (1, 2): [(0, 7), (0, 6), (0, 5)],
    ...         (1, 3): [(0, 4)],
    ...         (2, 0): [(1, 0), (1, 1), (1, 2), (1, 3), (0, 2), (0, 3)]}
    >>> tree = AnnotationTree(cluster_tree)
    >>> len(tree)
    13
    >>> tree.root
    NodeId(2, 0)
    >>> tree.n_layers
    2
    >>> tree.root.layer, tree.root.cluster
    (2, 0)
    """

    def __init__(
        self,
        cluster_tree: Dict[NodeId, Iterable[NodeId]],
        *,
        validate: bool = True,
    ) -> None:

        children_dict: Dict[NodeId, Tuple[NodeId, ...]] = {}
        parent_dict: Dict[NodeId, NodeId] = {}
        nodes: set = set()
        conflicts: List[Tuple[NodeId, NodeId, NodeId]] = []

        if len(cluster_tree) == 0:
            raise InvalidAnnotationTree("Empty cluster tree")

        self._cluster_tree = cluster_tree

        for raw_parent, raw_children in cluster_tree.items():
            parent_node = NodeId(*raw_parent)
            child_nodes = sorted(tuple(NodeId(*child) for child in raw_children))
            children_dict[parent_node] = child_nodes
            nodes.add(parent_node)
            for child_node in child_nodes:
                if child_node in parent_dict:
                    conflicts.append((child_node, parent_dict[child_node], parent_node))
                parent_dict[child_node] = parent_node
                nodes.add(child_node)

        inverted = [(c, p) for c, p in parent_dict.items() if c.layer >= p.layer]
        if inverted:
            child, parent = inverted[0]
            raise InvalidAnnotationTree(
                f"{child} must be in a lower layer than its parent {parent}"
            )
        roots = sorted(nodes - parent_dict.keys())

        if conflicts:
            node, first_parent, second_parent = conflicts[0]
            raise InvalidAnnotationTree(
                f"{node} has multiple parents ({first_parent} and {second_parent}); "
                f"{len(conflicts)} conflict(s) total"
            )
        if nodes and not roots:
            raise InvalidAnnotationTree("No root found")
        if len(roots) > 1:
            raise InvalidAnnotationTree(
                f"expected a single root, found multiple roots: {roots}"
            )

        self._root = roots[0]
        self._root_children = children_dict.get(self._root, ())
        self._parent = {
            child: parent
            for child, parent in parent_dict.items()
            if parent not in roots
        }
        self._children = {
            parent: children
            for parent, children in children_dict.items()
            if parent not in roots
        }
        self._set_nodes = frozenset(nodes - set(roots))
        self._sorted_nodes = tuple(sorted(self._set_nodes))

        layers: Dict[int, List[NodeId]] = defaultdict(list)
        for node in self._set_nodes:
            layers[node.layer].append(node)
        self._layers = {
            layer_id: tuple(sorted(layer_nodes))
            for layer_id, layer_nodes in layers.items()
        }

        for layer_id, layer_nodes in self._layers.items():
            cluster_ids = [node.cluster for node in layer_nodes]

            if cluster_ids and cluster_ids[0] != 0:
                raise InvalidAnnotationTree(
                    f"Cluster ids in layer {layer_id} must start at 0, got {cluster_ids[0]}"
                )

            expected = list(range(len(cluster_ids)))
            if cluster_ids != expected:
                raise InvalidAnnotationTree(
                    f"Cluster ids in layer {layer_id} must be contiguous, got {cluster_ids}"
                )

        self._layer_ids = tuple(sorted(self._layers))
        if self._layer_ids[0] != 0:
            raise InvalidAnnotationTree(
                f"Layer ids must start at 0, got {self._layer_ids[0]}"
            )

        if len(self._layer_ids) != max(self._layer_ids) + 1:
            raise InvalidAnnotationTree(
                f"Layer ids must be contiguous, got {self._layer_ids}"
            )

    @classmethod
    def from_clusterer(cls, clusterer: _HasClusterAnnotationTree, **kwargs) -> Self:
        return cls(clusterer.cluster_tree_, **kwargs)

    def __len__(self):
        return len(self._set_nodes)

    def __contains__(self, node: object) -> bool:
        try:
            return node in self._set_nodes
        except TypeError:
            return False

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, AnnotationTree):
            return NotImplemented
        return (
            self._root == other._root
            and self._set_nodes == other._set_nodes
            and self._parent == other._parent
        )

    @property
    def n_layers(self) -> int:
        return len(self._layer_ids)

    @property
    def nodes(self) -> Iterable[NodeId]:
        return self._sorted_nodes

    @property
    def layer_ids(self) -> Iterable[int]:
        return self._layer_ids

    def layer(self, layer_id: int) -> Iterable[NodeId]:
        return self._layers[layer_id]

    def children(self, node: NodeId) -> Iterable[NodeId] | None:
        return self._children.get(node, None)

    def parent(self, node: NodeId) -> NodeId | None:
        return self._parent.get(node, None)

    def check(self, node: NodeId) -> NodeId:
        if not isinstance(node, NodeId):
            try:
                node = NodeId(*node)
            except (TypeError, ValueError):
                raise KeyError(f"Invalid node ID: {node!r}")
        if node not in self._set_nodes:
            raise KeyError(f"Node {node} is not in the annotation tree")
        return node

    def descendants(
        self, node: NodeId, depth: Optional[int] = None
    ) -> Iterable[NodeId]:
        """
        Return descendants of a node within a certain depth.

        Parameters
        ----------
        node : NodeId
            Node whose descendants to return.
        depth : int or None
            Maximum number of edges to traverse downward.
            - None: traverse all reachable descendants
            - 0: return no descendants
            - k>0: include descendants up to k edges away

        Returns
        -------
        Iterable[NodeId]
        """
        if depth is not None and depth < 0:
            raise ValueError("depth must be >= 0 or None")

        if depth == 0:
            return []

        result: List[NodeId] = []
        frontier: List[NodeId] = [NodeId(*node)]
        remaining_depth = depth

        while frontier and (remaining_depth is None or remaining_depth > 0):
            next_frontier: List[NodeId] = []
            for parent in frontier:
                child_nodes = self._children.get(parent, ())
                result.extend(child_nodes)
                next_frontier.extend(child_nodes)
            frontier = next_frontier
            if remaining_depth is not None:
                remaining_depth -= 1

        return result


class EntryState(Enum):
    EMPTY = "empty"
    COMPUTED = "computed"
    FAILED = "failed"


class BaseAnnotation(Mapping[NodeId, T]):
    """Common read interface for annotations over one AnnotationTree.

    For every node in the tree:

    - ``states`` has an entry for that node.
    - ``node in annotation`` is equivalent to its state being COMPUTED.
    - ``annotation[node]`` succeeds if and only if its state is COMPUTED.
    - Iteration yields computed nodes in tree order.

    ``computed(nodes)`` returns the computed values for the requested nodes,
    skipping nodes that are not computed. It raises KeyError if a requested
    node is not in the tree.

    This is a common read interface, not an immutability guarantee.
    Implementations may expose mutation APIs, and returned values may be
    mutable.
    """

    name: str
    tree: AnnotationTree
    kind = "annotation"

    @property
    @abstractmethod
    def states(self) -> Mapping[NodeId, EntryState]:
        """The state of every node in the tree."""

    @abstractmethod
    def __getitem__(self, node: NodeId) -> T:
        """Return the value at a computed node; raise KeyError otherwise."""

    def __contains__(self, node: object) -> bool:
        """Return whether the node is in the tree and computed."""
        try:
            node = self.tree.check(node)
        except (KeyError, TypeError):
            return False
        return self.states[node] is EntryState.COMPUTED

    def __iter__(self) -> Iterator[NodeId]:
        """Iterate over computed nodes in tree order."""
        states = self.states
        return (node for node in self.tree.nodes if states[node] is EntryState.COMPUTED)

    def __len__(self) -> int:
        """Return the number of computed nodes."""
        return sum(1 for _ in self)

    def computed(
        self,
        nodes: Iterable[NodeId] | None = None,
    ) -> dict[NodeId, T]:
        """Return values for computed nodes.

        Parameters
        ----------
        nodes : iterable of NodeId, optional
            Nodes to include. If omitted, consider the whole tree. Nodes
            that are not computed are skipped.

        Returns
        -------
        dict
            Mapping from computed node IDs to their values.

        Raises
        ------
        KeyError
            If any requested node is not in the tree.
        """
        if nodes is None:
            return {node: self[node] for node in self}

        states = self.states
        checked = (self.tree.check(node) for node in nodes)
        return {
            node: self[node] for node in checked if states[node] is EntryState.COMPUTED
        }

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"{len(self)}/{len(self.tree)} computed)"
        )

    def __eq__(self, other: object) -> bool:
        """Annotations compare by identity.

        Mapping's value-based equality can fail when values are NumPy arrays.
        """
        return self is other

    __hash__ = object.__hash__


class Annotation(BaseAnnotation[T], MutableMapping[NodeId, T]):
    """A conventional writable annotation.

    Values are stored directly and returned directly.
    """

    def __init__(self, name: str, tree: AnnotationTree):
        self.name = name
        self.tree = tree

        self._values: dict[NodeId, T] = {}
        self._states: dict[NodeId, EntryState] = {
            node: EntryState.EMPTY for node in tree.nodes
        }
        self._states_view = MappingProxyType(self._states)

    def __getitem__(self, node: NodeId) -> T:
        node = self.tree.check(node)
        return self._values[node]

    def __setitem__(self, node: NodeId, value: T) -> None:
        node = self.tree.check(node)
        self._values[node] = value
        self._states[node] = EntryState.COMPUTED

    def __delitem__(self, node: NodeId) -> None:
        """Delete a computed value and reset its state to EMPTY.

        Raises
        ------
        KeyError
            If the node is not in the tree or has no computed value.
        """
        node = self.tree.check(node)
        if node not in self._values:
            raise KeyError(node)

        del self._values[node]
        self._states[node] = EntryState.EMPTY

    @property
    def states(self) -> Mapping[NodeId, EntryState]:
        """A live, read-only view of the state of every node."""
        return self._states_view

    def fail(self, node: NodeId) -> None:
        """Discard any computed value and mark the node FAILED."""
        node = self.tree.check(node)
        self._values.pop(node, None)
        self._states[node] = EntryState.FAILED

    def reset(self, node: NodeId) -> None:
        """Discard any computed value and reset the node to EMPTY."""
        node = self.tree.check(node)
        self._values.pop(node, None)
        self._states[node] = EntryState.EMPTY

    def computed(
        self,
        nodes: Iterable[NodeId] | None = None,
    ) -> dict[NodeId, T]:
        """Return computed values, skipping nodes that are not computed."""
        if nodes is None:
            return {node: self._values[node] for node in self}

        checked = (self.tree.check(node) for node in nodes)
        return {node: self._values[node] for node in checked if node in self._values}

    @classmethod
    def from_layered_list(
        cls,
        name: str,
        tree: AnnotationTree,
        layered_list: list[list[T]],
    ) -> Self:
        """Create an annotation from a layer-indexed list of values."""
        annotation = cls(name, tree)

        for node in tree.nodes:
            try:
                annotation[node] = layered_list[node.layer][node.cluster]
            except IndexError:
                raise IndexError(
                    f"Layered list does not contain a value for node {node}"
                ) from None

        return annotation

    def to_layered_list(self) -> list[list[T]]:
        """Return values as a list indexed by layer and cluster."""
        if not all(state is EntryState.COMPUTED for state in self._states.values()):
            raise ValueError("Not all nodes have computed values")

        return [
            [self._values[node] for node in self.tree.layer(layer_id)]
            for layer_id in self.tree.layer_ids
        ]


class IndexedAnnotation(BaseAnnotation[SequenceABC[Any] | np.ndarray]):
    """An annotation whose node values are selections from shared data.

    Each computed node stores indices into one shared backing collection.
    Reading a node materializes the values at the selected indices.

    The backing collection is shared by default. For NumPy arrays, pass
    ``copy=True`` to create an independent copy. Lists are shallow-copied
    when constructing the annotation; tuples are retained. The objects
    referenced by a sequence or an object-dtype array are not deep-copied.

    Indices preserve their supplied order and duplicates. They are stored
    as independent, read-only NumPy integer arrays.

    Membership is changed with ``set_indices``. Use
    ``check_layer_partitions`` to validate that each layer is a partial
    partition of the backing data.
    """

    def __init__(
        self,
        name: str,
        indices: (
            Annotation[Sequence[int] | np.ndarray]
            | Mapping[NodeId, Sequence[int] | np.ndarray]
        ),
        data: SequenceABC[Any] | np.ndarray,
        *,
        tree: AnnotationTree | None = None,
        copy: bool = False,
        check_partition: bool = False,
    ):
        """Build an IndexedAnnotation from per-node indices and shared data.

        Parameters
        ----------
        name : str
            Annotation name.
        indices : Annotation or mapping
            Per-node indices. If an Annotation is supplied, its tree is
            used. A plain mapping requires ``tree``.
        data : sequence or ndarray
            Shared backing collection.
        tree : AnnotationTree, optional
            Required when ``indices`` is a plain mapping.
        copy : bool, default=False
            If True, copy NumPy backing data. Lists are shallow-copied
            regardless of this setting.
        check_partition : bool, default=False
            If True, check that each layer is a partial partition: an index
            may appear at most once in a layer. Indices may be absent, for
            example because they are from noise points.


        Raises
        ------
        TypeError
            If ``indices`` is not an Annotation or mapping, or if a plain
            mapping is supplied without ``tree``.
        ValueError
            If the tree differs from the Annotation's tree, an index is
            invalid, or the requested partition check fails.

        Notes
        -----
        The partition check runs at the end of construction. Later calls to
        ``set_indices`` can invalidate the partition; call
        ``check_layer_partitions`` again when needed.
        """
        if isinstance(indices, Annotation):
            if tree is not None and tree is not indices.tree:
                raise ValueError("tree differs from the tree of indices")
            tree = indices.tree
            source = indices.computed()

        elif isinstance(indices, IndexedAnnotation):
            raise TypeError("indices cannot be an IndexedAnnotation of indices")

        elif isinstance(indices, Mapping):
            if tree is None:
                raise TypeError("tree is required when indices is a plain mapping")
            source = indices

        else:
            raise TypeError(
                "indices must be an Annotation or a mapping of nodes to indices"
            )

        assert tree is not None

        self.name = name
        self.tree = tree

        # Prepare the backing data.
        if isinstance(data, np.ndarray):
            if data.ndim == 0:
                raise ValueError("data must have at least one dimension")
            backing_data = np.array(data, copy=True) if copy else data

        elif isinstance(data, (str, bytes)) or not isinstance(data, SequenceABC):
            raise TypeError("data must be a Python sequence or a NumPy array")

        elif isinstance(data, list):
            # shallow-copy lists
            backing_data = list(data)

        elif isinstance(data, tuple):
            backing_data = data

        else:
            backing_data = data
            if copy:
                try:
                    backing_data = type(data)(data)
                except (TypeError, ValueError):
                    backing_data = list(data)

        self._data = backing_data

        self._indices: Annotation[np.ndarray] = Annotation(
            f"{name}.indices",
            tree,
        )

        for node, node_indices in source.items():
            self.set_indices(node, node_indices)

        if check_partition:
            self.check_layer_partitions()

    @property
    def states(self) -> Mapping[NodeId, EntryState]:
        """The state of every node in the tree."""
        return self._indices.states

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(
        self,
        node: NodeId,
    ) -> SequenceABC[Any] | np.ndarray:
        """Return the value selected by the node's indices.

        The selected collection is materialized on each read. For NumPy
        arrays, this is an advanced-indexing copy. For Python sequences,
        a new selected sequence is constructed where practical.

        For object-dtype arrays and sequences, the selected elements still
        refer to the original Python objects.

        Raises
        ------
        KeyError
            If the node is not in the tree or is not computed.
        """
        node = self.tree.check(node)
        node_indices = self._indices[node]

        if isinstance(self._data, np.ndarray):
            return self._data[node_indices]

        selected = [self._data[int(index)] for index in node_indices]

        if isinstance(self._data, list):
            return selected

        if isinstance(self._data, tuple):
            return tuple(selected)

        try:
            return type(self._data)(selected)
        except (TypeError, ValueError):
            return selected

    @property
    def indexed_data(self) -> SequenceABC[Any] | np.ndarray:
        """The shared backing collection.

        For NumPy arrays, return a read-only view. This prevents ordinary
        writes through this view, but does not prevent modification through
        another reference to the original array.

        For Python sequences, return the underlying collection directly,
        not a defensive copy. Callers are responsible for treating it as
        read-only. In particular, do not add, remove, or reorder elements:
        doing so can invalidate the indices stored by this annotation.
        Replacing elements changes the values subsequently returned for
        every node whose indices select those positions.
        """
        if isinstance(self._data, np.ndarray):
            view = self._data.view()
            view.flags.writeable = False
            return view

        return self._data

    def indices_of(self, node: NodeId) -> np.ndarray:
        """Return a read-only view of the indices stored for a node."""
        node = self.tree.check(node)
        indices = self._indices[node]
        view = indices.view()
        view.flags.writeable = False
        return view

    def set_indices(
        self,
        node: NodeId,
        indices: Sequence[int] | np.ndarray,
    ) -> None:
        """Set a node's indices and mark it COMPUTED.

        Indices are copied, validated, and stored as a read-only integer
        array. Their order and duplicates are preserved.

        Note: This method does not revalidate layer partitions.
        """
        node = self.tree.check(node)

        # Validate and normalize the input indices into a read-only 1D integer array.
        if isinstance(indices, np.ndarray):
            arr = np.asarray(indices)
            if not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"indices must be integers, got dtype {arr.dtype}")
        else:
            if isinstance(indices, (str, bytes)) or not isinstance(
                indices, SequenceABC
            ):
                raise TypeError(
                    "indices must be a sequence of integers or a NumPy array"
                )

            # Reject bools explicitly, including mixed sequences such as
            # [True, 2], which NumPy might otherwise coerce to an integer dtype.
            if any(isinstance(value, (bool, np.bool_)) for value in indices):
                raise ValueError("indices must be integers, not booleans")

            if len(indices) == 0:
                arr = np.asarray([], dtype=np.intp)
            else:
                arr = np.asarray(indices)
            if arr.size and not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(f"indices must be integers, got dtype {arr.dtype}")

        if arr.ndim != 1:
            raise ValueError(f"indices must be 1-dimensional, got shape {arr.shape}")

        if arr.size:
            if np.any(arr < 0) or np.any(arr >= len(self._data)):
                raise ValueError(
                    f"indices must be in [0, {len(self._data)}), "
                    f"got range [{arr.min()}, {arr.max()}]"
                )

        normalized = np.array(arr, dtype=np.intp, copy=True)
        normalized.flags.writeable = False
        self._indices[node] = normalized

    def fail(self, node: NodeId) -> None:
        """Discard a node's indices and mark it FAILED."""
        self._indices.fail(node)

    def reset(self, node: NodeId) -> None:
        """Discard a node's indices and reset it to EMPTY."""
        self._indices.reset(node)

    def __delitem__(self, node: NodeId) -> None:
        """
        Discard a node's indices and reset it to EMPTY.
        Raises
        ------
        KeyError
            If the node is not computed
        """
        del self._indices[node]

    def check_layer_partitions(self) -> None:
        """Check that each layer is a partial partition of the backing data.

        Each index may appear at most once in a layer, including repeated
        occurrences within the indices of a single node. Indices may be
        absent, for example because they are noise points.

        Raises
        ------
        ValueError
            If an index appears more than once in a layer.
        """

        for layer_id in self.tree.layer_ids:
            nodes = [
                node for node in self.tree.layer(layer_id) if node in self._indices
            ]
            if not nodes:
                continue

            counts = np.bincount(
                np.concatenate([self._indices[node] for node in nodes]),
                minlength=len(self._data),
            )
            repeated = np.flatnonzero(counts > 1)

            if not repeated.size:
                continue

            shown = repeated[:10]
            found_in: dict[int, list[NodeId]] = {int(index): [] for index in shown}

            for node in nodes:
                node_indices = self._indices[node]
                overlap = np.intersect1d(
                    shown,
                    node_indices,
                    assume_unique=False,
                )
                for index in overlap:
                    found_in[int(index)].append(node)

            details = "; ".join(
                f"index {index} in {', '.join(str(node) for node in where)}"
                for index, where in found_in.items()
            )
            more = (
                f" (showing {len(shown)} of {repeated.size})"
                if repeated.size > len(shown)
                else ""
            )

            raise ValueError(
                f"layer {layer_id}: indices appear more than once" f"{more}: {details}"
            )


_NO_VALUE = object()


class CorpusEntry(Generic[T]):
    """One named value for the whole corpus, with one state.

    An entry starts EMPTY, or COMPUTED if made with a value. Writing a value
    makes it COMPUTED, replacing any earlier value; ``fail`` discards the
    value and marks it FAILED; ``reset`` discards it and returns it to EMPTY.
    """

    kind = "corpus"

    def __init__(self, name: str, value: Any = _NO_VALUE) -> None:
        self.name = name
        self._value: Any = None
        self._state = EntryState.EMPTY
        self._failure_reason: str | None = None
        if value is not _NO_VALUE:
            self.write(value)

    @property
    def state(self) -> EntryState:
        return self._state

    @property
    def failure_reason(self) -> str | None:
        """Why the entry failed, or None if it isn't FAILED."""
        return self._failure_reason

    @property
    def value(self) -> T:
        """The value; raises KeyError unless the entry is COMPUTED."""
        if self._state is not EntryState.COMPUTED:
            raise KeyError(f"corpus entry {self.name!r} is {self._state.value}")
        return self._value

    def write(self, value: T) -> None:
        """Store ``value`` and mark the entry COMPUTED."""
        self._value = value
        self._state = EntryState.COMPUTED
        self._failure_reason = None

    def fail(self, reason: str | None = None) -> None:
        """Discard any value and mark the entry FAILED, recording ``reason``."""
        self._value = None
        self._state = EntryState.FAILED
        self._failure_reason = reason

    def reset(self) -> None:
        """Discard any value and return the entry to EMPTY."""
        self._value = None
        self._state = EntryState.EMPTY
        self._failure_reason = None

    def __repr__(self) -> str:
        return f"CorpusEntry(name={self.name!r}, state={self._state.value})"


class Store(Mapping[str, Any]):
    """Annotations and corpus entries by name, for one tree.

    An entry is either an annotation, with a value for each node of the tree,
    or a corpus entry, with one value for the whole corpus. All entries share
    one set of names. ``store[name]`` and ``store.name`` return the entry
    itself: the annotation, or the corpus entry, whose value is
    ``entry.value``.

    The collection interface is read-only; entries are added through ``add``.
    The node views (``node``, ``node_states``, ``nodes``, ``layer``) cover
    annotations only.
    """

    def __init__(
        self,
        tree: AnnotationTree,
        entries: Iterable[BaseAnnotation[Any] | CorpusEntry[Any]] = (),
    ):
        self.tree = tree
        self._entries: dict[str, BaseAnnotation[Any] | CorpusEntry[Any]] = {}
        for entry in entries:
            self.add(entry)

    @classmethod
    def from_clusterer(
        cls,
        clusterer: Any,
        objects: Iterable[Any] | None = None,
        object_vectors: np.ndarray | None = None,
        copy_vectors: bool = False,
    ) -> Self:
        """Build a store from a fitted clusterer.

        The store always holds the clusterer's tree, ``cluster_object_indices``,
        the positions of each node's objects in the corpus, and
        ``relative_height``, how high each node's layer is, from 0 (bottom) to
        1 (top). It adds:

        - ``cluster_centroid``, if ``object_vectors`` is given: the mean of each
          node's vectors;
        - ``cluster_objects``, if ``objects`` is given;
        - ``cluster_object_vectors``, if ``object_vectors`` is given.
        - ``objects``, a corpus entry holding the objects, if ``objects`` is given;

        ``cluster_objects`` and ``cluster_object_vectors`` are indexed
        annotations backed by shared collections. Their per-node values are
        materialized when read, avoiding duplicated storage across layers.

        Object references are preserved; object instances are not copied.
        NumPy vector data is shared by default. If the original vector array
        is modified after construction, the indexed vectors reflect those
        changes, but the already-computed centroids do not. Use
        ``copy_vectors=True`` when an independent
        backing array is required.

        Parameters
        ----------
        clusterer : Clusterer
            A fitted clusterer with a ``cluster_tree_`` and ``cluster_layers_``. Each
            layer provides ``cluster_labels``, one label per object.
        objects : Iterable, optional
            The corpus objects (strings, images, ...), in the order the clusterer was
            fitted on.
        object_vectors : array-like of shape (n_objects, n_dimensions), optional
            One vector per object, in the same order.

        Returns
        -------
        Store
            A store bound to a new ``AnnotationTree`` built from the clusterer.

        Raises
        ------
        NotFittedError
            If the clusterer has no ``cluster_tree_`` or ``cluster_layers_``.
        InvalidAnnotationTree
            If the clusterer's tree is not valid, for example if cluster ids are not
            contiguous from 0 in every layer.
        ValueError
            If the layers, labels, objects or vectors do not agree with
            each other or with the tree.

        Notes
        -----
        Noise points (label -1) belong to no cluster, so they appear in no node.

        The centroid of a node with no objects is NaN, not zero as in the legacy
        ``centroids_from_labels``, so that a mistake shows up instead of looking like
        a real point.
        """
        tree, labels_by_layer, objects, object_vectors = _check_clusterer_inputs(
            clusterer, objects, object_vectors
        )
        members_by_layer = [
            _members_by_cluster(labels, [node.cluster for node in tree.layer(layer_id)])
            for layer_id, labels in enumerate(labels_by_layer)
        ]

        indices = Annotation("cluster_object_indices", tree)
        for node in tree.nodes:
            indices[node] = members_by_layer[node.layer][node.cluster]

        height = Annotation("relative_height", tree)
        for node in tree.nodes:
            height[node] = node.layer / max(tree.n_layers - 1, 1)

        annotations: list[BaseAnnotation[Any]] = [indices, height]

        if objects is not None:
            cluster_objects = IndexedAnnotation(
                "cluster_objects",
                indices,
                objects,
                check_partition=True,
            )
            annotations.append(cluster_objects)

        if object_vectors is not None:
            centroids = Annotation("cluster_centroid", tree)

            cluster_vectors = IndexedAnnotation(
                "cluster_object_vectors",
                indices,
                object_vectors,
                copy=copy_vectors,
                check_partition=True,
            )

            for node in tree.nodes:
                members = members_by_layer[node.layer][node.cluster]
                vectors = object_vectors[members]

                # NaN, not zero, for an empty cluster.
                centroids[node] = (
                    vectors.mean(axis=0, dtype=np.float64)
                    if len(members)
                    else np.full(vectors.shape[1], np.nan)
                )

            annotations.extend([centroids, cluster_vectors])

        entries: list[BaseAnnotation[Any] | CorpusEntry[Any]] = list(annotations)
        if objects is not None:
            entries.append(CorpusEntry("objects", objects))
        return cls(tree, entries)

    def __getitem__(self, name: str) -> BaseAnnotation[Any] | CorpusEntry[Any]:
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __getattr__(self, name: str) -> BaseAnnotation[Any] | CorpusEntry[Any]:
        """
        Return the annotation with the given name as an attribute.

        Raises AttributeError if the annotation does not exist.
        """
        # Called only after normal attribute lookup fails.
        entries = self.__dict__.get("_entries", {})

        try:
            return entries[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__} has no entry or attribute {name!r}"
            ) from None

    def _check_addable(
        self,
        name: str,
        *,
        replace: bool = False,
    ) -> None:
        """Validate that an entry with this name can be added."""
        if name in self._entries and not replace:
            raise ValueError(
                f"entry {name!r} is already in the store; "
                "pass replace=True to replace it"
            )

        if hasattr(type(self), name) or name in self.__dict__:
            raise ValueError(
                f"entry name {name!r} collides with an attribute "
                f"of {type(self).__name__}; use store[{name!r}]"
            )

    def add(
        self,
        entry: BaseAnnotation[Any] | CorpusEntry[Any],
        *,
        replace: bool = False,
    ) -> None:
        """Add an annotation or a corpus entry under its name.

        Raises
        ------
        TypeError
            If ``entry`` is neither, or would replace an entry of the other kind.
        ValueError
            If an annotation is bound to a different tree, or the name is taken
            without ``replace`` or collides with an attribute of the store.
        """
        if isinstance(entry, BaseAnnotation):
            if entry.tree is not self.tree:
                raise ValueError(
                    f"annotation {entry.name!r} is bound to a different tree"
                )
        elif not isinstance(entry, CorpusEntry):
            raise TypeError("entry must be a BaseAnnotation or a CorpusEntry")

        name = entry.name
        self._check_addable(name, replace=replace)
        current = self._entries.get(name)
        if current is not None and current.kind != entry.kind:
            raise TypeError(
                f"entry {name!r} is of kind {current.kind!r} and can't be "
                f"replaced by an entry of kind {entry.kind!r}"
            )
        self._entries[name] = entry

    def add_embedder(
        self,
        name: str,
        model: Any,
        description: str | None = None,
        *,
        replace: bool = False,
        threshold: float | None = None,
        on_mismatch: str = "raise",
    ) -> Any:
        """Add an embedder, anything with ``encode``, as an ``EmbedderEntry``.

        The entry records the model's signature, facts about it that are safe to
        save, and the description. If the store already holds an empty embedder of
        this name, one left by a load, the model is checked against the saved
        signature and bound to it instead; ``threshold`` and ``on_mismatch`` apply
        to that check. See ``EmbedderEntry.bind``.

        Returns
        -------
        EmbedderEntry
            The entry now in the store.

        Raises
        ------
        EmbedderMismatchError
            If the model does not match the saved signature and ``on_mismatch`` is
            "raise".
        ValueError
            If the name is taken without ``replace`` or collides with an attribute
            of the store.
        """
        from toponymy.embedder_entry import EmbedderEntry
        from toponymy.embedder_signature import DEFAULT_THRESHOLD

        current = self._entries.get(name)
        if (
            isinstance(current, EmbedderEntry)
            and current.state is EntryState.EMPTY
            and not replace
        ):
            current.bind(
                model,
                threshold=DEFAULT_THRESHOLD if threshold is None else threshold,
                on_mismatch=on_mismatch,
            )
            if description is not None:
                current.description = description
            return current

        # Fail before the model is embedded if the name can't be used
        self._check_addable(name, replace=replace)
        entry = EmbedderEntry(name, model, description=description)
        self.add(entry, replace=replace)
        return entry

    def _annotation_items(self) -> Iterator[tuple[str, BaseAnnotation[Any]]]:
        return (
            (name, entry)
            for name, entry in self._entries.items()
            if isinstance(entry, BaseAnnotation)
        )

    def node(self, node: NodeId) -> dict[str, Any]:
        """Return computed annotation values for one node."""
        node = self.tree.check(node)

        return {
            name: annotation[node]
            for name, annotation in self._annotation_items()
            if annotation.states[node] is EntryState.COMPUTED
        }

    def node_states(self, node: NodeId) -> dict[str, EntryState]:
        """Return the state of every annotation for one node."""
        node = self.tree.check(node)

        return {
            name: annotation.states[node]
            for name, annotation in self._annotation_items()
        }

    def nodes(
        self,
        nodes: Iterable[NodeId],
    ) -> dict[NodeId, dict[str, Any]]:
        return {self.tree.check(node): self.node(node) for node in nodes}

    def layer(self, layer_id: int) -> dict[NodeId, dict[str, Any]]:
        return self.nodes(self.tree.layer(layer_id))

    def __repr__(self) -> str:
        cls = type(self).__name__
        if not self._entries:
            return f"{cls}(empty)"
        total = len(self.tree)
        parts = ", ".join(
            (
                f"{name}[{len(entry)}/{total}]"
                if isinstance(entry, BaseAnnotation)
                else f"{name}[{entry.state.value}]"
            )
            for name, entry in self._entries.items()
        )
        return f"{cls}({parts})"

    # How notebooks group the entries; anything not listed is a result
    _DISPLAY_GROUPS = {
        "Models": ("llm", "embedder"),
        "Data": ("objects", "cluster_objects", "cluster_object_vectors"),
        "Clusters": ("cluster_object_indices", "cluster_centroid", "relative_height"),
    }

    def _repr_pretty_(self, p, cycle):
        """The grouped, multi-line display used by notebooks."""

        def status(entry):
            if isinstance(entry, BaseAnnotation):
                return f"{len(entry)}/{len(self.tree)}"
            return entry.state.value

        listed = {name for names in self._DISPLAY_GROUPS.values() for name in names}
        groups = {
            "Results": [name for name in self._entries if name not in listed],
            **{
                title: [name for name in names if name in self._entries]
                for title, names in self._DISPLAY_GROUPS.items()
            },
        }
        width = max(map(len, self._entries), default=0) + 4
        lines = [
            f"{type(self).__name__}: {len(self.tree)} nodes "
            f"in {self.tree.n_layers} layers"
        ]
        for title, names in groups.items():
            if names:
                lines += ["", title]
                lines += [
                    f"    {name:<{width}}{status(self._entries[name])}"
                    for name in names
                ]
        p.text("\n".join(lines))


class Order(Enum):
    BOTTOM_UP = "bottom-up"
    TOP_DOWN = "top-down"


class ExecutionStrategy(Protocol):
    def group_units(
        self,
        units: Sequence[Any],
    ) -> Iterable[Sequence[Any]]: ...


class SequentialExecutionStrategy:
    def group_units(self, units):
        return ([unit] for unit in units)


class LayerExecutionStrategy:
    def __init__(self, order):
        self.order = order

    def group_units(self, units):
        groups = {}

        for unit in units:
            layer = unit.layer
            groups.setdefault(layer, []).append(unit)

        layers = sorted(groups)
        if self.order is Order.TOP_DOWN:
            layers.reverse()

        return [groups[layer] for layer in layers]


@runtime_checkable
class Annotator(Protocol):
    """Structural contract for an annotation algorithm.

    An annotator declares which annotations it reads and writes, and how each
    input is consumed. ``Executor.run`` gathers the inputs for each unit, calls
    ``annotate`` and writes the returned values to the output annotations.
    Annotators are duck-typed: any object with these attributes works; no base
    class is needed.

    Attributes
    ----------
    inputs : Sequence[str]
        Names of the input annotations, passed to ``annotate`` as keyword arguments.
        Each must exist in the store, otherwise the run raises ``KeyError``, and be
        computed for a unit, otherwise that unit is recorded as failed.
    outputs : Sequence[str]
        Names of the annotations ``annotate`` produces.

    input_specs : str, InputSpec or Mapping, optional
        How each input is read. A string naming an input spec (such as ``"node"``)
        or an ``InputSpec`` instance applies to every name in ``inputs`` and
        ``optional_inputs``; a mapping gives one for each of those names.
        Defaults to ``"node"``.
    output_spec : str or OutputSpec, optional
        How outputs are written: ``"node"`` (one value per node) or
        ``"multinode"`` (one mapping of node to value for each group), or an
        ``OutputSpec`` instance. Defaults to ``"node"``.
    execution_mode : str
        ``"sync"`` (the default) calls ``annotate``; ``"async"`` calls
        ``aannotate``. An annotator may define both.

    The following are not declared on the protocol because they can be omitted:

    optional_inputs : Sequence[str]
        Input names passed to ``annotate`` only when the annotation exists in the
        store and is computed for the unit.
    role : str or None
        What the annotator is for, ``None`` if omitted. ``"exemplar"`` marks an annotator
        that selects exemplars; ``Toponymy`` gives one with an unset ``null_topic``
        the mean embedding vector.


    Notes
    -----
    An input spec given by a name (a string) or an ``InputSpec`` instance. Use an instance to set
    options such as ``source`` and ``from_output`` (read an output of the same run).

    - ``"node"``: the annotation's value at the unit.
    - ``"descendants"``: a mapping of the computed values of the unit's descendants,
      run bottom-up when they are outputs of the same run.
    - ``"multinode"``: a mapping of the values for the nodes in a group of nodes.
      ``MultiNodeInput(groups=name)`` names an annotator method that returns the
      groups; without ``groups`` it is gathered over another input's groups.
    - ``"layer"``: a mapping of the values for the selected nodes of a layer, with
      one ``annotate`` call per layer. See ``LayerInput``.
    - ``"corpus"``: the whole value of a corpus entry. It's a ``RunInput``: read
      once per run, the same for every unit, whatever nodes the run selects.
    """

    inputs: Sequence[str]
    outputs: Sequence[str]
    input_specs: Any = "node"
    output_spec: Any = "node"
    execution_mode: str = "sync"
    execution_strategy: ExecutionStrategy = SequentialExecutionStrategy()

    def annotate(
        self,
        unit: Any,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        """Compute the output values for one unit.

        Parameters
        ----------
        unit : NodeId or tuple of NodeId
            The node being annotated, or the group of nodes for a multinode
            annotator.
        **kwargs
            One value for each name in ``inputs``, as selected by its input kind.
            Optional inputs are left out when they are not available.

        Returns
        -------
        Mapping[str, Any]
            A value for each name in ``outputs`` and no others, otherwise the run
            raises ``ValueError``. For a ``"multinode"`` output, each value is a
            mapping from node to value over the nodes in ``unit``; a node left out
            of it is marked failed.

        Notes
        -----
        An exception raised here marks the unit's outputs as failed and is recorded
        in the failures that ``Executor.run`` returns. The run then continues.
        """
        ...


@runtime_checkable
class Producer(Protocol):
    """Structural contract for a producer of corpus entries.

    A producer writes corpus entries, one value for the whole corpus per output.
    ``Executor.run`` reads its inputs once, calls ``produce`` once and writes the
    returned values. Like annotators, producers are duck-typed; the executor
    tells them apart by method: ``produce`` or ``aproduce`` for a producer,
    ``annotate`` or ``aannotate`` for an annotator.

    Attributes
    ----------
    inputs : Sequence[str]
        Names of the entries passed to ``produce`` as keyword arguments.
    outputs : Sequence[str]
        Names of the corpus entries ``produce`` writes. A producer can't read an
        entry it writes.

    The following can be omitted:

    optional_inputs : Sequence[str]
        Inputs passed only when the entry exists and its value is available.
    input_specs : str, RunInput or Mapping
        A string naming a run input spec or a ``RunInput`` instance, applied to
        every input, or a mapping from each name in ``inputs`` and
        ``optional_inputs`` to one. Defaults to ``"corpus"``.
    execution_mode : str
        ``"sync"`` (the default) calls ``produce``; ``"async"`` calls
        ``aproduce``. A producer may define both.

    A producer has no ``output_spec``: it always writes corpus entries.
    """

    inputs: Sequence[str]
    outputs: Sequence[str]

    def produce(self, **kwargs: Any) -> Mapping[str, Any]:
        """Return a value for each name in ``outputs`` and no others.

        Otherwise the run raises ``ValueError`` and writes nothing. An exception
        raised here marks every output FAILED; ``Executor.run`` returns the
        failures as ``{store name: reason}``.
        """
        ...


@dataclass
class UnitOutcome:
    unit: Any
    result: Any = None
    error: Exception | None = None


class Runner:
    def __init__(self, max_concurrency: int = 1):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")

        self.max_concurrency = max_concurrency

    def run(self, units, invoke):
        def capture(unit):
            try:
                return UnitOutcome(unit, result=invoke(unit))
            except Exception as error:
                return UnitOutcome(unit, error=error)

        if self.max_concurrency == 1:
            return [capture(unit) for unit in units]

        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            return list(pool.map(capture, units))

    async def arun(self, units, invoke):
        async def capture(unit):
            try:
                return UnitOutcome(
                    unit,
                    result=await invoke(unit),
                )
            except Exception as error:
                return UnitOutcome(unit, error=error)

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def bounded_invoke(unit):
            async with semaphore:
                return await capture(unit)

        return await asyncio.gather(*(bounded_invoke(unit) for unit in units))


class InputSpec:
    """Base of every input spec: which entry an input reads and how it's wired.

    A ``UnitInput`` is read for each unit; a ``RunInput`` once per run.
    """

    source = None
    from_output = None
    entry_kind = "annotation"
    # Whether this input may read an entry its run writes. Only an input that
    # never reads the unit's own nodes (such as descendants) should allow it,
    # since otherwise it would read the values being overwritten.
    can_read_run_outputs = False


class UnitInput(InputSpec):
    """An input read for each unit; its value can depend on the unit.

    ``prepare`` runs once per run, ``units`` can define the units, and
    ``gather`` returns the value for one unit. An input reading this run's
    outputs (``from_output``) is neither prepared nor asked for units, since
    this run's values only exist while its units run.
    """

    @property
    def required_order(self):
        return None

    def prepare(self, annotator, annotation, nodes):
        """Execute once per run, before any annotate(). Good for once-per-run precomputations
        by the annotator needs. For example, computing a needed aggregate statistic or
        figuring out what the units need to be, as required for disambiguation."""
        return None

    def units(self, annotator, annotation, nodes, prepared):
        """Return the units, that is, groups of nodes each .annotate() will be called on,
        if this spec defines the units, else None. The executor takes the unit to be a node if None.
        """
        return None

    def gather(self, annotation, unit, prepared):
        """Return the kwarg values per unit."""
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class GroupedInputSpec(UnitInput):
    """Base for inputs gathered over a group of nodes.

    ``gather`` returns a mapping of node to value over the group, and raises
    ``NotAvailable`` if any node of the group is not computed.

    The groups come from whichever input of the run defines units. A subclass
    defines them by implementing ``units``.
    """

    source: Optional[str] = None
    from_output: Optional[str] = None

    def gather(self, annotation, unit, prepared):
        values = annotation.computed(nodes=unit)
        if len(values) != len(unit):
            missing = [node for node in unit if node not in values]
            raise NotAvailable(f"{annotation.name!r} is not computed for {missing}")
        return values


@dataclass(frozen=True)
class NodeInput(UnitInput):
    source: Optional[str] = None
    from_output: Optional[str] = None

    def gather(self, annotation, unit, prepared):
        state = annotation.states[unit]
        if getattr(state, "value", state) != EntryState.COMPUTED.value:
            raise NotAvailable(f"{annotation.name!r} is not computed for {unit}")
        return annotation[unit]


@dataclass(frozen=True)
class DescendantsInput(UnitInput):
    depth: Optional[int] = None
    source: Optional[str] = None
    from_output: Optional[str] = None
    can_read_run_outputs = True

    @property
    def required_order(self):
        return Order.BOTTOM_UP if self.from_output is not None else None

    def gather(self, annotation, unit, prepared):
        below = annotation.tree.descendants(unit, depth=self.depth)
        return annotation.computed(nodes=below)


@dataclass(frozen=True)
class LayerInput(GroupedInputSpec):
    """Annotate the selected nodes of each layer together, with one annotate call per layer.

    Each unit is the selected nodes of one layer.

    With ``require_complete=True``, every layer with a selected node must be selected
    in full, otherwise the run raises ValueError. Use it for annotators whose results
    depend on the other nodes of the layer.
    """

    require_complete: bool = False

    def units(self, annotator, annotation, nodes, prepared):
        tree, selected = annotation.tree, set(nodes)
        groups = []
        for layer_id in sorted({node.layer for node in selected}):
            layer = tuple(tree.layer(layer_id))
            if self.require_complete and not selected.issuperset(layer):
                raise ValueError(
                    f"layer {layer_id} is only partly selected, but "
                    f"{type(annotator).__name__} needs whole layers; "
                    f"run the whole layer instead"
                )
            groups.append(tuple(node for node in layer if node in selected))
        return groups


@dataclass(frozen=True)
class MultiNodeInput(GroupedInputSpec):
    """Annotate groups of nodes together, with one ``annotate`` call for each group.

    ``groups`` names an annotator method. It is called once per run with a mapping of
    node to value for the selected nodes whose value for this input is computed, and
    returns the groups: an iterable of tuples of nodes. Groups must not overlap and
    must stay within the selected nodes. A selected node without a computed value is
    in no group, so it is not run and is not reported as a failure. Without
    ``groups``, the input is gathered over the groups another input defines.

    The executor sorts the nodes of each group, so ``annotate`` may receive a group in
    a different order than ``groups`` returned it. For this input, ``annotate`` also
    receives a mapping of node to value for the nodes of the group; if any of them is
    not computed, the input is not available. With a ``"multinode"`` output,
    ``annotate`` returns a mapping of node to value for nodes of the group; a node
    outside the group raises ``ValueError`` and a node left out is marked failed.
    """

    groups: Optional[str] = None

    def units(self, annotator, annotation, nodes, prepared):
        if self.groups is None:
            return None
        return call_method(annotator, self.groups, annotation.computed(nodes))


@dataclass(frozen=True, kw_only=True)
class GroupDescendantsInput(GroupedInputSpec):
    """Gather, for each node of a group, the computed values of its descendants.

    ``annotate`` receives a mapping of node to ``{descendant: value}``, within
    ``depth`` edges as for ``AnnotationTree.descendants``. Descendants without a
    computed value are left out, so the input is always available.

    It can read an entry its run writes, seeing the values written so far: a
    node's descendants never include the node itself. Within a group, though, a
    descendant can be another node of the same group, whose value is also being
    written. Groups of a single layer, such as those from ``LayerInput``, can't
    contain one, since descendants are always in lower layers.
    """

    can_read_run_outputs = True
    depth: Optional[int] = None

    def gather(self, annotation, unit, prepared):
        tree = annotation.tree
        return {
            node: annotation.computed(nodes=tree.descendants(node, depth=self.depth))
            for node in unit
        }


@dataclass(frozen=True)
class PrepareMethodNodeInput(UnitInput):
    """Pass every unit the value an annotator method computes once per run.

    The method receives the computed values of the selected nodes, so the value
    depends on the node selection. That's why this is a per-unit input rather
    than a ``RunInput``, which always reads the whole entry.
    """

    method: str
    source: Optional[str] = None
    from_output: Optional[str] = None

    def prepare(self, annotator, annotation, nodes):
        return call_method(annotator, self.method, annotation.computed(nodes))

    def gather(self, annotation, unit, prepared):
        return prepared


class RunInput(InputSpec):
    """An input read once per run, with the same value for every unit.

    A run is one execution of one source. ``read`` receives the whole entry,
    whatever nodes the run selects, and returns the value passed to the source.
    Every unit of an annotator receives the same object, so treat it as
    read-only: a mutation is seen by every later unit. ``read`` raises
    ``NotAvailable`` when the value doesn't exist. For a required input the
    run then doesn't happen (``InputNotAvailable``); an optional input is left
    out.

    A run input is read before anything is written, so it can't use
    ``from_output``.
    """

    def read(self, entry):
        raise NotImplementedError


@dataclass(frozen=True)
class CorpusInput(RunInput):
    """Read the whole value of a corpus entry."""

    entry_kind = "corpus"
    source: Optional[str] = None

    def read(self, entry):
        if entry.state is not EntryState.COMPUTED:
            raise NotAvailable(f"{entry.name!r} is {entry.state.value}")
        return entry.value


class AnnotationInput(RunInput):
    """Read an annotation's values, once per run: for every node of the given
    layers, or of the whole tree if ``layers`` is None.

    The value is a mapping of node to value. Unlike ``LayerInput``, which makes
    each layer a unit (one call per layer, over the selected nodes), this reads
    whole layers whatever nodes are selected, so producers can depend on
    annotations.

    Not available unless every node read is computed. A layer missing from the
    tree raises ``ValueError``.

    Parameters
    ----------
    layers : iterable of int, optional
        The layers to read. If None (the default), every node of the tree.
    source : str, optional
        The store name to read, if not the input's own name.
    """

    def __init__(self, layers=None, source=None):
        self.layers = None if layers is None else tuple(layers)
        self.source = source

    def read(self, entry):
        tree = entry.tree
        if self.layers is None:
            nodes = list(tree.nodes)
        else:
            unknown = [layer for layer in self.layers if layer not in tree.layer_ids]
            if unknown:
                raise ValueError(
                    f"{entry.name!r} can't be read for layers {unknown}: the tree "
                    f"has layers {list(tree.layer_ids)}"
                )
            nodes = [node for layer in self.layers for node in tree.layer(layer)]
        values = entry.computed(nodes)
        if len(values) != len(nodes):
            missing = [node for node in nodes if node not in values]
            raise NotAvailable(f"{entry.name!r} is not computed for {missing}")
        return values


class InputNotAvailable(RuntimeError):
    """A required run input's entry exists but its value isn't available, so the
    run didn't happen.

    Nothing was written. (A required input whose entry isn't in the store at all
    raises ``KeyError`` when the run is planned.) ``source`` is the annotator or
    producer, ``input`` the input's name, ``entry`` the store name it reads, and
    ``state`` that entry's state, or None when the entry has no single state (an
    annotation).
    """

    def __init__(self, source, input, entry, state):
        self.source, self.input, self.entry, self.state = source, input, entry, state
        condition = "isn't available" if state is None else f"is {state.value}"
        super().__init__(
            f"{type(source).__name__} didn't run: required input {input!r} "
            f"reads {entry!r}, which {condition}"
        )


class OutputSpec:
    """Base of every output spec: how an annotator's results are written."""


@dataclass(frozen=True)
class NodeOutput(OutputSpec):
    def write(self, annotation, unit, value):
        """Write the value at the node; return () since no node is left without one."""
        annotation[unit] = value
        return ()

    def fail(self, annotation, unit, keep_computed=False):
        """Mark the node failed, unless ``keep_computed`` and it already has a value."""
        if not (keep_computed and annotation.states[unit] is EntryState.COMPUTED):
            annotation.fail(unit)


@dataclass(frozen=True)
class MultiNodeOutput(OutputSpec):
    def write(self, annotation, unit, values):
        """Write the values for nodes of the group; return the nodes left without one."""
        for node in values:
            if node not in unit:
                raise ValueError(
                    f"{annotation.name!r} got {node}, which is outside {unit}"
                )
        for node, value in values.items():
            annotation[node] = value
        return tuple(node for node in unit if node not in values)

    def fail(self, annotation, unit, keep_computed=False):
        """Mark each node failed, except, with ``keep_computed``, those with a value."""
        for node in unit:
            if not (keep_computed and annotation.states[node] is EntryState.COMPUTED):
                annotation.fail(node)


INPUT_SPECS = {
    "node": NodeInput,
    "descendants": DescendantsInput,
    "layer": LayerInput,
    "multinode": MultiNodeInput,
    "prepare_method": PrepareMethodNodeInput,
    "corpus": CorpusInput,
}
OUTPUT_SPECS = {
    "node": NodeOutput,
    "multinode": MultiNodeOutput,
}

_REPLACED_CONTRACT_FIELDS = (
    "algorithm_type",
    "algorithm_input_type",
    "algorithm_output_type",
)


def _reject_replaced_contract_fields(source):
    stale = [name for name in _REPLACED_CONTRACT_FIELDS if hasattr(source, name)]
    if stale:
        raise TypeError(
            f"{type(source).__name__} defines {stale}, which were replaced by "
            "input_specs and output_spec"
        )


def _check_source_method(source, mode, sync_method, async_method):
    method, other = (
        (sync_method, async_method) if mode == "sync" else (async_method, sync_method)
    )
    if callable(getattr(source, method, None)):
        return
    hint = ""
    if callable(getattr(source, other, None)):
        wanted = "async" if mode == "sync" else "sync"
        hint = f"; it defines {other}, so set execution_mode = {wanted!r}"
    raise TypeError(
        f"{type(source).__name__} has execution_mode={mode!r} but no "
        f"{method} method{hint}"
    )


def _validate_annotator_contract(annotator, mode):
    missing = [name for name in ("inputs", "outputs") if not hasattr(annotator, name)]
    if missing:
        raise TypeError(f"an annotator needs inputs and outputs; missing {missing}")
    _check_source_method(annotator, mode, "annotate", "aannotate")
    _reject_replaced_contract_fields(annotator)


def _validate_producer_contract(producer, mode):
    missing = [name for name in ("inputs", "outputs") if not hasattr(producer, name)]
    if missing:
        raise TypeError(f"a producer needs inputs and outputs; missing {missing}")
    _check_source_method(producer, mode, "produce", "aproduce")
    _reject_replaced_contract_fields(producer)
    if hasattr(producer, "output_spec"):
        raise TypeError(
            f"{type(producer).__name__} declares output_spec, but a producer "
            "always writes corpus entries; remove it"
        )


def _source_kind(source) -> str:
    """Tell an annotator from a producer by the methods it has."""
    annotates = any(
        callable(getattr(source, m, None)) for m in ("annotate", "aannotate")
    )
    produces = any(callable(getattr(source, m, None)) for m in ("produce", "aproduce"))
    if annotates and produces:
        raise TypeError(
            f"{type(source).__name__} has both annotate and produce methods; "
            "a source is either an annotator or a producer"
        )
    if not (annotates or produces):
        raise TypeError(
            f"{type(source).__name__} is neither an annotator (annotate or "
            "aannotate) nor a producer (produce or aproduce)"
        )
    return "producer" if produces else "annotator"


def _make_input_spec(value):
    if isinstance(value, str):
        try:
            return INPUT_SPECS[value]()
        except KeyError:
            raise ValueError(
                f"unknown input spec {value!r}; expected one of "
                f"{sorted(INPUT_SPECS)} or an InputSpec instance"
            ) from None
    if not isinstance(value, InputSpec):
        raise TypeError(
            "an input spec must be a string or an InputSpec instance, " f"got {value!r}"
        )
    return value


def _parse_input_specs(source, default):
    # check names
    inputs = tuple(source.inputs)
    optional_inputs = tuple(getattr(source, "optional_inputs", ()))
    for label, names in (("inputs", inputs), ("optional_inputs", optional_inputs)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"{label} has duplicate names: {duplicates}")
    both = sorted(set(inputs) & set(optional_inputs))
    if both:
        raise ValueError(f"names in both inputs and optional_inputs: {both}")
    names = inputs + optional_inputs

    input_specs = getattr(source, "input_specs", default)

    if isinstance(input_specs, Mapping):
        missing = sorted(set(names) - set(input_specs))
        unknown = sorted(set(input_specs) - set(names))
        if missing or unknown:
            raise ValueError(
                "input_specs must give one input spec per input; "
                f"missing {missing}, unknown {unknown}"
            )
        specs = {name: _make_input_spec(input_specs[name]) for name in names}
    else:
        specs = {name: _make_input_spec(input_specs) for name in names}

    for name, spec in specs.items():
        if spec.source is not None and spec.from_output is not None:
            raise ValueError(f"input {name!r} can't set both source and from_output")
        if isinstance(spec, RunInput) and spec.from_output is not None:
            raise ValueError(
                f"input {name!r} is a run input, which is read before anything is "
                "written, so it can't use from_output"
            )
    return specs


def _spec_label(spec):
    """The name a spec was likely declared with, e.g. 'node', else its class."""
    for name, cls in INPUT_SPECS.items():
        if type(spec) is cls:
            return repr(name)
    return type(spec).__name__


def parse_annotator_input_specs(annotator):
    """Return ``{input name: input spec}`` from an annotator's ``input_specs``.

    A string or an input spec instance applies to every name in ``inputs`` and
    ``optional_inputs``; a mapping must give one for each of those names. Each
    spec must be a ``UnitInput`` or a ``RunInput``. Defaults to ``"node"``.
    """
    specs = _parse_input_specs(annotator, default="node")
    for name, spec in specs.items():
        if not isinstance(spec, (UnitInput, RunInput)):
            raise TypeError(
                f"input {name!r} has input spec {type(spec).__name__}, which is "
                "neither a UnitInput nor a RunInput"
            )
    return specs


def parse_producer_input_specs(producer):
    """Return ``{input name: RunInput}`` from a producer's ``input_specs``.

    Same forms as for annotators, but every spec must be a ``RunInput``.
    Defaults to ``"corpus"``.
    """
    specs = _parse_input_specs(producer, default="corpus")
    for name, spec in specs.items():
        if not isinstance(spec, RunInput):
            raise TypeError(
                f"producer input {name!r} has input spec {_spec_label(spec)}, "
                "which is read per unit; producers only take run inputs, such "
                "as 'corpus'"
            )
    return specs


def parse_annotator_output_spec(annotator):
    """Return the ``OutputSpec`` from an annotator's ``output_spec``.

    A string (``"node"`` or ``"multinode"``) or an ``OutputSpec`` instance.
    Defaults to ``"node"``.
    """
    output_spec = getattr(annotator, "output_spec", "node")
    if isinstance(output_spec, str):
        try:
            return OUTPUT_SPECS[output_spec]()
        except KeyError:
            raise ValueError(
                f"unknown output spec {output_spec!r}; expected one of "
                f"{sorted(OUTPUT_SPECS)} or an OutputSpec instance"
            ) from None
    if not isinstance(output_spec, OutputSpec):
        raise TypeError(
            "an output spec must be a string or an OutputSpec instance, "
            f"got {output_spec!r}"
        )
    return output_spec


_A_KIND = {"annotation": "an annotation", "corpus": "a corpus entry"}
_KINDS = {"annotation": "annotations", "corpus": "corpus entries"}


def _input_kind_mismatch(source, name, store_name, entry_kind, spec, source_writes):
    """helper for a useful mismatched kind now that there are defaults"""
    defaulted = "" if hasattr(source, "input_specs") else " (the default)"
    message = (
        f"input {name!r} reads {store_name!r}, {_A_KIND[entry_kind]}, but its "
        f"input spec is {_spec_label(spec)}{defaulted}, which reads "
        f"{_KINDS[spec.entry_kind]}"
    )
    if entry_kind == "corpus":
        return message + f"; declare it in input_specs, e.g. {{{name!r}: 'corpus'}}"
    if source_writes == "corpus":
        return message + "; use a run input that reads annotations"
    return message + "; use a spec that reads annotations, such as 'node' or 'layer'"


@dataclass
class AnnotatorRunContext:
    specs: dict  # per-unit input specs
    run_values: dict  # run inputs
    output: Any
    outputs: tuple[str, ...]
    reads_from: dict[str, str]
    writes_to: dict[str, str]
    prepared: dict
    unit_groups: list[list[Any]]
    required_inputs: set[str]
    keeps_previous: set[str]


@dataclass
class ProducerRunContext:
    inputs: dict  # run inputs, read once
    outputs: tuple[str, ...]
    writes_to: dict[str, str]


class Executor:
    """Runs annotators and producers against a store.

    An annotator writes annotations, one unit at a time; a producer writes
    corpus entries, once per run. ``run`` tells them apart by method.
    """

    def __init__(self, store: Store, runner: Runner = None):
        self.store = store
        self.runner = runner or Runner()

    @property
    def tree(self) -> AnnotationTree:
        return self.store.tree

    def _read_run_inputs(self, source, specs, reads_from, required_inputs):
        """Read each run input once.

        Raises ``InputNotAvailable`` for a required input whose value isn't
        available; an optional one is left out.
        """
        values = {}
        for name, spec in specs.items():
            entry = self.store[reads_from[name]]
            try:
                values[name] = spec.read(entry)
            except NotAvailable as error:
                if name in required_inputs:
                    raise InputNotAvailable(
                        source, name, reads_from[name], getattr(entry, "state", None)
                    ) from error
        return values

    def _resolve_wiring(
        self,
        source,
        specs,
        *,
        output_kind: str,
        input_names: Mapping[str, str] | None,
        output_names: Mapping[str, str] | None,
    ):
        """Map a source's inputs and outputs to store names, and check them.

        Returns the specs to read, without the optional inputs missing from the
        store; ``reads_from`` and ``writes_to``, from the source's names to store
        names; and the output names not yet in the store, which the caller adds
        as the kind of entry its source writes, once preparation succeeds.

        An input may read an entry the run also writes only if its spec has
        ``can_read_run_outputs = True``, such as descendants; it then sees the
        values written so far. Inputs reading by name and through ``from_output``
        are treated alike.
        """
        inputs = tuple(source.inputs)
        optional_inputs = tuple(getattr(source, "optional_inputs", ()))
        outputs = tuple(source.outputs)
        input_names = dict(input_names or {})
        output_names = dict(output_names or {})

        duplicates = sorted({name for name in outputs if outputs.count(name) > 1})
        if duplicates:
            raise ValueError(f"outputs has duplicate names: {duplicates}")

        unknown = set(output_names) - set(outputs)
        if unknown:
            raise ValueError(f"output_names has unknown outputs: {sorted(unknown)}")
        writes_to = {name: output_names.get(name, name) for name in outputs}
        if len(set(writes_to.values())) != len(writes_to):
            raise ValueError(f"two outputs write to the same entry: {writes_to}")
        written = set(writes_to.values())

        unknown = set(input_names) - set(specs)
        if unknown:
            raise ValueError(f"input_names has unknown inputs: {sorted(unknown)}")
        reads_from = {}
        for name, spec in specs.items():
            if spec.from_output is None:
                reads_from[name] = input_names.get(name, spec.source or name)
            elif name in input_names:
                raise ValueError(
                    f"input {name!r} reads from an output; rewire the output instead"
                )
            elif spec.from_output not in writes_to:
                raise ValueError(
                    f"input {name!r} reads from unknown output {spec.from_output!r}"
                )
            else:
                reads_from[name] = writes_to[spec.from_output]

        for name, spec in specs.items():
            if reads_from[name] in written and not spec.can_read_run_outputs:
                raise ValueError(
                    f"input {name!r} reads {reads_from[name]!r}, which this run "
                    f"also writes, but {type(spec).__name__} can't read the run's "
                    "outputs; only an input with can_read_run_outputs = True, "
                    "such as descendants, can"
                )

        # An entry this run creates has the kind its source writes.
        def kind_of(store_name):
            entry = self.store.get(store_name)
            if entry is not None:
                return entry.kind
            return output_kind if store_name in written else None

        for name, spec in specs.items():
            kind = kind_of(reads_from[name])
            if kind is not None and kind != spec.entry_kind:
                raise TypeError(
                    _input_kind_mismatch(
                        source, name, reads_from[name], kind, spec, output_kind
                    )
                )

        available = set(self.store) | written
        missing_required = sorted(
            {reads_from[name] for name in inputs if reads_from[name] not in available}
        )
        if missing_required:
            raise KeyError(f"missing input entries: {missing_required}")

        missing_optional = [
            name for name in optional_inputs if reads_from[name] not in available
        ]
        if missing_optional:
            explicit = sorted(
                {reads_from[name] for name in missing_optional if name in input_names}
            )
            if explicit:
                warn(
                    "missing explicitly-wired optional input entries will be "
                    f"ignored: {explicit}"
                )
            specs = {
                name: spec
                for name, spec in specs.items()
                if name not in missing_optional
            }

        writers = "annotators" if output_kind == "annotation" else "producers"
        new_outputs = []
        for store_name in writes_to.values():
            entry = self.store.get(store_name)
            if entry is None:
                self.store._check_addable(store_name)
                new_outputs.append(store_name)
            elif entry.kind != output_kind:
                raise TypeError(
                    f"output {store_name!r} is {_A_KIND[entry.kind]}, but "
                    f"{writers} write {_KINDS[output_kind]}"
                )
            elif isinstance(entry, IndexedAnnotation):
                raise TypeError(
                    f"output annotation {store_name!r} must not be an "
                    "IndexedAnnotation"
                )

        return specs, reads_from, writes_to, new_outputs

    def _is_incomplete(self, unit, store_names):
        nodes = (unit,) if isinstance(unit, NodeId) else unit
        return any(
            name not in self.store
            or self.store[name].states[node] is not EntryState.COMPUTED
            for name in store_names
            for node in nodes
        )

    def _check_partly_seeded(self, source, writes_to, new_outputs):
        """Raise if running would overwrite values that were put in the store."""

        def has_values(entry):
            if isinstance(entry, BaseAnnotation):
                return len(entry) > 0
            return entry.state is EntryState.COMPUTED

        seeded = [
            name
            for name in writes_to.values()
            if name in self.store and has_values(self.store[name])
        ]
        if new_outputs and seeded:
            raise ValueError(
                f"the store has {seeded} but not {new_outputs}; running "
                f"{type(source).__name__} would overwrite them"
            )

    def _prepare_annotator_run(
        self,
        annotator: Annotator,
        mode: str,
        *,
        nodes: Iterable[NodeId] | None = None,
        input_names: Mapping[str, str] | None = None,
        output_names: Mapping[str, str] | None = None,
        rerun: str = "incomplete",
    ) -> AnnotatorRunContext:

        _validate_annotator_contract(annotator, mode)
        specs = parse_annotator_input_specs(annotator)
        output = parse_annotator_output_spec(annotator)
        specs, reads_from, writes_to, new_outputs = self._resolve_wiring(
            annotator,
            specs,
            output_kind="annotation",
            input_names=input_names,
            output_names=output_names,
        )
        if rerun == "incomplete":
            self._check_partly_seeded(annotator, writes_to, new_outputs)

        run_specs = {
            input_name: spec
            for input_name, spec in specs.items()
            if isinstance(spec, RunInput)
        }
        unit_specs = {
            input_name: spec
            for input_name, spec in specs.items()
            if not isinstance(spec, RunInput)
        }
        written = set(writes_to.values())
        during_run = {name for name in unit_specs if reads_from[name] in written}
        for name, spec in unit_specs.items():
            defines_units_or_prepares = isinstance(
                spec, (LayerInput, PrepareMethodNodeInput)
            ) or (isinstance(spec, MultiNodeInput) and spec.groups is not None)
            if spec.from_output is not None and defines_units_or_prepares:
                raise ValueError(
                    f"input {name!r} reads this run's output {spec.from_output!r}, "
                    f"so it can't define units or be prepared "
                    f"({type(spec).__name__}); this run's values only exist "
                    "while its units run"
                )
        required_inputs = set(annotator.inputs)

        # Read once, before anything else. A required run input that isn't
        # available raises InputNotAvailable, leaving the store untouched.
        run_values = self._read_run_inputs(
            annotator, run_specs, reads_from, required_inputs
        )

        selected_nodes = (
            self.tree.nodes
            if nodes is None
            else tuple(self.tree.check(node) for node in nodes)
        )

        # Inputs reading this run's outputs are neither prepared nor asked for
        # units: this run's values only exist while its units run.
        # Note that prepare runs on the subset of nodes to be run on the
        # annotator, which might not be the behaviour expected for some of the
        # preparation steps. Will adapt this later as needed.
        pre_run_specs = {
            input_name: spec
            for input_name, spec in unit_specs.items()
            if input_name not in during_run
        }
        prepared = {name: None for name in unit_specs}
        for name, spec in pre_run_specs.items():
            prepared[name] = spec.prepare(
                annotator, self.store[reads_from[name]], selected_nodes
            )

        selected = set(selected_nodes)
        unit_sources = [
            groups
            for name, spec in pre_run_specs.items()
            if (
                groups := spec.units(
                    annotator,
                    self.store[reads_from[name]],
                    selected_nodes,
                    prepared[name],
                )
            )
            is not None
        ]
        if len(unit_sources) > 1:
            raise ValueError("only one input may define the units")
        if unit_sources and isinstance(output, NodeOutput):
            raise ValueError(
                "an input groups nodes into units, so output_spec must be "
                "'multinode', not 'node'"
            )
        if unit_sources:
            seen, result = set(), []
            for group in unit_sources[0]:
                group = tuple(sorted(self.tree.check(n) for n in group))
                if not selected.issuperset(group):
                    raise ValueError(f"group {group} has nodes outside the selection")
                if seen.intersection(group):
                    raise ValueError(f"group {group} overlaps another group")
                seen.update(group)
                result.append(group)
            units = sorted(result)
        elif isinstance(output, NodeOutput):
            grouped = [
                name
                for name, spec in unit_specs.items()
                if isinstance(spec, GroupedInputSpec)
            ]
            if grouped:
                raise ValueError(
                    f"inputs {grouped} are gathered over groups, but no input defines them"
                )
            units = selected_nodes
        else:
            raise ValueError("a multinode annotator needs an input that defines groups")

        if rerun == "incomplete":
            units = [u for u in units if self._is_incomplete(u, writes_to.values())]

        strategy = getattr(
            annotator,
            "execution_strategy",
            SequentialExecutionStrategy(),
        )
        unit_groups = [list(group) for group in strategy.group_units(units)]

        written_annotations = set(writes_to.values())
        for name, spec in unit_specs.items():
            if reads_from[name] not in written_annotations:
                continue

            required_order = spec.required_order
            strategy_order = getattr(strategy, "order", None)

            if (
                required_order is not None
                and strategy_order is not None
                and strategy_order is not required_order
            ):
                warn(
                    f"input {name!r} reads from an annotation produced in this run "
                    f"and requires {required_order.value} execution, but the "
                    f"strategy specifies {strategy_order.value}. "
                    "Input values may be unavailable."
                )

        keeps_previous = {reads_from[name] for name in during_run}

        # Created last, so a run rejected during preparation leaves the store
        # untouched.
        for store_name in new_outputs:
            self.store.add(Annotation(store_name, self.tree))

        return AnnotatorRunContext(
            specs=unit_specs,
            run_values=run_values,
            output=output,
            outputs=tuple(annotator.outputs),
            reads_from=reads_from,
            writes_to=writes_to,
            prepared=prepared,
            unit_groups=unit_groups,
            required_inputs=required_inputs,
            keeps_previous=keeps_previous,
        )

    def _prepare_producer_run(
        self,
        producer: Producer,
        mode: str,
        *,
        nodes: Iterable[NodeId] | None,
        input_names: Mapping[str, str] | None,
        output_names: Mapping[str, str] | None,
        rerun: str = "incomplete",
    ) -> ProducerRunContext | None:
        """The run's context, or None if there is nothing to do."""
        if nodes is not None:
            raise ValueError(
                f"{type(producer).__name__} is a producer, which runs once for "
                "the whole corpus; it takes no nodes"
            )
        _validate_producer_contract(producer, mode)
        specs = parse_producer_input_specs(producer)
        specs, reads_from, writes_to, new_outputs = self._resolve_wiring(
            producer,
            specs,
            output_kind="corpus",
            input_names=input_names,
            output_names=output_names,
        )
        if rerun == "incomplete":
            if not new_outputs and all(
                self.store[name].state is EntryState.COMPUTED
                for name in writes_to.values()
            ):
                return None
            self._check_partly_seeded(producer, writes_to, new_outputs)
        inputs = self._read_run_inputs(
            producer, specs, reads_from, set(producer.inputs)
        )
        for store_name in new_outputs:
            self.store.add(CorpusEntry(store_name))

        return ProducerRunContext(
            inputs=inputs,
            outputs=tuple(producer.outputs),
            writes_to=writes_to,
        )

    def _gather_unit_inputs(self, context, unit):
        kwargs = {}
        for name, spec in context.specs.items():
            try:
                kwargs[name] = spec.gather(
                    self.store[context.reads_from[name]],
                    unit,
                    context.prepared[name],
                )
            except NotAvailable as e:
                if name in context.required_inputs:
                    raise e
        return kwargs

    def _inputs_for_unit(self, context, unit):
        """The run inputs, read once, and the per-unit inputs gathered for ``unit``."""
        return {**context.run_values, **self._gather_unit_inputs(context, unit)}

    def _fail_unit(self, context, unit, error, failures):
        ## XXX for debugging. Remove later or use it with verbose.
        # import traceback
        # traceback.print_exception(
        #     type(error),
        #     error,
        #     error.__traceback__,
        # )

        for store_name in context.writes_to.values():
            context.output.fail(
                self.store[store_name],
                unit,
                keep_computed=store_name in context.keeps_previous,
            )
        failures[unit] = f"{type(error).__name__}: {error}"

    def _write_unit_result(self, context, unit, result, failures):
        if set(result) != set(context.outputs):
            raise ValueError(
                f"expected outputs {context.outputs!r}, got {tuple(result)!r}"
            )
        for name, value in result.items():
            store_name = context.writes_to[name]
            missing = context.output.write(self.store[store_name], unit, value)
            if missing:
                context.output.fail(
                    self.store[store_name],
                    missing,
                    keep_computed=store_name in context.keeps_previous,
                )
                for node in missing:
                    failures[node] = f"{name!r}: no value returned"

    def _commit_unit_outcomes(self, context, outcomes, failures):
        for outcome in outcomes:
            if outcome.error is not None:
                self._fail_unit(
                    context,
                    outcome.unit,
                    outcome.error,
                    failures,
                )
            else:
                self._write_unit_result(
                    context,
                    outcome.unit,
                    outcome.result,
                    failures,
                )

    def _check_execution_mode(self, source, input_names=None, expected=None):
        """Return "sync" or "async"; raise if it isn't the ``expected`` one.

        If the source's ``execution_mode`` is None, it follows the LLM it reads.
        """
        from toponymy.llm_wrappers import llm_execution_mode

        mode = getattr(source, "execution_mode", "sync")
        if mode is None:
            spec = parse_annotator_input_specs(source)["llm"]
            name = (input_names or {}).get("llm", spec.source or "llm")
            if name not in self.store:
                raise KeyError(f"missing input entries: {[name]}")
            mode = llm_execution_mode(self.store[name].value)
        if mode not in {"sync", "async"}:
            raise ValueError(f"unsupported execution mode: {mode!r}")
        if expected is not None and mode != expected:
            raise TypeError(
                f"{type(source).__name__} has execution_mode={mode!r}; "
                f"use {'arun' if mode == 'async' else 'run'}"
            )
        return mode

    def _run_annotator(
        self,
        annotator: Annotator,
        *,
        nodes: Iterable[NodeId] | None = None,
        input_names: Mapping[str, str] | None = None,
        output_names: Mapping[str, str] | None = None,
        rerun: str = "incomplete",
    ) -> dict[NodeId | tuple[NodeId, ...], str]:
        """Run an annotator with execution mode 'sync', reading and writing the store names given by
        input_names={kwarg: store_name} and output_names={output: store_name}.
        Unlisted names map to themselves.

        Return ``{unit: reason}`` for units whose annotation failed, and
        ``{node: reason}`` for nodes a multinode annotator left out of its result.
        A failure keeps the old value of a node in an annotation the run also reads."""

        context = self._prepare_annotator_run(
            annotator,
            "sync",
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            rerun=rerun,
        )
        failures = {}

        def invoke(unit):
            return annotator.annotate(unit, **self._inputs_for_unit(context, unit))

        for group in context.unit_groups:
            outcomes = self.runner.run(group, invoke)
            self._commit_unit_outcomes(context, outcomes, failures)

        return failures

    async def _arun_annotator(
        self,
        annotator: Annotator,
        *,
        nodes: Iterable[NodeId] | None = None,
        input_names: Mapping[str, str] | None = None,
        output_names: Mapping[str, str] | None = None,
        rerun: str = "incomplete",
    ) -> dict[NodeId | tuple[NodeId, ...], str]:
        """Run an annotator with execution mode 'async', reading and writing the store names given by
        input_names={kwarg: store_name} and output_names={output: store_name}.
        Unlisted names map to themselves. Publically exposes access for purely async behaviour.

        Return ``{unit: reason}`` for units whose annotation failed, and
        ``{node: reason}`` for nodes a multinode annotator left out of its result.
        A failure keeps the old value of a node in an annotation the run also reads."""

        context = self._prepare_annotator_run(
            annotator,
            "async",
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            rerun=rerun,
        )
        failures = {}

        async def invoke(unit):
            return await annotator.aannotate(
                unit, **self._inputs_for_unit(context, unit)
            )

        for group in context.unit_groups:
            outcomes = await self.runner.arun(group, invoke)
            self._commit_unit_outcomes(context, outcomes, failures)
        return failures

    def _commit_producer_result(
        self, context: ProducerRunContext, result
    ) -> dict[str, str]:
        if not isinstance(result, Mapping) or set(result) != set(context.outputs):
            got = (
                tuple(result) if isinstance(result, Mapping) else type(result).__name__
            )
            raise ValueError(f"expected outputs {context.outputs!r}, got {got!r}")
        for name, value in result.items():
            self.store[context.writes_to[name]].write(value)
        return {}

    def _fail_producer_run(self, context: ProducerRunContext, error) -> dict[str, str]:
        reason = f"{type(error).__name__}: {error}"
        for store_name in context.writes_to.values():
            self.store[store_name].fail(reason)
        return {store_name: reason for store_name in context.writes_to.values()}

    def _run_producer(
        self, producer, *, nodes, input_names, output_names, rerun="incomplete"
    ):
        context = self._prepare_producer_run(
            producer,
            "sync",
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            rerun=rerun,
        )
        if context is None:  # everything is already computed
            return {}
        try:
            result = producer.produce(**context.inputs)
        except Exception as error:
            return self._fail_producer_run(context, error)
        return self._commit_producer_result(context, result)

    async def _arun_producer(
        self, producer, *, nodes, input_names, output_names, rerun="incomplete"
    ):
        context = self._prepare_producer_run(
            producer,
            "async",
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            rerun=rerun,
        )
        if context is None:  # everything is already computed
            return {}
        try:
            result = await producer.aproduce(**context.inputs)
        except Exception as error:
            return self._fail_producer_run(context, error)
        return self._commit_producer_result(context, result)

    async def arun(
        self,
        source: Annotator | Producer,
        *,
        nodes: Iterable[NodeId] | None = None,
        input_names: Mapping[str, str] | None = None,
        output_names: Mapping[str, str] | None = None,
        rerun: str = "incomplete",
    ) -> dict[NodeId | tuple[NodeId, ...] | str, str]:
        """Run an annotator or producer with execution mode 'async'.

        See ``run`` for the arguments, return value and errors.
        """
        self._check_execution_mode(source, input_names, expected="async")
        if _source_kind(source) == "producer":
            return await self._arun_producer(
                source,
                nodes=nodes,
                input_names=input_names,
                output_names=output_names,
                rerun=rerun,
            )
        return await self._arun_annotator(
            source,
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            rerun=rerun,
        )

    def run(
        self,
        source: Annotator | Producer,
        *,
        nodes: Iterable[NodeId] | None = None,
        input_names: Mapping[str, str] | None = None,
        output_names: Mapping[str, str] | None = None,
        rerun: str = "incomplete",
    ) -> dict[NodeId | tuple[NodeId, ...] | str, str]:
        """Run an annotator or a producer against the store.

        Reads and writes the store names given by ``input_names={input:
        store_name}`` and ``output_names={output: store_name}``; unlisted names
        map to themselves. An input may read an entry the run also writes only
        through ``from_output``.

        For an annotator, return ``{unit: reason}`` for units that failed, and
        ``{node: reason}`` for nodes a multinode annotator left out of its
        result. A failure keeps the previous value of a node in an output the
        run reads through ``from_output``. For a producer, return
        ``{store name: reason}`` for each output of a failed run; a producer
        takes no ``nodes``.

         Raises ``KeyError`` if a required input's entry isn't in the store, and
        ``InputNotAvailable``, writing nothing, if it exists but a required run
        input's value isn't available.
        """
        if self._check_execution_mode(source, input_names) == "async":
            return run_async(
                self.arun(
                    source,
                    nodes=nodes,
                    input_names=input_names,
                    output_names=output_names,
                    rerun=rerun,
                )
            )
        if _source_kind(source) == "producer":
            return self._run_producer(
                source,
                nodes=nodes,
                input_names=input_names,
                output_names=output_names,
                rerun=rerun,
            )
        return self._run_annotator(
            source,
            nodes=nodes,
            input_names=input_names,
            output_names=output_names,
            rerun=rerun,
        )
