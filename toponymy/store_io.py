"""Save a Store to a directory and load it back, without pickle.

``save_store`` writes two files into a directory:

- ``store.json``: the tree, then each saved entry with its kind, name and states, and
  the values that are plain JSON. An embedder entry saves what ``EmbedderEntry.to_dict``
  gives (its signature, metadata and recipe), and never the model; a clusterer entry
  saves its recipe and the fingerprint of the tree, and never the clusterer;
- ``arrays.npz``: the numpy values, one stacked array per annotation when its nodes'
  arrays agree in dtype and shape, and one array per node otherwise.

Nothing is pickled, so loading a store cannot run code. Loading an embedder entry only
restores what it remembers; it makes no model. The entry comes back empty, and
``Store.add_embedder`` or ``EmbedderEntry.rebuild`` binds a model to it, checking the
model against the saved signature. A clusterer entry comes back empty too, and
``Store.add_clusterer`` binds a clusterer to it, checking its settings and its tree.
An LLM entry saves its recipe and never the wrapper or an API key, and
``Store.add_llm`` binds a wrapper to it, warning if it differs.
Loading checks the loaded tree against each clusterer entry's fingerprint, so a store
whose tree and annotations do not belong together is refused.

What is left out, and reported in the result:

- annotations of member indices into the corpus (``IndexedAnnotation``), and corpus
  entries that are data (the objects, vectors, the keyphrase matrix). They are inputs
  and caches, not results, and a loaded store has to be given the data again. Corpus
  entries whose values are plain JSON can be saved by naming them in ``corpus``.

What does not survive exactly: a tuple comes back as a list, since JSON has no tuple.

A value no codec handles raises ``StoreCodecError``, naming the annotation and how to
leave it out, instead of being dropped.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterable, NamedTuple

import numpy as np

from toponymy.annotation import (
    Annotation,
    AnnotationTree,
    BaseAnnotation,
    CorpusEntry,
    EntryState,
    IndexedAnnotation,
    NodeId,
    Store,
)
from toponymy.clusterer_entry import ClustererEntry, ClustererMismatchError
from toponymy.embedder_entry import EmbedderEntry
from toponymy.llm_entry import LLMEntry

FORMAT_VERSION = 1
STORE_FILE = "store.json"
ARRAYS_FILE = "arrays.npz"


class StoreCodecError(TypeError):
    """A value in the store cannot be saved."""


class StoreFormatError(ValueError):
    """A saved store cannot be read: a newer or unknown format, or a damaged file."""


class SavedStore(NamedTuple):
    """What ``save_store`` wrote.

    Attributes
    ----------
    path : Path
        The directory.
    saved : tuple of str
        The names of the entries that were saved.
    skipped : tuple of str
        The names of the entries that were left out, because they are data.
    """

    path: Path
    saved: tuple[str, ...]
    skipped: tuple[str, ...]


def _key(node: NodeId) -> str:
    return f"{node.layer},{node.cluster}"


def _node(key: str) -> NodeId:
    layer, cluster = key.split(",")
    return NodeId(int(layer), int(cluster))


def _jsonable(value: Any) -> Any:
    """The value as plain JSON; raise TypeError, naming the type, for anything else."""
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("dict with keys that are not strings")
        return {key: _jsonable(item) for key, item in value.items()}
    raise TypeError(type(value).__name__)


def _tree_to_json(tree: AnnotationTree) -> list:
    top = [node for node in tree.nodes if tree.parent(node) is None]
    edges = [[list(tree.root), [list(node) for node in top]]]
    for node in tree.nodes:
        children = tree.children(node)
        if children:
            edges.append([list(node), [list(child) for child in children]])
    return edges


def _tree_from_json(edges: list) -> AnnotationTree:
    return AnnotationTree(
        {
            NodeId(*parent): [NodeId(*child) for child in children]
            for parent, children in edges
        }
    )


def _encode_annotation(index: int, entry: BaseAnnotation, arrays: dict) -> dict:
    nodes = list(entry)
    values = [entry[node] for node in nodes]
    record: dict[str, Any] = {
        "kind": "annotation",
        "name": entry.name,
        "failed": [
            _key(node)
            for node, state in entry.states.items()
            if state is EntryState.FAILED
        ],
        "nodes": [_key(node) for node in nodes],
    }
    if values and all(isinstance(value, np.ndarray) for value in values):
        if any(value.dtype.hasobject for value in values):
            raise StoreCodecError(
                f"annotation {entry.name!r} has arrays of Python objects, which cannot "
                f"be saved without pickle; leave it out with exclude=[{entry.name!r}]"
            )
        first = values[0]
        if all(v.dtype == first.dtype and v.shape == first.shape for v in values):
            record["codec"] = "ndarray-stack"
            record["array"] = f"a{index}"
            arrays[record["array"]] = np.stack(values)
        else:
            record["codec"] = "ndarray-each"
            record["arrays"] = []
            for position, value in enumerate(values):
                key = f"a{index}.{position}"
                arrays[key] = value
                record["arrays"].append(key)
        return record
    try:
        record["codec"] = "json"
        record["values"] = [_jsonable(value) for value in values]
    except TypeError as error:
        raise StoreCodecError(
            f"annotation {entry.name!r} has a value of type {error}, which cannot be "
            f"saved; leave it out with exclude=[{entry.name!r}]"
        ) from None
    return record


def _decode_annotation(record: dict, tree: AnnotationTree, arrays) -> Annotation:
    annotation = Annotation(record["name"], tree)
    nodes = [_node(key) for key in record["nodes"]]
    codec = record["codec"]
    if codec == "json":
        values = record["values"]
    elif codec == "ndarray-stack":
        values = [np.array(value) for value in arrays[record["array"]]]
    elif codec == "ndarray-each":
        values = [arrays[key] for key in record["arrays"]]
    else:
        raise StoreFormatError(
            f"annotation {record['name']!r} uses codec {codec!r}, which this version "
            "cannot read"
        )
    if len(values) != len(nodes):
        raise StoreFormatError(
            f"annotation {record['name']!r} has {len(nodes)} nodes but {len(values)} values"
        )
    for node, value in zip(nodes, values):
        annotation[node] = value
    for key in record["failed"]:
        annotation.fail(_node(key))
    return annotation


def _encode_corpus_entry(entry: CorpusEntry) -> dict:
    record: dict[str, Any] = {
        "kind": "corpus",
        "name": entry.name,
        "state": entry.state.value,
        "failure_reason": entry.failure_reason,
        "value": None,
    }
    if entry.state is EntryState.COMPUTED:
        try:
            record["value"] = _jsonable(entry.value)
        except TypeError as error:
            raise StoreCodecError(
                f"corpus entry {entry.name!r} has a value of type {error}, which "
                "cannot be saved"
            ) from None
    return record


def _decode_corpus_entry(record: dict) -> CorpusEntry:
    entry = CorpusEntry(record["name"])
    state = record["state"]
    if state == EntryState.COMPUTED.value:
        entry.write(record["value"])
    elif state == EntryState.FAILED.value:
        entry.fail(record.get("failure_reason"))
    return entry


def _check_names(store: Store, names: set[str], argument: str) -> None:
    unknown = sorted(names - set(store))
    if unknown:
        raise ValueError(
            f"{argument} names entries that are not in the store: {unknown}"
        )


def save_store(
    store: Store,
    path: str | Path,
    *,
    exclude: Iterable[str] = (),
    corpus: Iterable[str] = (),
    overwrite: bool = False,
) -> SavedStore:
    """Save the store's results and embedder entries to a directory.

    Parameters
    ----------
    store : Store
        The store to save.
    path : str or Path
        The directory to write. It must not exist, unless ``overwrite`` is True and it
        holds a saved store.
    exclude : iterable of str, optional
        Names of entries to leave out.
    corpus : iterable of str, optional
        Names of corpus entries whose values are plain JSON, to save as well. The
        other corpus entries and the indexed annotations are data and are not saved.
    overwrite : bool, optional
        Replace an existing saved store at ``path``. A directory that does not hold
        one is never replaced.

    Returns
    -------
    SavedStore
        The directory, and the names that were saved and left out.

    Raises
    ------
    StoreCodecError
        If an entry holds a value that cannot be saved. Nothing is written.
    ValueError
        If ``exclude`` or ``corpus`` names an entry that is not in the store.
    FileExistsError
        If ``path`` exists and may not be replaced.
    """
    exclude, corpus = set(exclude), set(corpus)
    _check_names(store, exclude, "exclude")
    _check_names(store, corpus, "corpus")
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
        if not (path / STORE_FILE).is_file():
            raise FileExistsError(
                f"{path} does not hold a saved store, so it is not replaced"
            )

    arrays: dict[str, np.ndarray] = {}
    records, saved, skipped = [], [], []
    for index, name in enumerate(store):
        if name in exclude:
            continue
        entry = store[name]
        if isinstance(entry, EmbedderEntry):
            records.append({"kind": "embedder", **entry.to_dict()})
        elif isinstance(entry, ClustererEntry):
            records.append({"kind": "clusterer", **entry.to_dict()})
        elif isinstance(entry, LLMEntry):
            records.append({"kind": "llm", **entry.to_dict()})
        elif isinstance(entry, IndexedAnnotation):
            skipped.append(name)
            continue
        elif isinstance(entry, BaseAnnotation):
            records.append(_encode_annotation(index, entry, arrays))
        elif name in corpus:
            records.append(_encode_corpus_entry(entry))
        else:
            skipped.append(name)
            continue
        saved.append(name)
    document = json.dumps(
        {
            "version": FORMAT_VERSION,
            "tree": _tree_to_json(store.tree),
            "entries": records,
        }
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.saving-{uuid.uuid4().hex[:8]}")
    staging.mkdir()
    try:
        (staging / STORE_FILE).write_text(document)
        np.savez_compressed(staging / ARRAYS_FILE, **arrays)
        if path.exists():
            previous = path.with_name(f".{path.name}.previous-{uuid.uuid4().hex[:8]}")
            os.replace(path, previous)
            os.replace(staging, path)
            shutil.rmtree(previous)
        else:
            os.replace(staging, path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return SavedStore(path, tuple(saved), tuple(skipped))


def load_store(path: str | Path) -> Store:
    """Load a store saved by ``save_store``.

    Embedder entries come back empty, with their signature and recipe, and have to be
    given a model; see ``Store.add_embedder`` and ``EmbedderEntry.rebuild``.

    Raises
    ------
    StoreFormatError
        If the files are not a store this version can read.
    """
    path = Path(path)
    try:
        document = json.loads((path / STORE_FILE).read_text())
        version = document["version"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StoreFormatError(
            f"{path} does not hold a readable store: {error}"
        ) from None
    if version != FORMAT_VERSION:
        raise StoreFormatError(
            f"{path} has format version {version}, and this version reads "
            f"{FORMAT_VERSION}"
        )
    try:
        tree = _tree_from_json(document["tree"])
        records = document["entries"]
    except (KeyError, TypeError, ValueError) as error:
        raise StoreFormatError(
            f"{path} has a damaged tree or entry list: {error}"
        ) from None

    store = Store(tree)
    try:
        arrays = np.load(path / ARRAYS_FILE, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise StoreFormatError(
            f"{path} has no readable {ARRAYS_FILE}: {error}"
        ) from None
    with arrays:
        for record in records:
            kind = record.get("kind")
            if kind == "annotation":
                store.add(_decode_annotation(record, tree, arrays))
            elif kind == "embedder":
                store.add(EmbedderEntry.from_dict(record))
            elif kind == "clusterer":
                store.add(ClustererEntry.from_dict(record))
            elif kind == "llm":
                store.add(LLMEntry.from_dict(record))
            elif kind == "corpus":
                store.add(_decode_corpus_entry(record))
            else:
                raise StoreFormatError(
                    f"entry {record.get('name')!r} has kind {kind!r}, which this "
                    "version cannot read"
                )
    _check_clusterer_trees(store)
    return store


def _check_clusterer_trees(store: Store) -> None:
    """Check the loaded tree against the fingerprint each clusterer entry saved."""
    members = store.get("cluster_object_indices")
    member_indices = members.computed() if isinstance(members, Annotation) else None
    if member_indices is not None and len(member_indices) != len(store.tree):
        member_indices = None
    for name in store:
        entry = store[name]
        if isinstance(entry, ClustererEntry):
            try:
                entry.check(store.tree, member_indices)
            except ClustererMismatchError as error:
                raise StoreFormatError(
                    f"the saved store is damaged or was edited: {error}"
                ) from None
