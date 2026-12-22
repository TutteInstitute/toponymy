import asyncio
from collections import defaultdict
from dataclasses import dataclass
import pytest
import threading
import time
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from toponymy.annotation import (
    _members_by_cluster,
    Annotation,
    AnnotationInput,
    AnnotationTree,
    BaseAnnotation,
    CorpusEntry,
    CorpusInput,
    DescendantsInput,
    EntryState,
    Executor,
    GroupDescendantsInput,
    IndexedAnnotation,
    InputNotAvailable,
    InputSpec,
    InvalidAnnotationTree,
    LayerExecutionStrategy,
    LayerInput,
    MultiNodeInput,
    MultiNodeOutput,
    NodeId,
    NodeInput,
    NodeOutput,
    NotAvailable,
    Order,
    parse_annotator_input_specs,
    parse_annotator_output_spec,
    parse_producer_input_specs,
    PrepareMethodNodeInput,
    RunInput,
    Runner,
    Store,
    UnitInput,
)
from toponymy.exemplar_texts import (
    DiverseExemplarAnnotator,
    RandomExemplarAnnotator,
    SubmodularExemplarAnnotator,
)


@pytest.fixture
def annotation(valid_cluster_tree):
    return Annotation(name="topics", tree=AnnotationTree(valid_cluster_tree))


@pytest.fixture
def tree(valid_cluster_tree):
    """A shared annotation tree for IndexedAnnotation tests."""
    return AnnotationTree(valid_cluster_tree)


@pytest.fixture
def numpy_data():
    """Eight rows of backing data."""
    return np.arange(8)


@pytest.fixture
def indexed_annotation(tree, numpy_data):
    """An empty IndexedAnnotation backed by eight rows."""
    return IndexedAnnotation(
        "selected",
        indices={},
        data=numpy_data,
        tree=tree,
    )


@pytest.fixture
def populated_indexed_annotation(tree, numpy_data):
    """An IndexedAnnotation with a few nodes already assigned."""
    return IndexedAnnotation(
        "selected",
        indices={
            tree.nodes[0]: [0, 1],
            tree.nodes[1]: [2, 3],
        },
        data=numpy_data,
        tree=tree,
    )


def test_node_id_repr():
    node = NodeId(1, 7)
    assert repr(node) == "NodeId(1, 7)"


def test_tree_len(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    assert len(tree) == 12


def test_tree_n_layers(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    assert tree.n_layers == 2


def test_tree_nodes_is_tuple(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    assert isinstance(tree.nodes, tuple)


def test_tree_nodes(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    assert tree.nodes == tuple(
        sorted(
            [
                NodeId(0, 0),
                NodeId(0, 1),
                NodeId(0, 2),
                NodeId(1, 0),
                NodeId(1, 1),
                NodeId(1, 2),
                NodeId(1, 3),
                NodeId(0, 3),
                NodeId(0, 4),
                NodeId(0, 5),
                NodeId(0, 6),
                NodeId(0, 7),
            ]
        )
    )
    assert len(tree.nodes) == 12


def test_tree_layer_has_no_root_layer(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    assert tree.layer(0) == (
        NodeId(0, 0),
        NodeId(0, 1),
        NodeId(0, 2),
        NodeId(0, 3),
        NodeId(0, 4),
        NodeId(0, 5),
        NodeId(0, 6),
        NodeId(0, 7),
    )
    assert tree.layer(1) == (
        NodeId(1, 0),
        NodeId(1, 1),
        NodeId(1, 2),
        NodeId(1, 3),
    )
    with pytest.raises(KeyError):
        tree.layer(2)


def test_tree_children(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    for parent, children in valid_cluster_tree.items():
        if parent != tree._root:
            assert tree.children(parent) == sorted(children)

    for node in tree.layer(0):
        assert tree.children(node) is None

    assert tree.children(tree._root) is None


def test_tree_parent(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    for parent, children in valid_cluster_tree.items():
        for child in children:
            if child not in tree._root_children:
                assert tree.parent(child) == parent

    assert tree.parent(tree._root) is None

    for child in tree._root_children:
        assert tree.parent(child) is None


def test_tree_contains(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    assert NodeId(1, 0) in tree
    assert NodeId(0, 2) in tree

    # Root is intentionally excluded from the tree
    assert NodeId(2, 0) not in tree

    # Non-hashable or wrong type should safely return False.
    assert ["not", "a", "node"] not in tree


def test_tree_rejects_multiple_parents():
    invalid_cluster_tree = {
        (1, 0): [(0, 0)],
        (1, 1): [(0, 0)],
        (2, 0): [(1, 0), (1, 1)],
    }

    with pytest.raises(InvalidAnnotationTree, match="multiple parents"):
        AnnotationTree(invalid_cluster_tree)


def test_tree_rejects_multiple_roots():
    invalid_cluster_tree = {
        (1, 0): [(0, 0)],
        (1, 1): [(0, 1)],
    }

    with pytest.raises(InvalidAnnotationTree, match="multiple roots"):
        AnnotationTree(invalid_cluster_tree)


def test_tree_rejects_no_root():
    invalid_cluster_tree = {
        (1, 0): [(1, 1)],
        (1, 1): [(1, 0)],
    }

    with pytest.raises(
        InvalidAnnotationTree, match="must be in a lower layer than its parent"
    ):
        AnnotationTree(invalid_cluster_tree)


def test_tree_empty_raises_invalid_tre():
    with pytest.raises(InvalidAnnotationTree, match="Empty cluster tree"):
        AnnotationTree({})


def test_tree_rejects_non_contiguous_cluster_ids_within_layer():
    invalid_cluster_tree = {
        (1, 0): [(0, 0), (0, 2)],  # gap: missing (0, 1)
        (2, 0): [(1, 0)],
    }

    with pytest.raises(
        InvalidAnnotationTree, match="Cluster ids in layer 0 must be contiguous"
    ):
        AnnotationTree(invalid_cluster_tree)


def test_layer_ids_are_zero_indexed_and_contiguous(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    layer_ids = tree.layer_ids

    assert layer_ids[0] == 0
    assert layer_ids == tuple(range(max(layer_ids) + 1))
    assert len(layer_ids) == max(layer_ids) + 1


def test_tree_rejects_non_contiguous_layer_ids():
    invalid_cluster_tree = {
        (3, 0): [(2, 0)],
        (2, 0): [(0, 0)],
    }

    with pytest.raises(InvalidAnnotationTree, match="Layer ids must be contiguous"):
        AnnotationTree(invalid_cluster_tree)


def test_tree_layer_missing_raises_key_error(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    with pytest.raises(KeyError):
        tree.layer(99)


def test_tree_from_clusterer(valid_cluster_tree):
    class DummyClusterer:
        @property
        def cluster_tree_(self):
            return valid_cluster_tree

    tree = AnnotationTree.from_clusterer(DummyClusterer())

    assert len(tree) == 12
    assert tree.parent(NodeId(0, 0)) == NodeId(1, 0)


def test_tree_descendants_root_children(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    descendants = []
    for node in tree._root_children:
        descendants.extend(tree.descendants(node))
    assert set(descendants) == set(tree.nodes) - set(tree._root_children)


def test_tree_descendants_depth_limited_deep_tree(deep_cluster_tree):
    tree = AnnotationTree(deep_cluster_tree)

    assert tree.descendants(tree._root) == []

    start = NodeId(3, 0)

    depth_1 = tree.descendants(start, depth=1)
    assert set(depth_1) == {NodeId(2, 0), NodeId(2, 1)}

    depth_2 = tree.descendants(start, depth=2)
    assert set(depth_2) == {
        NodeId(2, 0),
        NodeId(2, 1),
        NodeId(1, 0),
        NodeId(1, 1),
        NodeId(1, 2),
    }

    depth_3 = tree.descendants(start, depth=3)
    assert set(depth_3) == {
        NodeId(2, 0),
        NodeId(2, 1),
        NodeId(1, 0),
        NodeId(1, 1),
        NodeId(1, 2),
        NodeId(0, 0),
        NodeId(0, 1),
        NodeId(0, 2),
    }

    assert set(tree.descendants(start)) == set(depth_3)


def test_tree_descendants_leaf_and_zero_depth(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    assert tree.descendants(NodeId(0, 0)) == []
    assert tree.descendants(NodeId(1, 2), depth=0) == []


def test_tree_descendants_negative_depth_raises(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    with pytest.raises(ValueError, match="depth must be >= 0 or None"):
        tree.descendants(NodeId(1, 2), depth=-1)


def test_tree_omits_root_links(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    root_children = tree._root_children
    assert root_children is not None
    assert len(root_children) > 0

    for child in root_children:
        assert tree.parent(child) is None


def test_annotation_tree_equality_same_structure_different_input_order():
    t1 = {
        (1, 0): [(0, 0)],
        (1, 1): [(0, 1)],
        (2, 0): [(1, 0), (1, 1)],
    }
    t2 = {
        (2, 0): [(1, 1), (1, 0)],
        (1, 1): [(0, 1)],
        (1, 0): [(0, 0)],
    }

    assert AnnotationTree(t1) == AnnotationTree(t2)


def test_annotation_tree_inequality_different_structure():
    t1 = {
        (1, 0): [(0, 0)],
        (1, 1): [(0, 1)],
        (2, 0): [(1, 0), (1, 1)],
    }
    t2 = {
        (1, 0): [(0, 0), (0, 1)],
        (2, 0): [(1, 0)],
    }

    assert AnnotationTree(t1) != AnnotationTree(t2)


def test_annotation_tree_equality_non_tree_type():
    tree = AnnotationTree(
        {
            (1, 0): [(0, 0)],
            (2, 0): [(1, 0)],
        }
    )
    assert (tree == "not-a-tree") is False


def test_annotation_initial_state(annotation, valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)

    assert annotation.name == "topics"
    assert annotation.tree == tree
    assert len(annotation) == 0
    assert set(annotation.states.keys()) == set(tree.nodes)
    assert all(state is EntryState.EMPTY for state in annotation.states.values())


def test_annotation_set_and_get_with_nodeid(annotation):
    node = NodeId(1, 0)
    annotation[node] = "Physics"

    assert annotation[node] == "Physics"
    assert annotation.states[node] is EntryState.COMPUTED
    assert len(annotation) == 1


def test_annotation_set_and_get_with_tuple_coercion(annotation):
    annotation[(1, 1)] = "Mathematics"

    assert annotation[NodeId(1, 1)] == "Mathematics"
    assert annotation[(1, 1)] == "Mathematics"
    assert annotation.states[NodeId(1, 1)] is EntryState.COMPUTED


def test_annotation_getitem_unset_node_raises_keyerror(annotation):
    with pytest.raises(KeyError):
        _ = annotation[NodeId(0, 0)]


def test_annotation_get_default_for_unset_node(annotation):
    assert annotation.get(NodeId(0, 0), "missing") == "missing"


def test_annotation_delete_resets_to_empty(annotation):
    node = NodeId(0, 2)
    annotation[node] = "Compilers"
    assert annotation.states[node] is EntryState.COMPUTED

    del annotation[node]

    assert annotation.states[node] is EntryState.EMPTY
    with pytest.raises(KeyError):
        _ = annotation[node]


def test_annotation_delete_unset_node_raises_keyerror(annotation):
    node = NodeId(0, 3)

    with pytest.raises(KeyError):
        del annotation[node]


def test_annotation_fail_marks_failed_and_clears_value(annotation):
    node = NodeId(1, 2)
    annotation[node] = "Databases"
    assert annotation.states[node] is EntryState.COMPUTED

    annotation.fail(node)

    assert annotation.states[node] is EntryState.FAILED
    with pytest.raises(KeyError):
        _ = annotation[node]


def test_annotation_set_after_fail_overwrites_and_marks_computed(annotation):
    node = NodeId(1, 3)
    annotation.fail(node)
    assert annotation.states[node] is EntryState.FAILED

    annotation[node] = "Security"

    assert annotation[node] == "Security"
    assert annotation.states[node] is EntryState.COMPUTED


def test_annotation_invalid_node_format_raises_keyerror(annotation):
    with pytest.raises(KeyError, match="Invalid node ID"):
        annotation["not-a-node"] = "x"

    with pytest.raises(KeyError, match="Invalid node ID"):
        _ = annotation[(1,)]


def test_annotation_root_node_rejected(annotation):
    with pytest.raises(KeyError, match="is not in the annotation tree"):
        annotation[(2, 0)] = "RootLabel"


def test_annotation_iteration_and_items_only_include_computed(annotation):
    annotation[(1, 0)] = "A"
    annotation[(0, 0)] = "B"

    keys = list(annotation.keys())
    values = list(annotation.values())
    items = list(annotation.items())

    assert set(keys) == {NodeId(1, 0), NodeId(0, 0)}
    assert set(values) == {"A", "B"}
    assert set(items) == {(NodeId(1, 0), "A"), (NodeId(0, 0), "B")}


def test_annotation_update_uses_mapping_protocol(annotation):
    annotation.update({(1, 0): "Topic-1", (0, 1): "Topic-2"})

    assert annotation[NodeId(1, 0)] == "Topic-1"
    assert annotation[NodeId(0, 1)] == "Topic-2"
    assert annotation.states[NodeId(1, 0)] is EntryState.COMPUTED
    assert annotation.states[NodeId(0, 1)] is EntryState.COMPUTED


def test_annotation_from_layered_list_populates_values_and_states(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    layered_values = [
        [f"L0-{i}" for i in range(8)],
        [f"L1-{i}" for i in range(4)],
    ]

    annotation = Annotation.from_layered_list("topics", tree, layered_values)

    assert len(annotation) == len(tree)
    for node in tree.nodes:
        assert annotation[node] == f"L{node.layer}-{node.cluster}"

    assert all(state is EntryState.COMPUTED for state in annotation.states.values())


def test_annotation_to_layered_list_round_trip(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    layered_values = [
        [f"L0-{i}" for i in range(8)],
        [f"L1-{i}" for i in range(4)],
    ]

    annotation = Annotation.from_layered_list("topics", tree, layered_values)

    assert annotation.to_layered_list() == layered_values


def test_annotation_to_layered_list_raises_when_not_fully_computed(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    annotation = Annotation("topics", tree)
    annotation[NodeId(0, 0)] = "only-one"

    with pytest.raises(ValueError, match="Not all nodes have computed values"):
        annotation.to_layered_list()


def test_annotation_to_layered_list_raises_when_any_failed(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    layered_values = [
        [f"L0-{i}" for i in range(8)],
        [f"L1-{i}" for i in range(4)],
    ]
    annotation = Annotation.from_layered_list("topics", tree, layered_values)
    annotation.fail(NodeId(0, 0))

    with pytest.raises(ValueError, match="Not all nodes have computed values"):
        annotation.to_layered_list()


def test_annotation_from_layered_list_raises_on_incomplete_input(valid_cluster_tree):
    tree = AnnotationTree(valid_cluster_tree)
    incomplete_layered_values = [
        ["L0-0"],
        ["L1-0"],
    ]

    with pytest.raises(IndexError):
        Annotation.from_layered_list("topics", tree, incomplete_layered_values)


def test_executor_defaults_to_node_input_and_output_specs(example_executor):
    executor = example_executor
    store = executor.store
    tree = store.tree

    class EchoAnnotator:
        inputs = ("topic",)
        outputs = ("named_topic",)

        def annotate(self, unit, topic):
            return {"named_topic": f"name:{topic}"}

    failures = executor.run(EchoAnnotator())

    assert failures == {}
    assert "named_topic" in store
    assert len(store["named_topic"]) == len(tree)
    assert store["named_topic"][NodeId(0, 0)] == "name:T0-0"
    assert store["named_topic"][NodeId(1, 2)] == "name:T1-2"


def test_executor_explicit_node_and_descendants_input_contract(example_executor):
    executor = example_executor
    store = executor.store

    class NodeAndDescendantsAnnotator:
        inputs = ("topic", "desc_topics")
        outputs = ("summary",)
        input_specs = {
            "topic": NodeInput(),
            "desc_topics": DescendantsInput(source="topic", depth=1),
        }

        def annotate(self, unit, topic, desc_topics):
            return {"summary": {"topic": topic, "desc": tuple(desc_topics.values())}}

    failures = executor.run(NodeAndDescendantsAnnotator())

    assert failures == {}

    summary = store["summary"]

    # Leaf nodes have no descendants at depth=1
    assert summary[NodeId(0, 0)] == {"topic": "T0-0", "desc": ()}

    # Layer-1 node (1,2) has children (0,5), (0,6), (0,7)
    assert summary[NodeId(1, 2)]["topic"] == "T1-2"
    assert set(summary[NodeId(1, 2)]["desc"]) == {"T0-5", "T0-6", "T0-7"}


@pytest.mark.parametrize("output", ["result", ""])
def test_descendants_input_requires_bottom_up_when_reading_from_output(output):
    spec = DescendantsInput(from_output=output)

    assert spec.required_order is Order.BOTTOM_UP


def test_descendants_input_has_no_order_requirement_for_store_input():
    spec = DescendantsInput()

    assert spec.required_order is None


def test_default_input_specs_have_no_order_requirement():
    spec = UnitInput()

    assert spec.required_order is None


class TestInputAndOutputSpecs:
    def test_string_applies_to_every_input(self):
        class Source:
            inputs = ("a",)
            optional_inputs = ("b",)
            input_specs = "descendants"

        specs = parse_annotator_input_specs(Source())

        assert set(specs) == {"a", "b"}
        assert all(isinstance(spec, DescendantsInput) for spec in specs.values())

    def test_instance_applies_to_every_input(self):
        spec = LayerInput(require_complete=True)

        class Source:
            inputs = ("a", "b")
            input_specs = spec

        assert all(s is spec for s in parse_annotator_input_specs(Source()).values())

    def test_mapping(self):
        class Source:
            inputs = ("a",)
            optional_inputs = ("b",)
            input_specs = {"a": "node", "b": DescendantsInput(depth=1)}

        specs = parse_annotator_input_specs(Source())

        assert isinstance(specs["a"], NodeInput)
        assert specs["b"].depth == 1

    def test_mapping_reports_missing_and_unknown_names(self):
        class Source:
            inputs = ("a", "b")
            input_specs = {"a": "node", "c": "node"}

        with pytest.raises(ValueError, match=r"missing \['b'\], unknown \['c'\]"):
            parse_annotator_input_specs(Source())

    def test_rejects_duplicate_inputs(self):
        class Source:
            inputs = ("a", "a")

        with pytest.raises(ValueError, match=r"inputs has duplicate names: \['a'\]"):
            parse_annotator_input_specs(Source())

    def test_rejects_a_name_in_both_inputs_and_optional_inputs(self):
        class Source:
            inputs = ("a",)
            optional_inputs = ("a",)

        with pytest.raises(ValueError, match="both inputs and optional_inputs"):
            parse_annotator_input_specs(Source())

    def test_rejects_unknown_input_spec_name(self):
        class Source:
            inputs = ("a",)
            input_specs = "nodes"

        with pytest.raises(ValueError, match="unknown input spec 'nodes'"):
            parse_annotator_input_specs(Source())

    @pytest.mark.parametrize("value", [42, NodeInput])
    def test_rejects_values_that_are_not_input_specs(self, value):
        class Source:
            inputs = ("a",)
            input_specs = value

        with pytest.raises(TypeError, match="InputSpec instance"):
            parse_annotator_input_specs(Source())

    def test_input_cannot_set_source_and_from_output(self):
        class Source:
            inputs = ("a",)
            input_specs = DescendantsInput(source="x", from_output="y")

        with pytest.raises(ValueError, match="both source and from_output"):
            parse_annotator_input_specs(Source())

    def test_output_spec_defaults_to_node(self):
        class Source:
            outputs = ("x",)

        assert isinstance(parse_annotator_output_spec(Source()), NodeOutput)

    def test_output_spec_by_name_or_instance(self):
        class ByName:
            output_spec = "multinode"

        instance = MultiNodeOutput()

        class ByInstance:
            output_spec = instance

        assert isinstance(parse_annotator_output_spec(ByName()), MultiNodeOutput)
        assert parse_annotator_output_spec(ByInstance()) is instance

    @pytest.mark.parametrize("value", [42, NodeOutput])
    def test_rejects_values_that_are_not_output_specs(self, value):
        class Source:
            output_spec = value

        with pytest.raises(TypeError, match="OutputSpec instance"):
            parse_annotator_output_spec(Source())

    @pytest.mark.parametrize(
        "field", ["algorithm_type", "algorithm_input_type", "algorithm_output_type"]
    )
    def test_rejects_replaced_contract_fields(self, topic_store, field):
        Stale = type(
            "Stale",
            (),
            {
                "inputs": ("topic",),
                "outputs": ("x",),
                field: "node-node",
                "annotate": lambda self, unit, topic: {"x": 1},
            },
        )

        with pytest.raises(TypeError, match="replaced by input_specs and output_spec"):
            Executor(topic_store).run(Stale())

    def test_executor_rejects_grouping_input_with_node_output(self, topic_store):
        class GroupsButWritesNodes:
            inputs = ("topic",)
            outputs = ("layer_size",)
            input_specs = LayerInput()

            def annotate(self, unit, topic):
                return {"layer_size": len(topic)}

        with pytest.raises(ValueError, match="output_spec must be 'multinode'"):
            Executor(topic_store).run(GroupsButWritesNodes())


class LayerSizeAnnotator:
    """Annotates a whole layer at a time with the number of nodes in it."""

    inputs = ("topic",)
    outputs = ("layer_size",)
    input_specs = MultiNodeInput(groups="by_layer")
    output_spec = "multinode"

    def __init__(self, failing_layer=None):
        self.failing_layer = failing_layer
        self.units = []

    def by_layer(self, topics):
        layers = {}
        for node in topics:
            layers.setdefault(node.layer, []).append(node)
        return [tuple(nodes) for nodes in layers.values()]

    def annotate(self, unit, topic):
        self.units.append(unit)
        if unit[0].layer == self.failing_layer:
            raise RuntimeError("boom")
        return {"layer_size": {node: len(topic) for node in unit}}


def test_executor_multinode_annotator_runs_once_per_group(topic_store):
    annotator = LayerSizeAnnotator()
    failures = Executor(topic_store).run(annotator)

    tree = topic_store.tree
    assert failures == {}
    assert annotator.units == [tuple(tree.layer(0)), tuple(tree.layer(1))]
    assert topic_store["layer_size"][NodeId(0, 0)] == 8
    assert topic_store["layer_size"][NodeId(1, 0)] == 4


def test_executor_multinode_failure_fails_every_node_of_the_group(topic_store):
    failures = Executor(topic_store).run(LayerSizeAnnotator(failing_layer=1))

    tree = topic_store.tree
    states = topic_store["layer_size"].states
    assert list(failures) == [tuple(tree.layer(1))]
    assert all(states[node] is EntryState.FAILED for node in tree.layer(1))
    assert all(states[node] is EntryState.COMPUTED for node in tree.layer(0))


def test_executor_multinode_groups_only_the_selected_nodes(topic_store):
    annotator = LayerSizeAnnotator()
    selected = (NodeId(0, 0), NodeId(0, 1), NodeId(1, 0))

    Executor(topic_store).run(annotator, nodes=selected)

    assert annotator.units == [(NodeId(0, 0), NodeId(0, 1)), (NodeId(1, 0),)]
    assert topic_store["layer_size"][NodeId(0, 0)] == 2


def test_executor_multinode_rejects_overlapping_groups(topic_store):
    class OverlappingGroups(LayerSizeAnnotator):
        def by_layer(self, topics):
            return [(NodeId(0, 0), NodeId(0, 1)), (NodeId(0, 1), NodeId(0, 2))]

    with pytest.raises(ValueError, match="overlaps"):
        Executor(topic_store).run(OverlappingGroups())


def test_executor_multinode_rejects_values_outside_the_group(topic_store):
    class WritesOutsideItsGroup(LayerSizeAnnotator):
        def annotate(self, unit, topic):
            return {"layer_size": {NodeId(1, 0): 0}}

    with pytest.raises(ValueError, match="outside"):
        Executor(topic_store).run(WritesOutsideItsGroup())


def test_executor_multinode_needs_an_input_that_defines_the_groups(topic_store):
    class NoGroups:
        inputs = ("topic",)
        outputs = ("layer_size",)
        input_specs = MultiNodeInput()
        output_spec = "multinode"

        def annotate(self, unit, topic):
            return {"layer_size": {}}

    with pytest.raises(ValueError, match="defines groups"):
        Executor(topic_store).run(NoGroups())


class LayerInputSizeAnnotator:
    """Annotates each node with the number of nodes in its unit, via LayerInput."""

    inputs = ("topic",)
    outputs = ("layer_size",)
    input_specs = LayerInput()
    output_spec = "multinode"

    def __init__(self):
        self.units = []

    def annotate(self, unit, topic):
        self.units.append(unit)
        return {"layer_size": {node: len(topic) for node in unit}}


def test_executor_layer_input_runs_once_per_layer(topic_store):
    annotator = LayerInputSizeAnnotator()

    Executor(topic_store).run(annotator)

    tree = topic_store.tree
    assert annotator.units == [tuple(tree.layer(0)), tuple(tree.layer(1))]


def test_executor_layer_input_fails_a_layer_with_a_missing_input(topic_store):
    del topic_store["topic"][NodeId(0, 3)]

    failures = Executor(topic_store).run(LayerInputSizeAnnotator())

    layer = tuple(topic_store.tree.layer(0))
    assert list(failures) == [layer]
    assert "not computed" in failures[layer]


def test_executor_multinode_fails_a_node_left_out_of_the_result(topic_store):
    class LeavesOutOneNode(LayerInputSizeAnnotator):
        def annotate(self, unit, topic):
            return {
                "layer_size": {
                    node: len(topic) for node in unit if node != NodeId(0, 3)
                }
            }

    failures = Executor(topic_store).run(LeavesOutOneNode())

    assert topic_store["layer_size"].states[NodeId(0, 3)] is EntryState.FAILED
    assert failures == {NodeId(0, 3): "'layer_size': no value returned"}


def test_executor_rejects_unknown_output_spec(example_executor):
    class BadOutputSpec:
        inputs = ("topic",)
        outputs = ("named_topic",)
        output_spec = "unknown_output_spec"

        def annotate(self, unit, topic):
            return {"named_topic": f"name:{topic}"}

    with pytest.raises(ValueError, match="unknown output spec"):
        example_executor.run(BadOutputSpec())


@pytest.fixture
def two_layer_clusterer(subtopic_label_vector, cluster_label_vector):
    # 5 topics of 5 subtopics each, nested the way the conftest label vectors are.
    tree = {(1, i): [(0, 5 * i + j) for j in range(5)] for i in range(5)}
    # The root above the top layer is dropped by AnnotationTree.
    tree[(2, 0)] = [(1, i) for i in range(5)]
    return SimpleNamespace(
        cluster_tree_=tree,
        cluster_layers_=[
            SimpleNamespace(cluster_labels=subtopic_label_vector),
            SimpleNamespace(cluster_labels=cluster_label_vector),
        ],
    )


def test_members_by_cluster_handles_gaps_noise_and_empty_clusters():
    labels = np.array([7, -1, 3, 7, 3, 9])

    members = _members_by_cluster(labels, [3, 5, 7])

    assert {k: v.tolist() for k, v in members.items()} == {
        3: [2, 4],
        5: [],
        7: [0, 3],
    }


def test_members_by_cluster_matches_a_scan_for_each_id():
    labels = np.random.default_rng(0).choice([-1, 0, 2, 5, 11], size=200)
    cluster_ids = [0, 2, 5, 11]

    members = _members_by_cluster(labels, cluster_ids)

    for cluster in cluster_ids:
        assert np.array_equal(members[cluster], np.flatnonzero(labels == cluster))


def test_store_from_clusterer_defaults_to_indices_only(
    two_layer_clusterer, subtopic_label_vector, cluster_label_vector
):
    store = Store.from_clusterer(two_layer_clusterer)

    assert set(store) == {"cluster_object_indices", "relative_height"}
    assert store.tree == AnnotationTree.from_clusterer(two_layer_clusterer)
    for annotation in store.values():
        assert all(s is EntryState.COMPUTED for s in annotation.states.values())
    labels = [subtopic_label_vector, cluster_label_vector]
    for node in store.tree.nodes:
        expected = np.where(labels[node.layer] == node.cluster)[0]
        assert np.array_equal(store.cluster_object_indices[node], expected)


def test_store_from_clusterer_computes_centroids_from_vectors(
    two_layer_clusterer,
    object_vectors,
    subtopic_centroid_vectors,
    cluster_centroid_vectors,
):
    store = Store.from_clusterer(two_layer_clusterer, object_vectors=object_vectors)

    expected = [subtopic_centroid_vectors, cluster_centroid_vectors]
    for node in store.tree.nodes:
        assert np.allclose(
            store.cluster_centroid[node], expected[node.layer][node.cluster]
        )


def test_store_from_clusterer_adds_objects_and_vectors_when_given(
    two_layer_clusterer, all_sentences, object_vectors
):
    store = Store.from_clusterer(two_layer_clusterer, all_sentences, object_vectors)

    assert set(store) == {
        "cluster_centroid",
        "cluster_object_indices",
        "cluster_objects",
        "cluster_object_vectors",
        "objects",
        "relative_height",
    }
    for node in store.tree.nodes:
        indices = store.cluster_object_indices[node]
        assert store.cluster_objects[node] == [all_sentences[i] for i in indices]
        assert np.array_equal(
            store.cluster_object_vectors[node], object_vectors[indices]
        )


def test_store_from_clusterer_adds_the_objects_as_a_corpus_entry(
    two_layer_clusterer, all_sentences
):
    store = Store.from_clusterer(two_layer_clusterer, iter(all_sentences))

    assert store.objects.kind == "corpus"
    assert store.objects.value == all_sentences


def test_store_from_clusterer_accepts_any_iterable_of_objects(
    two_layer_clusterer, all_sentences
):
    shuffled_index = pd.Series(
        all_sentences, index=range(1000, 1000 + len(all_sentences))
    )
    for objects in (tuple(all_sentences), iter(all_sentences), shuffled_index):
        store = Store.from_clusterer(two_layer_clusterer, objects)
        for node in store.tree.nodes:
            indices = store.cluster_object_indices[node]
            assert store.cluster_objects[node] == [all_sentences[i] for i in indices]


def test_store_from_clusterer_holds_objects_by_reference(
    two_layer_clusterer, all_sentences
):
    images = [np.zeros((8, 8)) for _ in all_sentences]

    store = Store.from_clusterer(two_layer_clusterer, images)

    for node in store.tree.nodes:
        indices = store.cluster_object_indices[node]
        assert all(o is images[i] for o, i in zip(store.cluster_objects[node], indices))


def test_store_from_clusterer_accepts_vectors_as_lists(
    two_layer_clusterer, object_vectors
):
    store = Store.from_clusterer(
        two_layer_clusterer, object_vectors=object_vectors.tolist()
    )

    node = NodeId(1, 2)
    indices = store.cluster_object_indices[node]
    assert np.allclose(store.cluster_object_vectors[node], object_vectors[indices])


def test_store_from_clusterer_omits_noise_points(
    two_layer_clusterer, subtopic_label_vector
):
    noisy = subtopic_label_vector.copy()
    noisy[[0, 7, 100]] = -1
    two_layer_clusterer.cluster_layers_[0].cluster_labels = noisy

    store = Store.from_clusterer(two_layer_clusterer)

    in_a_node = np.concatenate(
        [store.cluster_object_indices[n] for n in store.tree.layer(0)]
    )
    assert set(range(len(noisy))) - set(in_a_node) == {0, 7, 100}
    assert len(in_a_node) == len(noisy) - 3


def test_store_from_clusterer_runs_under_executor(two_layer_clusterer):
    store = Store.from_clusterer(two_layer_clusterer)

    class CountAnnotator:
        inputs = ("cluster_object_indices",)
        outputs = ("n_objects",)

        def annotate(self, unit, cluster_object_indices):
            return {"n_objects": len(cluster_object_indices)}

    assert Executor(store).run(CountAnnotator()) == {}
    assert {store.n_objects[n] for n in store.tree.layer(0)} == {5}
    assert {store.n_objects[n] for n in store.tree.layer(1)} == {25}


def test_store_from_clusterer_with_real_clusterer(
    clusterer, clusterable_vectors, object_vectors, all_sentences
):
    clusterer.fit(
        clusterable_vectors, object_vectors, show_progress_bar=False, verbose=False
    )

    store = Store.from_clusterer(clusterer, all_sentences, object_vectors)

    assert store.tree.n_layers == len(clusterer.cluster_layers_)
    for node in store.tree.nodes:
        labels = clusterer.cluster_layers_[node.layer].cluster_labels
        expected = np.where(labels == node.cluster)[0]
        assert np.array_equal(store.cluster_object_indices[node], expected)


def test_store_from_clusterer_rejects_unfitted_clusterer(two_layer_clusterer):
    del two_layer_clusterer.cluster_layers_

    with pytest.raises(NotFittedError, match="cluster_layers_"):
        Store.from_clusterer(two_layer_clusterer)


def test_store_from_clusterer_rejects_one_dimensional_vectors(
    two_layer_clusterer, all_sentences
):
    with pytest.raises(ValueError, match="2-dimensional"):
        Store.from_clusterer(
            two_layer_clusterer, object_vectors=np.zeros(len(all_sentences))
        )


def test_store_from_clusterer_rejects_wrong_object_count(
    two_layer_clusterer, all_sentences
):
    with pytest.raises(ValueError, match="objects for"):
        Store.from_clusterer(two_layer_clusterer, all_sentences[:-1])


def test_store_from_clusterer_rejects_wrong_vector_count(
    two_layer_clusterer, object_vectors
):
    with pytest.raises(ValueError, match="object vectors in a 2-dimensional"):
        Store.from_clusterer(two_layer_clusterer, object_vectors=object_vectors[:-1])


def test_store_from_clusterer_rejects_label_beyond_the_tree(
    two_layer_clusterer, cluster_label_vector
):
    bad = cluster_label_vector.copy()
    bad[0] = 9
    two_layer_clusterer.cluster_layers_[1].cluster_labels = bad

    with pytest.raises(ValueError, match=r"labels not in the tree: \[9\]"):
        Store.from_clusterer(two_layer_clusterer)


def test_store_from_clusterer_rejects_layer_length_mismatch(
    two_layer_clusterer, cluster_label_vector
):
    two_layer_clusterer.cluster_layers_[1].cluster_labels = cluster_label_vector[:-1]

    with pytest.raises(ValueError, match="layer 1 has .* labels but layer 0 has"):
        Store.from_clusterer(two_layer_clusterer)


def test_store_from_clusterer_rejects_layer_count_mismatch(two_layer_clusterer):
    two_layer_clusterer.cluster_layers_ = two_layer_clusterer.cluster_layers_[:1]

    with pytest.raises(ValueError, match="1 cluster layers but its tree has 2"):
        Store.from_clusterer(two_layer_clusterer)


def test_store_from_clusterer_rejects_non_contiguous_cluster_ids(two_layer_clusterer):
    two_layer_clusterer.cluster_tree_[(1, 1)].remove((0, 7))

    with pytest.raises(InvalidAnnotationTree):
        Store.from_clusterer(two_layer_clusterer)


def test_store_from_clusterer_shares_vectors_by_default(
    two_layer_clusterer, object_vectors
):
    store = Store.from_clusterer(
        two_layer_clusterer,
        object_vectors=object_vectors,
    )

    assert np.shares_memory(
        store.cluster_object_vectors.indexed_data,
        object_vectors,
    )


def test_store_from_clusterer_can_copy_vectors(two_layer_clusterer, object_vectors):
    store = Store.from_clusterer(
        two_layer_clusterer,
        object_vectors=object_vectors,
        copy_vectors=True,
    )

    assert not np.shares_memory(
        store.cluster_object_vectors.indexed_data,
        object_vectors,
    )

    original_value = object_vectors[0, 0]
    object_vectors[0, 0] = original_value + 100

    assert store.cluster_object_vectors.indexed_data[0, 0] == original_value


@pytest.fixture(
    params=[
        RandomExemplarAnnotator,
        DiverseExemplarAnnotator,
        SubmodularExemplarAnnotator,
    ],
    ids=lambda cls: cls.__name__,
)
def exemplar_annotator(request, object_vectors):
    kwargs = {}
    if request.param is not RandomExemplarAnnotator:
        kwargs["null_topic"] = object_vectors.mean(axis=0)
    return request.param(n_exemplars=3, **kwargs)


def test_store_from_clusterer_feeds_the_exemplar_annotators(
    two_layer_clusterer, all_sentences, object_vectors, exemplar_annotator
):
    store = Store.from_clusterer(two_layer_clusterer, all_sentences, object_vectors)

    failures = Executor(store).run(exemplar_annotator)

    assert failures == {}
    for node in store.tree.nodes:
        members = set(store.cluster_object_indices[node])
        indices = list(store.exemplar_original_indices[node])
        assert 0 < len(indices) <= 3
        assert len(set(indices)) == len(indices)
        assert set(indices) <= members
        assert list(store.exemplars[node]) == [all_sentences[i] for i in indices]


def test_store_from_clusterer_empty_cluster_has_nan_centroid_and_is_skipped(
    two_layer_clusterer,
    subtopic_label_vector,
    all_sentences,
    object_vectors,
    exemplar_annotator,
):
    emptied = subtopic_label_vector.copy()
    emptied[emptied == 0] = -1
    two_layer_clusterer.cluster_layers_[0].cluster_labels = emptied
    store = Store.from_clusterer(two_layer_clusterer, all_sentences, object_vectors)

    empty_node = NodeId(0, 0)
    assert len(store.cluster_object_indices[empty_node]) == 0
    assert np.isnan(store.cluster_centroid[empty_node]).all()

    failures = Executor(store).run(exemplar_annotator)

    assert failures == {}
    assert list(store.exemplars[empty_node]) == []
    assert list(store.exemplar_original_indices[empty_node]) == []


def test_layer_input_groups_the_selected_nodes_of_each_layer(annotation):
    nodes = [NodeId(0, 0), NodeId(1, 0), NodeId(0, 1)]

    groups = LayerInput().units(None, annotation, nodes, None)

    assert groups == [(NodeId(0, 0), NodeId(0, 1)), (NodeId(1, 0),)]


def test_layer_input_require_complete_rejects_a_partial_layer(annotation):
    nodes = [NodeId(0, 0), NodeId(0, 1)]

    with pytest.raises(ValueError, match="layer 0 is only partly selected"):
        LayerInput(require_complete=True).units(None, annotation, nodes, None)


def test_layer_input_require_complete_accepts_whole_layers(annotation):
    layer = tuple(annotation.tree.layer(0))

    groups = LayerInput(require_complete=True).units(
        None, annotation, list(layer), None
    )

    assert groups == [layer]


def _fill(annotation, nodes):
    for node in nodes:
        annotation[node] = f"{annotation.name}{tuple(node)}"
    return annotation


class _Grouper:
    """Annotator stand-in whose groups method records what it was given."""

    def __init__(self, groups):
        self._groups = groups
        self.received = None

    def pairs(self, values):
        self.received = values
        return self._groups


def test_multinode_input_units_calls_the_method_with_computed_values(annotation):
    _fill(annotation, [NodeId(0, 0), NodeId(0, 1)])
    annotator = _Grouper([(NodeId(0, 0), NodeId(0, 1))])
    nodes = [NodeId(0, 0), NodeId(0, 1), NodeId(0, 2)]

    groups = MultiNodeInput(groups="pairs").units(annotator, annotation, nodes, None)

    assert groups == [(NodeId(0, 0), NodeId(0, 1))]
    assert annotator.received == {
        NodeId(0, 0): "topics(0, 0)",
        NodeId(0, 1): "topics(0, 1)",
    }


def test_multinode_input_without_groups_defines_no_units(annotation):
    assert MultiNodeInput().units(None, annotation, [NodeId(0, 0)], None) is None


def test_multinode_input_takes_groups_as_its_first_argument():
    assert MultiNodeInput("by_layer") == MultiNodeInput(groups="by_layer")


def test_node_output_fail_can_keep_a_computed_value(annotation):
    annotation[NodeId(0, 0)] = "kept"

    NodeOutput().fail(annotation, NodeId(0, 0), keep_computed=True)

    assert annotation[NodeId(0, 0)] == "kept"


def test_multinode_output_fail_fails_every_node_by_default(annotation):
    annotation[NodeId(0, 0)] = "old"
    group = (NodeId(0, 0), NodeId(0, 1))

    MultiNodeOutput().fail(annotation, group)

    assert all(annotation.states[n] is EntryState.FAILED for n in group)


def test_multinode_output_fail_can_keep_computed_values(annotation):
    annotation[NodeId(0, 0)] = "kept"

    MultiNodeOutput().fail(annotation, (NodeId(0, 0), NodeId(0, 1)), keep_computed=True)

    assert annotation.states[NodeId(0, 0)] is EntryState.COMPUTED
    assert annotation.states[NodeId(0, 1)] is EntryState.FAILED


def test_multinode_output_write_returns_the_nodes_without_a_value(annotation):
    group = (NodeId(0, 0), NodeId(0, 1))

    missing = MultiNodeOutput().write(annotation, group, {NodeId(0, 0): "x"})

    assert missing == (NodeId(0, 1),)


@pytest.mark.parametrize("method", ["missing", "annotate"])
def test_multinode_input_rejects_unusable_methods(annotation, method):
    with pytest.raises(AttributeError, match=method):
        MultiNodeInput(groups=method).units(_Grouper([]), annotation, [], None)


def test_multinode_input_gathers_the_values_of_the_group(annotation):
    _fill(annotation, [NodeId(0, 0), NodeId(0, 1), NodeId(0, 2)])

    values = MultiNodeInput().gather(annotation, (NodeId(0, 0), NodeId(0, 1)), None)

    assert values == {NodeId(0, 0): "topics(0, 0)", NodeId(0, 1): "topics(0, 1)"}


def test_multinode_input_gather_needs_every_node_of_the_group(annotation):
    _fill(annotation, [NodeId(0, 0)])

    with pytest.raises(NotAvailable, match=r"\(0, 1\)"):
        MultiNodeInput().gather(annotation, (NodeId(0, 0), NodeId(0, 1)), None)


class _PairAnnotator:
    """Groups by layer on input a; b is gathered over the same groups."""

    inputs = ("a", "b")
    outputs = ("out",)
    input_specs = {"a": MultiNodeInput(groups="by_layer"), "b": "multinode"}
    output_spec = "multinode"

    def by_layer(self, values):
        layers = defaultdict(list)
        for node in values:
            layers[node.layer].append(node)
        return [tuple(nodes) for nodes in layers.values()]

    def annotate(self, unit, *, a, b):
        return {"out": {node: (a[node], b[node]) for node in unit}}


def test_multinode_input_reads_over_another_inputs_groups(annotation):
    tree = annotation.tree
    a = _fill(Annotation("a", tree), tree.nodes)
    b = _fill(Annotation("b", tree), tree.nodes)
    store = Store(tree, [a, b])

    assert Executor(store).run(_PairAnnotator()) == {}
    assert store["out"][NodeId(1, 2)] == ("a(1, 2)", "b(1, 2)")


class _UngroupedAnnotator:
    inputs = ("topics",)
    outputs = ("out",)
    input_specs = "multinode"
    output_spec = "node"

    def annotate(self, unit, *, topics):
        return {"out": topics}


def test_grouped_input_without_groups_is_rejected(annotation):
    store = Store(annotation.tree, [_fill(annotation, annotation.tree.nodes)])

    with pytest.raises(ValueError, match="gathered over groups"):
        Executor(store).run(_UngroupedAnnotator())


class TestBaseAnnotation:
    def test_base_annotation_is_abstract(self, valid_cluster_tree):
        tree = AnnotationTree(valid_cluster_tree)

        with pytest.raises(TypeError):
            BaseAnnotation("base", tree)

    def test_annotation_obeys_read_contract(self, valid_cluster_tree):
        tree = AnnotationTree(valid_cluster_tree)
        annotation = Annotation("topics", tree)
        first = tree.nodes[0]
        second = tree.nodes[-1]
        annotation[first] = "first"
        annotation[second] = "last"

        assert first in annotation
        assert second in annotation
        assert NodeId(0, 1) not in annotation
        assert len(annotation) == 2
        assert list(annotation) == [first, second]
        assert annotation.computed() == {first: "first", second: "last"}
        assert annotation.computed([second, NodeId(0, 1)]) == {second: "last"}

    def test_computed_rejects_nodes_outside_tree(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))

        with pytest.raises(KeyError):
            annotation.computed([NodeId(99, 99)])

    def test_contains_returns_false_for_invalid_node(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))

        assert "not-a-node" not in annotation
        assert (99, 99) not in annotation

    def test_states_are_a_live_read_only_mapping(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))
        node = NodeId(0, 0)
        states = annotation.states

        annotation[node] = "value"

        assert states[node] is EntryState.COMPUTED
        with pytest.raises(TypeError):
            states[node] = EntryState.EMPTY


class TestEntryStateTransitions:
    def test_reset_clears_computed_value(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))
        node = NodeId(0, 0)
        annotation[node] = "value"

        annotation.reset(node)

        assert annotation.states[node] is EntryState.EMPTY
        assert node not in annotation
        with pytest.raises(KeyError):
            _ = annotation[node]

    def test_reset_clears_failed_state(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))
        node = NodeId(0, 0)
        annotation.fail(node)

        annotation.reset(node)

        assert annotation.states[node] is EntryState.EMPTY

    def test_fail_discards_computed_value(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))
        node = NodeId(0, 0)
        annotation[node] = "value"

        annotation.fail(node)

        assert annotation.states[node] is EntryState.FAILED
        assert node not in annotation
        with pytest.raises(KeyError):
            _ = annotation[node]

    def test_delete_uncomputed_node_raises_keyerror(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))
        node = NodeId(0, 0)

        with pytest.raises(KeyError):
            del annotation[node]

        assert annotation.states[node] is EntryState.EMPTY

    def test_delete_failed_node_raises_keyerror(self, valid_cluster_tree):
        annotation = Annotation("topics", AnnotationTree(valid_cluster_tree))
        node = NodeId(0, 0)
        annotation.fail(node)

        with pytest.raises(KeyError):
            del annotation[node]

        assert annotation.states[node] is EntryState.FAILED


class TestIndexedAnnotation:
    def test_initial_state_is_empty(self, tree, indexed_annotation):
        assert len(indexed_annotation) == 0
        assert all(
            state is EntryState.EMPTY for state in indexed_annotation.states.values()
        )
        with pytest.raises(KeyError):
            _ = indexed_annotation[tree.nodes[0]]

    @pytest.mark.parametrize(
        ("data", "expected_type"),
        [
            (["a", "b", "c", "d"], list),
            (("a", "b", "c", "d"), tuple),
            (np.arange(12, dtype=np.int16).reshape(4, 3), np.ndarray),
        ],
    )
    def test_selection_preserves_data_container_type(self, tree, data, expected_type):
        node = tree.nodes[0]
        indexed = IndexedAnnotation("selected", {}, data, tree=tree)
        indexed.set_indices(node, [2, 0])

        result = indexed[node]

        assert isinstance(result, expected_type)
        if isinstance(data, np.ndarray):
            assert np.array_equal(result, data[[2, 0]])
            assert result.dtype == data.dtype
            assert result.shape == (2, 3)
        else:
            assert result == type(data)([data[2], data[0]])

    def test_indices_preserve_order_and_duplicates(self, indexed_annotation, tree):
        node = tree.nodes[0]
        indexed_annotation.set_indices(node, [5, 1, 5, 2])

        assert np.array_equal(indexed_annotation.indices_of(node), [5, 1, 5, 2])
        assert np.array_equal(indexed_annotation[node], [5, 1, 5, 2])

    def test_numpy_index_array_is_copied_and_read_only(self, indexed_annotation, tree):
        node = tree.nodes[0]
        supplied = np.array([3, 1], dtype=np.int64)

        indexed_annotation.set_indices(node, supplied)
        supplied[0] = 7

        stored = indexed_annotation.indices_of(node)
        assert np.array_equal(stored, [3, 1])
        assert not stored.flags.writeable
        with pytest.raises(ValueError):
            stored[0] = 0

    @pytest.mark.parametrize(
        "bad_indices",
        [
            [True, 1],
            [np.bool_(False)],
            [1.0, 2.0],
            ["1", "2"],
            np.array([True, False]),
            np.array([1.0, 2.0]),
            np.array([[0, 1]]),
            [-1],
            [8],
        ],
    )
    def test_rejects_invalid_indices(self, indexed_annotation, tree, bad_indices):
        with pytest.raises((TypeError, ValueError)):
            indexed_annotation.set_indices(tree.nodes[0], bad_indices)

    def test_accepts_empty_python_sequence(self, indexed_annotation, tree):
        node = tree.nodes[0]
        indexed_annotation.set_indices(node, [])

        assert node in indexed_annotation
        assert indexed_annotation.indices_of(node).dtype == np.dtype(np.intp)
        assert indexed_annotation.indices_of(node).size == 0
        assert indexed_annotation[node].size == 0

    def test_rejects_empty_non_integer_numpy_array(self, indexed_annotation, tree):
        with pytest.raises(ValueError, match="integer"):
            indexed_annotation.set_indices(tree.nodes[0], np.array([], dtype=float))

    def test_set_indices_replaces_membership(self, populated_indexed_annotation, tree):
        node = tree.nodes[0]
        populated_indexed_annotation.set_indices(node, [4, 2])

        assert np.array_equal(populated_indexed_annotation.indices_of(node), [4, 2])
        assert np.array_equal(populated_indexed_annotation[node], [4, 2])

    def test_delete_and_reset_clear_membership(self, indexed_annotation, tree):
        node = tree.nodes[0]
        indexed_annotation.set_indices(node, [0, 1])

        del indexed_annotation[node]

        assert indexed_annotation.states[node] is EntryState.EMPTY
        with pytest.raises(KeyError):
            _ = indexed_annotation[node]

        indexed_annotation.set_indices(node, [2])
        indexed_annotation.reset(node)
        assert indexed_annotation.states[node] is EntryState.EMPTY
        with pytest.raises(KeyError):
            _ = indexed_annotation[node]

    def test_fail_clears_membership(self, indexed_annotation, tree):
        node = tree.nodes[0]
        indexed_annotation.set_indices(node, [0, 1])

        indexed_annotation.fail(node)

        assert indexed_annotation.states[node] is EntryState.FAILED
        assert node not in indexed_annotation
        with pytest.raises(KeyError):
            _ = indexed_annotation[node]

    def test_indexed_data_is_read_only_view_for_numpy(
        self, indexed_annotation, numpy_data
    ):
        source = numpy_data
        view = indexed_annotation.indexed_data

        assert np.shares_memory(view, source)
        assert not view.flags.writeable
        with pytest.raises(ValueError):
            view[0] = 100

        # The original owner can still mutate the shared backing array.
        source[0] = 100
        assert indexed_annotation.indexed_data[0] == 100

    def test_copy_true_copies_numpy_backing_data(self, numpy_data, tree):
        source = numpy_data
        indexed_annotation = IndexedAnnotation(
            "selected", indices={}, data=numpy_data, tree=tree, copy=True
        )
        source[0] = 100

        assert indexed_annotation.indexed_data[0] == 0
        assert not np.shares_memory(indexed_annotation.indexed_data, source)

    def test_list_backing_is_shallow_copied(self, tree):
        item = object()
        source = [item, object()]
        indexed = IndexedAnnotation("selected", {}, source, tree=tree)
        source.append(object())
        node = tree.nodes[0]
        indexed.set_indices(node, [0])

        assert len(indexed.indexed_data) == 2
        assert indexed[node][0] is item

    def test_indexed_data_exposes_list_backing_collection(self, tree):
        source = ["a", "b"]
        indexed = IndexedAnnotation("selected", {}, source, tree=tree)

        assert indexed.indexed_data is indexed._data
        indexed.indexed_data[0] = "changed"
        node = tree.nodes[0]
        indexed.set_indices(node, [0])
        assert indexed[node] == ["changed"]

    def test_constructor_accepts_annotation_as_index_source(self, tree):
        indices = Annotation("indices", tree)
        for node in tree.nodes:
            indices[node] = [node.cluster % 4]

        indexed = IndexedAnnotation("selected", indices, list("abcd"))

        for node in tree.nodes:
            assert indexed[node] == [list("abcd")[node.cluster % 4]]

    def test_constructor_accepts_plain_mapping_with_tree(self, tree, numpy_data):
        mapping = {tree.nodes[0]: [3, 1]}
        indexed = IndexedAnnotation("selected", mapping, numpy_data, tree=tree)

        assert np.array_equal(indexed[tree.nodes[0]], [3, 1])

    def test_constructor_requires_tree_for_plain_mapping(self, numpy_data):
        with pytest.raises(TypeError, match="tree is required"):
            IndexedAnnotation("selected", {}, numpy_data)

    def test_constructor_rejects_indexed_annotation_as_index_source(
        self, tree, indexed_annotation, numpy_data
    ):
        indexed_annotation.set_indices(tree.nodes[0], [0, 1])

        with pytest.raises(TypeError):
            IndexedAnnotation("derived", indexed_annotation, numpy_data)

    def test_constructor_rejects_different_tree(self, tree, numpy_data):
        other_tree = AnnotationTree(
            {
                (1, 0): [(0, 0)],
                (2, 0): [(1, 0)],
            }
        )
        indices = Annotation("indices", tree)

        with pytest.raises(ValueError, match="tree"):
            IndexedAnnotation("selected", indices, numpy_data, tree=other_tree)

    def test_partition_check_allows_missing_rows(self, tree, numpy_data):
        indices = {
            tree.layer(0)[0]: [0, 1],
            tree.layer(0)[1]: [2],
        }

        indexed = IndexedAnnotation(
            "selected",
            indices,
            numpy_data,
            tree=tree,
            check_partition=True,
        )

        assert len(indexed) == 2

    def test_partition_check_rejects_overlap_between_nodes(self, tree, numpy_data):
        indices = {
            tree.layer(0)[0]: [0, 1],
            tree.layer(0)[1]: [1, 2],
        }

        with pytest.raises(ValueError):
            IndexedAnnotation(
                "selected",
                indices,
                numpy_data,
                tree=tree,
                check_partition=True,
            )

    def test_partition_check_rejects_duplicate_within_node(self, tree, numpy_data):
        indices = {tree.layer(0)[0]: [0, 0]}

        with pytest.raises(ValueError):
            IndexedAnnotation(
                "selected",
                indices,
                numpy_data,
                tree=tree,
                check_partition=True,
            )

    def test_set_indices_can_invalidate_partition(self, tree, numpy_data):
        first, second = tree.layer(0)[:2]
        indexed = IndexedAnnotation(
            "selected",
            {first: [0], second: [1]},
            numpy_data,
            tree=tree,
            check_partition=True,
        )

        indexed.set_indices(second, [0])

        with pytest.raises(ValueError):
            indexed.check_layer_partitions()


class TestEntryKinds:
    def test_annotations(self, tree, indexed_annotation):
        assert Annotation("a", tree).kind == "annotation"
        assert indexed_annotation.kind == "annotation"

    def test_corpus_entry(self):
        assert CorpusEntry("c").kind == "corpus"


class TestCorpusEntry:
    def test_starts_empty_without_a_value(self):
        entry = CorpusEntry("null_topic")
        assert entry.state is EntryState.EMPTY
        assert entry.failure_reason is None
        with pytest.raises(KeyError):
            entry.value

    def test_computed_when_made_with_a_value(self):
        entry = CorpusEntry("keyphrase_list", ["a", "b"])
        assert entry.state is EntryState.COMPUTED
        assert entry.value == ["a", "b"]

    def test_none_is_a_value(self):
        entry = CorpusEntry("x", None)
        assert entry.state is EntryState.COMPUTED
        assert entry.value is None

    def test_write_replaces_the_value(self):
        entry = CorpusEntry("x", 1)
        entry.write(2)
        assert entry.value == 2

    def test_fail_discards_the_value(self):
        entry = CorpusEntry("x", 1)
        entry.fail("embedder timed out")
        assert entry.state is EntryState.FAILED
        assert entry.failure_reason == "embedder timed out"
        with pytest.raises(KeyError):
            entry.value

    def test_write_after_fail_clears_the_failure_reason(self):
        entry = CorpusEntry("x")
        entry.fail("boom")
        entry.write(1)
        assert entry.state is EntryState.COMPUTED
        assert entry.failure_reason is None

    def test_reset(self):
        entry = CorpusEntry("x", 1)
        entry.reset()
        assert entry.state is EntryState.EMPTY
        assert entry.failure_reason is None
        with pytest.raises(KeyError):
            entry.value

    def test_repr(self):
        assert repr(CorpusEntry("x", 1)) == "CorpusEntry(name='x', state=computed)"


class TestStoreWithIndexedAnnotation:
    def test_store_accepts_indexed_annotation(self, tree):
        indexed = IndexedAnnotation("objects", {}, list("abcdefgh"), tree=tree)
        indexed.set_indices(tree.nodes[0], [0, 1])

        store = Store(tree, [indexed])

        assert store["objects"] is indexed
        assert store.objects is indexed

    def test_store_rejects_annotation_from_different_tree(self, tree):
        other_tree = AnnotationTree(
            {
                (1, 0): [(0, 0)],
                (2, 0): [(1, 0)],
            }
        )
        indexed = IndexedAnnotation("objects", {}, [1, 2], tree=other_tree)

        with pytest.raises(ValueError):
            Store(tree, [indexed])

    def test_store_replacement_accepts_indexed_annotation(
        self, indexed_annotation, tree
    ):
        first = Annotation("selected", tree)
        second = indexed_annotation
        store = Store(tree, [first])

        store.add(second, replace=True)

        assert store["selected"] is second

    def test_store_rejects_non_annotation(self, tree):

        with pytest.raises(TypeError):
            Store(tree, [object()])


class TestStoreWithCorpusEntries:
    def test_holds_both_kinds(self, tree):
        annotation = Annotation("keyphrases", tree)
        entry = CorpusEntry("keyphrase_list", ["a"])
        store = Store(tree, [annotation, entry])

        assert store["keyphrases"] is annotation
        assert store.keyphrase_list is entry
        assert store.keyphrase_list.value == ["a"]
        assert list(store) == ["keyphrases", "keyphrase_list"]
        assert len(store) == 2
        assert "keyphrase_list" in store
        assert store.get("missing") is None

    def test_one_namespace_for_both_kinds(self, tree):
        store = Store(tree)
        store.add(Annotation("keyphrases", tree))
        with pytest.raises(ValueError, match="already in the store"):
            store.add(CorpusEntry("keyphrases", []))

        store.add(CorpusEntry("keyphrase_list", []))
        with pytest.raises(ValueError, match="already in the store"):
            store.add(Annotation("keyphrase_list", tree))

    def test_replace_keeps_the_kind(self, tree):
        store = Store(tree)
        store.add(CorpusEntry("x", 1))
        store.add(CorpusEntry("x", 2), replace=True)
        assert store.x.value == 2

        with pytest.raises(TypeError, match="can't be replaced"):
            store.add(Annotation("x", tree), replace=True)

    def test_rejects_objects_that_only_look_like_entries(self, tree):
        class Imitation:
            name = "fake"
            kind = "annotation"

        with pytest.raises(TypeError, match="BaseAnnotation"):
            Store(tree).add(Imitation())

    def test_attribute_collision(self, tree):
        with pytest.raises(ValueError, match="collides"):
            Store(tree).add(CorpusEntry("add", 1))

    def test_node_views_cover_annotations_only(self, tree):
        a = Annotation("a", tree)
        a[NodeId(0, 0)] = "x"
        store = Store(tree, [a, CorpusEntry("c", 1)])

        assert store.node((0, 0)) == {"a": "x"}
        assert store.node_states((0, 0)) == {"a": EntryState.COMPUTED}
        assert store.nodes([(0, 0), (0, 1)]) == {
            NodeId(0, 0): {"a": "x"},
            NodeId(0, 1): {},
        }
        assert store.layer(1) == {node: {} for node in tree.layer(1)}

    def test_repr(self, tree):
        assert repr(Store(tree)) == "Store(empty)"

        a = Annotation("a", tree)
        a[NodeId(0, 0)] = "x"
        store = Store(tree, [a, CorpusEntry("c", 1), CorpusEntry("d")])
        assert repr(store) == "Store(a[1/12], c[computed], d[empty])"


class TestExecutorWithIndexedAnnotation:
    def test_indexed_annotation_can_be_an_executor_input(self, tree):
        indexed = IndexedAnnotation("members", {}, list("abcdefgh"), tree=tree)
        for node in tree.nodes:
            indexed.set_indices(node, [node.cluster])

        store = Store(tree, [indexed])

        class CountMembers:
            inputs = ("members",)
            outputs = ("member_count",)

            def annotate(self, unit, members):
                return {"member_count": len(members)}

        failures = Executor(store).run(CountMembers())

        assert failures == {}
        assert isinstance(store["member_count"], Annotation)
        for node in tree.nodes:
            assert store["member_count"][node] == 1

    def test_indexed_annotation_cannot_be_executor_output(
        self, indexed_annotation, tree
    ):
        store = Store(tree, [indexed_annotation])

        class WriteIndexedOutput:
            inputs = ()
            outputs = ("selected",)

            def annotate(self, unit, **kwargs):
                return {"selected": "value"}

        with pytest.raises(TypeError, match="must not be an IndexedAnnotation"):
            Executor(store).run(WriteIndexedOutput())

    def test_invalid_later_output_name_does_not_partially_modify_store(self, tree):
        store = Store(tree, [])

        class TwoOutputs:
            inputs = ()
            outputs = ("created_first", "tree")

            def annotate(self, unit, **kwargs):
                return {
                    "created_first": "first",
                    "tree": "invalid",
                }

        with pytest.raises((TypeError, ValueError, KeyError)):
            Executor(store).run(TwoOutputs())

        assert "created_first" not in store


class TestRunner:
    def test_runner_sync_executes_all_units(self):
        runner = Runner()
        outcomes = runner.run(
            [1, 2, 3],
            lambda unit: unit * 10,
        )

        assert [outcome.unit for outcome in outcomes] == [1, 2, 3]
        assert [outcome.result for outcome in outcomes] == [10, 20, 30]
        assert all(outcome.error is None for outcome in outcomes)

    def test_runner_sync_captures_individual_failures(self):
        runner = Runner()

        def invoke(unit):
            if unit == 2:
                raise ValueError("test failure")
            return unit * 10

        outcomes = runner.run([1, 2, 3], invoke)

        assert outcomes[0].result == 10
        assert outcomes[0].error is None

        assert outcomes[1].result is None
        assert isinstance(outcomes[1].error, ValueError)

        assert outcomes[2].result == 30
        assert outcomes[2].error is None

    def test_runner_sync_respects_max_concurrency(self):
        runner = Runner(max_concurrency=2)

        active = 0
        max_active = 0
        lock = threading.Lock()

        def invoke(unit):
            nonlocal active, max_active

            with lock:
                active += 1
                max_active = max(max_active, active)

            time.sleep(0.03)

            with lock:
                active -= 1

            return unit

        outcomes = runner.run(list(range(8)), invoke)

        assert [outcome.result for outcome in outcomes] == list(range(8))
        assert 1 < max_active <= 2

    def test_runner_sync_handles_empty_group(self):
        runner = Runner()

        assert runner.run([], lambda unit: unit) == []

    @pytest.mark.asyncio
    async def test_runner_async_executes_all_units(self):
        runner = Runner()

        async def invoke(unit):
            return unit * 10

        outcomes = await runner.arun([1, 2, 3], invoke)

        assert [outcome.unit for outcome in outcomes] == [1, 2, 3]
        assert [outcome.result for outcome in outcomes] == [10, 20, 30]
        assert all(outcome.error is None for outcome in outcomes)

    @pytest.mark.asyncio
    async def test_runner_async_captures_individual_failures(self):
        runner = Runner()

        async def invoke(unit):
            if unit == 2:
                raise ValueError("test failure")
            return unit * 10

        outcomes = await runner.arun([1, 2, 3], invoke)

        assert outcomes[0].result == 10
        assert outcomes[0].error is None

        assert outcomes[1].result is None
        assert isinstance(outcomes[1].error, ValueError)

        assert outcomes[2].result == 30
        assert outcomes[2].error is None

    @pytest.mark.asyncio
    async def test_runner_async_respects_max_concurrency(self):
        runner = Runner(max_concurrency=2)

        active = 0
        max_active = 0

        async def invoke(unit):
            nonlocal active, max_active

            active += 1
            max_active = max(max_active, active)

            await asyncio.sleep(0.03)

            active -= 1
            return unit

        outcomes = await runner.arun(list(range(8)), invoke)

        assert [outcome.result for outcome in outcomes] == list(range(8))
        assert 1 < max_active <= 2

    @pytest.mark.asyncio
    async def test_runner_async_handles_empty_group(self):
        runner = Runner()

        async def invoke(unit):
            return unit

        assert await runner.arun([], invoke) == []

    @pytest.mark.parametrize("max_concurrency", [0, -1])
    def test_runner_rejects_invalid_concurrency(self, max_concurrency):
        with pytest.raises(ValueError):
            Runner(max_concurrency=max_concurrency)


class TestExecutionStrategy:
    def test_layer_execution_strategy_bottom_up(self, topic_store):
        tree = topic_store.tree

        strategy = LayerExecutionStrategy(Order.BOTTOM_UP)
        groups = list(strategy.group_units(tree.nodes))

        assert len(groups) == tree.n_layers

        for layer, group in enumerate(groups):
            assert set(group) == set(tree.layer(layer))

    def test_layer_execution_strategy_top_down(self, topic_store):
        tree = topic_store.tree

        strategy = LayerExecutionStrategy(Order.TOP_DOWN)
        groups = list(strategy.group_units(tree.nodes))

        assert len(groups) == tree.n_layers

        expected_layers = reversed(range(tree.n_layers))

        for layer, group in zip(expected_layers, groups):
            assert set(group) == set(tree.layer(layer))

    def test_layer_execution_strategy_preserves_units_within_layer(self, topic_store):
        tree = topic_store.tree

        strategy = LayerExecutionStrategy(Order.BOTTOM_UP)
        groups = list(strategy.group_units(tree.nodes))

        for group in groups:
            layer = group[0].layer
            assert group == list(tree.layer(layer))

    def test_layer_execution_strategy_handles_empty_input(self, topic_store):
        strategy = LayerExecutionStrategy(Order.BOTTOM_UP)

        assert list(strategy.group_units([])) == []


class _AllValues(RunInput):
    """Test-only run input: every computed value of an annotation."""

    def read(self, annotation):
        return annotation.computed()


class _CountingCorpusInput(RunInput):
    """Test-only corpus run input that counts its reads."""

    entry_kind = "corpus"

    def __init__(self):
        self.reads = 0

    def read(self, entry):
        self.reads += 1
        return CorpusInput().read(entry)


class TestRunInputs:
    def test_entry_kinds(self):
        assert CorpusInput.entry_kind == "corpus"
        assert _AllValues.entry_kind == "annotation"
        assert NodeInput.entry_kind == "annotation"

    def test_run_and_unit_inputs_are_separate_kinds_of_input_spec(self):
        assert isinstance(CorpusInput(), InputSpec)
        assert isinstance(CorpusInput(), RunInput)
        assert not isinstance(CorpusInput(), UnitInput)
        assert isinstance(NodeInput(), UnitInput)
        assert not isinstance(NodeInput(), RunInput)

    def test_corpus_input_reads_the_value(self):
        assert CorpusInput().read(CorpusEntry("vocab", ["a"])) == ["a"]

    def test_corpus_input_not_available_unless_computed(self):
        empty = CorpusEntry("vocab")
        failed = CorpusEntry("vocab")
        failed.fail("boom")
        for entry in (empty, failed):
            with pytest.raises(NotAvailable, match="vocab"):
                CorpusInput().read(entry)

    def test_corpus_input_takes_no_from_output(self):
        with pytest.raises(TypeError):
            CorpusInput(from_output="x")

    def test_rejects_a_run_input_with_from_output(self):
        class ReadsOutput(RunInput):
            from_output = "x"

            def read(self, entry):
                return None

        class Source:
            inputs = ("y",)
            outputs = ("x",)
            input_specs = ReadsOutput()

        with pytest.raises(ValueError, match="run input.*can't use from_output"):
            parse_annotator_input_specs(Source())

    def test_rejects_a_bare_input_spec(self):
        class Source:
            inputs = ("a",)
            input_specs = InputSpec()

        with pytest.raises(TypeError, match="neither a UnitInput nor a RunInput"):
            parse_annotator_input_specs(Source())

    def test_producer_input_specs_default_to_corpus(self):
        class Source:
            inputs = ("a",)

        specs = parse_producer_input_specs(Source())

        assert isinstance(specs["a"], CorpusInput)


class TestSourceDispatch:
    def test_rejects_a_source_with_both_methods(self, topic_store):
        class Both:
            inputs = ()
            outputs = ("x",)

            def annotate(self, unit):
                return {"x": 1}

            def produce(self):
                return {"x": 1}

        with pytest.raises(TypeError, match="both"):
            Executor(topic_store).run(Both())

    def test_rejects_a_source_with_neither_method(self, topic_store):
        class Neither:
            inputs = ()
            outputs = ("x",)

        with pytest.raises(TypeError, match="neither"):
            Executor(topic_store).run(Neither())

    def test_rejects_an_unsupported_execution_mode(self, topic_store):
        class Threaded:
            inputs = ()
            outputs = ("x",)
            execution_mode = "threaded"

            def produce(self):
                return {"x": 1}

        with pytest.raises(ValueError, match="unsupported execution mode"):
            Executor(topic_store).run(Threaded())

    def test_async_only_annotator_is_told_to_set_the_mode(self, topic_store):
        class AsyncOnly:
            inputs = ("topic",)
            outputs = ("x",)

            async def aannotate(self, unit, topic):
                return {"x": 1}

        with pytest.raises(TypeError, match="set execution_mode = 'async'"):
            Executor(topic_store).run(AsyncOnly())

    def test_async_producer_needs_aproduce(self, topic_store):
        class SyncMethodOnly:
            inputs = ()
            outputs = ("x",)
            execution_mode = "async"

            def produce(self):
                return {"x": 1}

        with pytest.raises(TypeError, match="no aproduce.*set execution_mode = 'sync'"):
            Executor(topic_store).run(SyncMethodOnly())

    def test_execution_mode_chooses_between_sync_and_async_methods(self, topic_store):
        class Dual:
            inputs = ("topic",)
            outputs = ("via",)

            def __init__(self, mode):
                self.execution_mode = mode

            def annotate(self, unit, topic):
                return {"via": "sync"}

            async def aannotate(self, unit, topic):
                return {"via": "async"}

        Executor(topic_store).run(Dual("sync"))
        assert topic_store.via[NodeId(0, 0)] == "sync"

        Executor(topic_store).run(Dual("async"), rerun="all")
        assert topic_store.via[NodeId(0, 0)] == "async"


def test_executor_rejects_duplicate_outputs(topic_store):
    class Twice:
        inputs = ("topic",)
        outputs = ("x", "x")

        def annotate(self, unit, topic):
            return {"x": 1}

    with pytest.raises(ValueError, match=r"outputs has duplicate names: \['x'\]"):
        Executor(topic_store).run(Twice())
    assert "x" not in topic_store


class TestExecutorWithProducers:
    class VocabSize:
        inputs = ("vocab",)
        outputs = ("vocab_size",)

        def produce(self, vocab):
            return {"vocab_size": len(vocab)}

    class Constants:
        inputs = ()
        outputs = ("x", "y")

        def produce(self):
            return {"x": 1, "y": 2}

    class CombinesInputs:
        inputs = ("vocab", "topic")
        outputs = ("summary",)
        input_specs = {"vocab": "corpus", "topic": _AllValues()}

        def produce(self, vocab, topic):
            return {"summary": (len(vocab), len(topic))}

    class Boom:
        inputs = ("vocab",)
        outputs = ("vocab_size",)

        def produce(self, vocab):
            raise RuntimeError("boom")

    class WrongKeys:
        inputs = ()
        outputs = ("x", "y")

        def produce(self):
            return {"x": 1}

    class OptionalInput:
        inputs = ()
        optional_inputs = ("maybe",)
        outputs = ("got",)

        def produce(self, maybe=None):
            return {"got": maybe}

    class AsyncVocabSize:
        inputs = ("vocab",)
        outputs = ("vocab_size",)
        execution_mode = "async"

        async def aproduce(self, vocab):
            return {"vocab_size": len(vocab)}

    class ReadsNodeInput:
        inputs = ("topic",)
        outputs = ("x",)
        input_specs = "node"

        def produce(self, topic):
            return {"x": topic}

    class RewritesVocab:
        inputs = ("vocab",)
        outputs = ("vocab",)

        def produce(self, vocab):
            return {"vocab": vocab}

    class DeclaresOutputSpec:
        inputs = ()
        outputs = ("x",)
        output_spec = "node"

        def produce(self):
            return {"x": 1}

    class StaleContract:
        inputs = ()
        outputs = ("x",)
        algorithm_type = "corpus"

        def produce(self):
            return {"x": 1}

    @pytest.fixture
    def store(self, topic_store):
        topic_store.add(CorpusEntry("vocab", ["a", "b"]))
        return topic_store

    def test_writes_a_corpus_entry(self, store):
        assert Executor(store).run(self.VocabSize()) == {}
        assert store.vocab_size.kind == "corpus"
        assert store.vocab_size.value == 2

    def test_writes_every_output(self, store):
        assert Executor(store).run(self.Constants()) == {}
        assert (store.x.value, store.y.value) == (1, 2)

    def test_combines_corpus_and_annotation_run_inputs(self, store):
        assert Executor(store).run(self.CombinesInputs()) == {}
        assert store.summary.value == (2, 12)

    def test_output_names_rewire_outputs(self, store):
        Executor(store).run(self.VocabSize(), output_names={"vocab_size": "n"})
        assert store.n.value == 2
        assert "vocab_size" not in store

    def test_input_names_rewire_inputs(self, store):
        store.add(CorpusEntry("other", [1, 2, 3]))
        Executor(store).run(self.VocabSize(), input_names={"vocab": "other"})
        assert store.vocab_size.value == 3

    def test_failure_marks_every_output_failed(self, store):
        failures = Executor(store).run(self.Boom())

        assert failures == {"vocab_size": "RuntimeError: boom"}
        assert store.vocab_size.state is EntryState.FAILED
        assert store.vocab_size.failure_reason == "RuntimeError: boom"

    def test_unavailable_required_input_raises_and_writes_nothing(self, store):
        store.add(CorpusEntry("empty"))

        with pytest.raises(InputNotAvailable) as raised:
            Executor(store).run(self.VocabSize(), input_names={"vocab": "empty"})

        assert raised.value.input == "vocab"
        assert raised.value.entry == "empty"
        assert raised.value.state is EntryState.EMPTY
        assert "vocab_size" not in store

    def test_required_input_missing_from_the_store_raises(self, store):
        with pytest.raises(KeyError, match="nowhere"):
            Executor(store).run(self.VocabSize(), input_names={"vocab": "nowhere"})

    def test_optional_input_missing_from_the_store_is_omitted(self, store):
        assert Executor(store).run(self.OptionalInput()) == {}
        assert store.got.value is None

    def test_unavailable_optional_input_is_omitted(self, store):
        store.add(CorpusEntry("empty"))

        assert (
            Executor(store).run(self.OptionalInput(), input_names={"maybe": "empty"})
            == {}
        )
        assert store.got.value is None

    def test_wrong_keys_raise(self, store):
        with pytest.raises(ValueError, match="expected outputs"):
            Executor(store).run(self.WrongKeys())
        assert store.x.state is EntryState.EMPTY
        assert store.y.state is EntryState.EMPTY

    def test_async_producer_through_run(self, store):
        assert Executor(store).run(self.AsyncVocabSize()) == {}
        assert store.vocab_size.value == 2

    @pytest.mark.asyncio
    async def test_async_producer_through_arun(self, store):
        assert await Executor(store).arun(self.AsyncVocabSize()) == {}
        assert store.vocab_size.value == 2

    def test_rejects_nodes(self, store):
        with pytest.raises(ValueError, match="takes no nodes"):
            Executor(store).run(self.VocabSize(), nodes=[NodeId(0, 0)])

    def test_rejects_unit_inputs(self, store):
        with pytest.raises(TypeError, match="input spec 'node'.*only take run inputs"):
            Executor(store).run(self.ReadsNodeInput())

    def test_rejects_rewriting_an_input(self, store):
        with pytest.raises(ValueError, match="which this run also writes"):
            Executor(store).run(self.RewritesVocab())
        assert store.vocab.value == ["a", "b"]

    def test_rejects_output_spec(self, store):
        with pytest.raises(TypeError, match="declares output_spec"):
            Executor(store).run(self.DeclaresOutputSpec())

    def test_rejects_replaced_contract_fields(self, store):
        with pytest.raises(TypeError, match="replaced by input_specs"):
            Executor(store).run(self.StaleContract())

    def test_mismatch_error_names_the_default_spec(self, store):
        with pytest.raises(
            TypeError,
            match=r"an annotation, but its input spec is 'corpus' \(the default\)"
            r".*use a run input that reads annotations",
        ):
            Executor(store).run(self.VocabSize(), input_names={"vocab": "topic"})

    def test_rejects_writing_an_annotation(self, store):
        with pytest.raises(TypeError, match="is an annotation, but producers write"):
            Executor(store).run(self.VocabSize(), output_names={"vocab_size": "topic"})


class TestAnnotatorsWithRunInputs:
    class TagWithVocabSize:
        inputs = ("topic", "vocab_size")
        outputs = ("tagged",)
        input_specs = {"topic": "node", "vocab_size": "corpus"}

        def __init__(self):
            self.calls = 0

        def annotate(self, unit, topic, vocab_size):
            self.calls += 1
            return {"tagged": f"{topic}:{vocab_size}"}

    class AsyncTagWithVocabSize:
        inputs = ("topic", "vocab_size")
        outputs = ("tagged",)
        input_specs = {"topic": "node", "vocab_size": "corpus"}
        execution_mode = "async"

        async def aannotate(self, unit, topic, vocab_size):
            return {"tagged": f"{topic}:{vocab_size}"}

    class OptionalVocabSize:
        inputs = ("topic",)
        optional_inputs = ("vocab_size",)
        outputs = ("tagged",)
        input_specs = {"topic": "node", "vocab_size": "corpus"}

        def annotate(self, unit, topic, vocab_size="none"):
            return {"tagged": f"{topic}:{vocab_size}"}

    class LayerAndVocabSizes:
        inputs = ("topic", "vocab")
        outputs = ("sizes",)
        input_specs = {"topic": LayerInput(), "vocab": "corpus"}
        output_spec = "multinode"

        def annotate(self, unit, topic, vocab):
            return {"sizes": {node: (len(unit), len(vocab)) for node in unit}}

    class CountsAllTopics:
        inputs = ("topic",)
        outputs = ("n_topics",)
        input_specs = _AllValues()

        def annotate(self, unit, topic):
            return {"n_topics": len(topic)}

    class ReadsCorpusByDefault:
        inputs = ("vocab",)
        outputs = ("x",)

        def annotate(self, unit, vocab):
            return {"x": 1}

    class CorpusSpecReadsAnnotation:
        inputs = ("topic",)
        outputs = ("x",)
        input_specs = "corpus"

        def annotate(self, unit, topic):
            return {"x": 1}

    class WritesCorpusName:
        inputs = ()
        outputs = ("vocab",)

        def annotate(self, unit):
            return {"vocab": 1}

    @pytest.fixture
    def store(self, topic_store):
        topic_store.add(CorpusEntry("vocab", ["a", "b"]))
        topic_store.add(CorpusEntry("vocab_size", 2))
        return topic_store

    def test_producer_then_annotator(self, topic_store):
        topic_store.add(CorpusEntry("vocab", ["a", "b"]))
        executor = Executor(topic_store)

        assert executor.run(TestExecutorWithProducers.VocabSize()) == {}
        assert executor.run(self.TagWithVocabSize()) == {}
        assert topic_store.tagged[NodeId(1, 2)] == "T1-2:2"

    def test_run_input_alongside_a_layer_input(self, store):
        assert Executor(store).run(self.LayerAndVocabSizes()) == {}
        assert store.sizes[NodeId(0, 0)] == (8, 2)
        assert store.sizes[NodeId(1, 0)] == (4, 2)

    def test_run_input_is_read_once(self, store):
        counting = _CountingCorpusInput()

        class Tag:
            inputs = ("topic", "vocab_size")
            outputs = ("tagged",)
            input_specs = {"topic": "node", "vocab_size": counting}

            def annotate(self, unit, topic, vocab_size):
                return {"tagged": topic}

        assert Executor(store).run(Tag()) == {}
        assert counting.reads == 1

    def test_run_input_under_concurrency(self, store):
        executor = Executor(store, Runner(max_concurrency=4))

        assert executor.run(self.TagWithVocabSize()) == {}
        assert all(v.endswith(":2") for v in store.tagged.values())

    def test_async_annotator_with_mixed_inputs(self, store):
        assert Executor(store).run(self.AsyncTagWithVocabSize()) == {}
        assert store.tagged[NodeId(0, 0)] == "T0-0:2"

    def test_unavailable_required_run_input_raises_without_annotating(
        self, topic_store
    ):
        topic_store.add(CorpusEntry("vocab_size"))
        annotator = self.TagWithVocabSize()

        with pytest.raises(InputNotAvailable) as raised:
            Executor(topic_store).run(annotator)

        assert raised.value.input == "vocab_size"
        assert raised.value.state is EntryState.EMPTY
        assert annotator.calls == 0
        assert "tagged" not in topic_store

    def test_unavailable_optional_run_input_is_omitted(self, topic_store):
        topic_store.add(CorpusEntry("vocab_size"))

        assert Executor(topic_store).run(self.OptionalVocabSize()) == {}
        assert topic_store.tagged[NodeId(0, 0)] == "T0-0:none"

    def test_warns_when_an_explicitly_wired_optional_input_is_missing(self, store):
        with pytest.warns(UserWarning, match="nowhere"):
            Executor(store).run(
                self.OptionalVocabSize(), input_names={"vocab_size": "nowhere"}
            )

    def test_run_input_reads_the_whole_entry_whatever_the_selection(self, store):
        assert Executor(store).run(self.CountsAllTopics(), nodes=[NodeId(0, 0)]) == {}
        assert store.n_topics[NodeId(0, 0)] == 12
        assert NodeId(0, 1) not in store.n_topics

    def test_mismatch_error_names_the_default_spec_and_suggests_a_fix(self, store):
        with pytest.raises(
            TypeError,
            match=r"a corpus entry, but its input spec is 'node' \(the default\)"
            r".*\{'vocab': 'corpus'\}",
        ):
            Executor(store).run(self.ReadsCorpusByDefault())
        assert "x" not in store

    def test_corpus_spec_rejects_an_annotation(self, store):
        with pytest.raises(
            TypeError, match="an annotation, but its input spec is 'corpus'"
        ):
            Executor(store).run(self.CorpusSpecReadsAnnotation())

    def test_annotator_cannot_write_a_corpus_entry(self, store):
        with pytest.raises(TypeError, match="is a corpus entry, but annotators write"):
            Executor(store).run(self.WritesCorpusName())
        assert store.vocab.value == ["a", "b"]


class _MustNotPrepare(DescendantsInput):
    """Test-only spec that fails if it is prepared."""

    def prepare(self, annotator, annotation, nodes):
        raise AssertionError("an input reading this run's output was prepared")


class CountDescendants:
    """Counts each node and its descendants, reading its own output bottom-up."""

    inputs = ("below",)
    outputs = ("count",)
    input_specs = DescendantsInput(from_output="count")
    execution_strategy = LayerExecutionStrategy(Order.BOTTOM_UP)

    def __init__(self, fail_on=()):
        self.fail_on = set(fail_on)

    def annotate(self, unit, below):
        if unit in self.fail_on:
            raise RuntimeError("boom")
        return {"count": 1 + sum(below.values())}


class LayerTotals:
    """Groups by layer and reads its own output for each node's descendants."""

    inputs = ("topic", "below")
    outputs = ("total",)
    input_specs = {
        "topic": LayerInput(),
        "below": GroupDescendantsInput(from_output="total"),
    }
    output_spec = "multinode"

    def __init__(self, fail_layer=None, leave_out=None):
        self.fail_layer = fail_layer
        self.leave_out = leave_out

    def annotate(self, unit, topic, below):
        if unit[0].layer == self.fail_layer:
            raise RuntimeError("boom")
        return {
            "total": {
                node: 1 + sum(below[node].values())
                for node in unit
                if node != self.leave_out
            }
        }


class TestReadingThisRunsOutputs:
    def test_rejects_reading_an_entry_the_run_writes(self, topic_store):
        class RewritesTopic:
            inputs = ("topic",)
            outputs = ("topic",)

            def annotate(self, unit, topic):
                return {"topic": topic}

        with pytest.raises(ValueError, match="which this run also writes"):
            Executor(topic_store).run(RewritesTopic())

    def test_rejects_rewriting_an_optional_input(self, topic_store):
        class RewritesTopic:
            inputs = ()
            optional_inputs = ("topic",)
            outputs = ("topic",)

            def annotate(self, unit, **kwargs):
                return {"topic": "x"}

        with pytest.raises(ValueError, match="which this run also writes"):
            Executor(topic_store).run(RewritesTopic())

    def test_allows_reading_this_runs_output_with_from_output(self, topic_store):
        assert Executor(topic_store).run(CountDescendants()) == {}
        assert topic_store.count[NodeId(1, 2)] == 4

    def test_inputs_reading_this_runs_outputs_are_not_prepared(self, topic_store):
        class Counts(CountDescendants):
            input_specs = _MustNotPrepare(from_output="count")

        assert Executor(topic_store).run(Counts()) == {}

    @pytest.mark.parametrize(
        "spec",
        [
            LayerInput(from_output="x"),
            MultiNodeInput(groups="g", from_output="x"),
            PrepareMethodNodeInput(method="m", from_output="x"),
        ],
        ids=lambda spec: type(spec).__name__,
    )
    def test_rejects_preparing_or_grouping_from_this_runs_output(
        self, topic_store, spec
    ):
        class Source:
            inputs = ("y",)
            outputs = ("x",)
            input_specs = spec
            output_spec = "multinode"

            def annotate(self, unit, y):
                return {"x": {}}

        with pytest.raises(ValueError, match="which this run also writes"):
            Executor(topic_store).run(Source())
        assert "x" not in topic_store

    def test_rejected_preparation_leaves_no_outputs(self, topic_store):
        class WholeLayers:
            inputs = ("topic",)
            outputs = ("sizes",)
            input_specs = LayerInput(require_complete=True)
            output_spec = "multinode"

            def annotate(self, unit, topic):
                return {"sizes": {node: 1 for node in unit}}

        with pytest.raises(ValueError, match="only partly selected"):
            Executor(topic_store).run(WholeLayers(), nodes=[NodeId(0, 0)])
        assert "sizes" not in topic_store

    def test_failed_node_keeps_its_previous_value(self, topic_store):
        executor = Executor(topic_store)
        executor.run(CountDescendants())

        failures = executor.run(CountDescendants(fail_on={NodeId(1, 2)}), rerun="all")

        assert list(failures) == [NodeId(1, 2)]
        assert topic_store.count[NodeId(1, 2)] == 4

    def test_failed_node_without_a_previous_value_is_marked_failed(self, topic_store):
        executor = Executor(topic_store)
        executor.run(CountDescendants(), nodes=topic_store.tree.layer(0))

        executor.run(CountDescendants(fail_on={NodeId(1, 2)}))

        assert topic_store.count.states[NodeId(1, 2)] is EntryState.FAILED

    def test_failed_group_keeps_its_previous_values(self, topic_store):
        executor = Executor(topic_store)
        executor.run(LayerTotals())

        failures = executor.run(LayerTotals(fail_layer=1), rerun="all")

        assert list(failures) == [tuple(topic_store.tree.layer(1))]
        assert topic_store.total[NodeId(1, 2)] == 4

    def test_node_left_out_keeps_its_previous_value(self, topic_store):
        executor = Executor(topic_store)
        executor.run(LayerTotals())

        failures = executor.run(LayerTotals(leave_out=NodeId(0, 3)), rerun="all")

        assert failures == {NodeId(0, 3): "'total': no value returned"}
        assert topic_store.total[NodeId(0, 3)] == 1

    def test_custom_spec_declares_whether_it_reads_unit_nodes(self, topic_store):
        @dataclass(frozen=True)
        class Below(UnitInput):
            source: Optional[str] = None
            from_output: Optional[str] = None

            def gather(self, annotation, unit, prepared):
                return annotation.computed(nodes=topic_store.tree.descendants(unit))

        @dataclass(frozen=True)
        class OptedIn(Below):
            can_read_run_outputs = True

        def counter(spec):
            class Counts:
                inputs = ("below",)
                outputs = ("count",)
                input_specs = spec

                def annotate(self, unit, below):
                    return {"count": 1}

            return Counts()

        with pytest.raises(ValueError, match="can't read the run's outputs"):
            Executor(topic_store).run(counter(Below(source="count")))
        assert Executor(topic_store).run(counter(OptedIn(source="count"))) == {}


class TestAnnotationInput:
    class Reads:
        """Producer that writes the topics it read."""

        inputs = ("topic",)
        outputs = ("seen",)

        def __init__(self, spec):
            self.input_specs = {"topic": spec}

        def produce(self, topic):
            return {"seen": topic}

    class OptionallyReads:
        inputs = ()
        optional_inputs = ("topic",)
        outputs = ("seen",)
        input_specs = {"topic": AnnotationInput(layers=(0,))}

        def produce(self, topic=None):
            return {"seen": topic}

    def test_is_a_run_input_reading_annotations(self):
        assert isinstance(AnnotationInput(), RunInput)
        assert not isinstance(AnnotationInput(), UnitInput)
        assert AnnotationInput.entry_kind == "annotation"

    def test_layers_are_kept_as_a_tuple(self):
        assert AnnotationInput(layers=[0, 1]).layers == (0, 1)

    def test_reads_the_given_layers(self, topic_store):
        layer = topic_store.tree.layer(0)

        assert Executor(topic_store).run(self.Reads(AnnotationInput(layers=(0,)))) == {}

        assert topic_store.seen.value == topic_store.topic.computed(layer)
        assert topic_store.seen.value[NodeId(0, 3)] == "T0-3"

    def test_reads_the_whole_tree_by_default(self, topic_store):
        Executor(topic_store).run(self.Reads(AnnotationInput()))

        assert topic_store.seen.value == topic_store.topic.computed()
        assert len(topic_store.seen.value) == 12

    def test_reads_whole_layers_whatever_nodes_are_selected(self, topic_store):
        seen = {}

        class Annotator:
            inputs = ("topic",)
            outputs = ("x",)
            input_specs = AnnotationInput(layers=(0,))

            def annotate(self, unit, topic):
                seen[unit] = topic
                return {"x": 1}

        assert Executor(topic_store).run(Annotator(), nodes=[NodeId(1, 0)]) == {}

        assert list(seen) == [NodeId(1, 0)]
        assert seen[NodeId(1, 0)] == topic_store.topic.computed(
            topic_store.tree.layer(0)
        )

    def test_is_not_available_unless_every_node_read_is_computed(self, topic_store):
        del topic_store["topic"][NodeId(0, 3)]

        with pytest.raises(InputNotAvailable) as raised:
            Executor(topic_store).run(self.Reads(AnnotationInput(layers=(0,))))

        assert raised.value.input == "topic"
        assert "seen" not in topic_store

    def test_only_the_layers_read_need_to_be_computed(self, topic_store):
        del topic_store["topic"][NodeId(1, 0)]

        assert Executor(topic_store).run(self.Reads(AnnotationInput(layers=(0,)))) == {}

    def test_unavailable_optional_input_is_omitted(self, topic_store):
        del topic_store["topic"][NodeId(0, 3)]

        assert Executor(topic_store).run(self.OptionallyReads()) == {}
        assert topic_store.seen.value is None

    def test_a_missing_annotation_is_a_missing_input(self, topic_store):
        with pytest.raises(KeyError, match="nowhere"):
            Executor(topic_store).run(
                self.Reads(AnnotationInput(layers=(0,))),
                input_names={"topic": "nowhere"},
            )

    def test_rejects_a_layer_missing_from_the_tree(self, topic_store):
        with pytest.raises(ValueError, match=r"layers \[5\]"):
            Executor(topic_store).run(self.Reads(AnnotationInput(layers=(5,))))
        assert "seen" not in topic_store

    def test_rejects_reading_a_corpus_entry(self, topic_store):
        topic_store.add(CorpusEntry("vocab", ["a", "b"]))

        with pytest.raises(TypeError, match="a corpus entry, but its input spec"):
            Executor(topic_store).run(
                self.Reads(AnnotationInput()), input_names={"topic": "vocab"}
            )

    def test_cannot_read_what_its_run_writes(self, topic_store):
        class RewritesTopic:
            inputs = ("topic",)
            outputs = ("topic",)
            input_specs = AnnotationInput()

            def annotate(self, unit, topic):
                return {"topic": topic[unit]}

        with pytest.raises(ValueError, match="which this run also writes"):
            Executor(topic_store).run(RewritesTopic())
        assert topic_store.topic[NodeId(0, 0)] == "T0-0"


def test_store_from_clusterer_adds_each_nodes_relative_height(two_layer_clusterer):
    store = Store.from_clusterer(two_layer_clusterer)

    assert {store.relative_height[n] for n in store.tree.layer(0)} == {0.0}
    assert {store.relative_height[n] for n in store.tree.layer(1)} == {1.0}


class TestRerun:
    class Records:
        """Annotator that records the nodes it ran on."""

        inputs = ("topic",)
        outputs = ("x",)

        def __init__(self, fail_on=()):
            self.fail_on = set(fail_on)
            self.ran = []

        def annotate(self, unit, topic):
            self.ran.append(unit)
            if unit in self.fail_on:
                raise RuntimeError("boom")
            return {"x": topic}

    class CountsRuns:
        """Producer that writes how many times it has run."""

        inputs = ()
        outputs = ("runs",)

        def __init__(self):
            self.runs = 0

        def produce(self):
            self.runs += 1
            return {"runs": self.runs}

    class TwoOutputs:
        inputs = ()
        outputs = ("a", "b")

        def annotate(self, unit):
            return {"a": "new", "b": "new"}

    def test_a_second_run_does_nothing_by_default(self, topic_store):
        executor = Executor(topic_store)
        executor.run(self.Records())
        second = self.Records()

        assert executor.run(second) == {}
        assert second.ran == []

    def test_all_runs_every_node_again(self, topic_store):
        executor = Executor(topic_store)
        executor.run(self.Records())
        second = self.Records()

        executor.run(second, rerun="all")

        assert second.ran == list(topic_store.tree.nodes)

    def test_incomplete_runs_nodes_that_are_empty_or_failed(self, topic_store):
        empty, failed = NodeId(0, 0), NodeId(1, 2)
        executor = Executor(topic_store)
        executor.run(self.Records(fail_on={failed}))
        del topic_store["x"][empty]
        second = self.Records()

        assert executor.run(second) == {}
        assert second.ran == [empty, failed]
        assert len(topic_store["x"]) == len(topic_store.tree)

    def test_incomplete_runs_the_whole_group_of_a_missing_node(self, topic_store):
        executor = Executor(topic_store)
        executor.run(LayerSizeAnnotator())
        del topic_store["layer_size"][NodeId(0, 3)]
        second = LayerSizeAnnotator()

        executor.run(second)

        assert second.units == [tuple(topic_store.tree.layer(0))]

    def test_a_producer_runs_again_only_with_all(self, topic_store):
        executor = Executor(topic_store)
        producer = self.CountsRuns()

        executor.run(producer)
        assert executor.run(producer) == {}
        assert topic_store.runs.value == 1

        executor.run(producer, rerun="all")
        assert topic_store.runs.value == 2

    def test_an_async_producer_does_not_run_again_by_default(self, topic_store):
        class AsyncCountsRuns(self.CountsRuns):
            execution_mode = "async"

            async def aproduce(self):
                return self.produce()

        executor = Executor(topic_store)
        producer = AsyncCountsRuns()

        executor.run(producer)

        assert executor.run(producer) == {}
        assert topic_store.runs.value == 1

    def test_incomplete_does_not_overwrite_a_partly_seeded_store(self, topic_store):
        seeded = Annotation("a", topic_store.tree)
        seeded[NodeId(0, 0)] = "mine"
        topic_store.add(seeded)

        with pytest.raises(ValueError, match="would overwrite"):
            Executor(topic_store).run(self.TwoOutputs())
        assert topic_store.a[NodeId(0, 0)] == "mine"
        assert "b" not in topic_store
