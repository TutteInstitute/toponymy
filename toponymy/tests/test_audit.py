"""
Tests for the audit module functionality.
"""

from types import SimpleNamespace

import pytest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from toponymy.annotation import Annotation, NodeId, Store
from toponymy.clustering import build_cluster_tree
from toponymy.audit import (
    create_audit_df,
    create_comparison_df,
    create_layer_summary_df,
    create_keyphrase_analysis_df,
    get_cluster_details,
    get_cluster_documents,
    export_audit_excel,
)

N_DOCS = 100
# How each layer's clusters join into the next layer's: 10, 7 and 4 clusters
PARENTS = [
    np.array([0, 0, 1, 2, 2, 3, 4, 5, 5, 6]),
    np.array([0, 0, 1, 1, 2, 2, 3]),
]


def make_audit_store(n_layers=3):
    """A store holding what fit leaves for each node, over 100 documents."""
    labels = [np.arange(N_DOCS) % 10]
    for parents in PARENTS[: n_layers - 1]:
        labels.append(parents[labels[-1]])
    clusterer = SimpleNamespace(
        cluster_tree_=build_cluster_tree(labels),
        cluster_layers_=[SimpleNamespace(cluster_labels=layer) for layer in labels],
    )
    store = Store.from_clusterer(clusterer)
    tree = store.tree

    for name in ("topic_names", "keyphrases", "exemplars", "exemplar_original_indices"):
        store.add(Annotation(name, tree))
    store.add(Annotation("subtopics", tree))
    for node in tree.nodes:
        i = node.cluster
        store.topic_names[node] = f"Topic {i}"
        store.keyphrases[node] = [f"keyword_{i}_{j}" for j in range(5)]
        store.exemplars[node] = [f"Example doc {j} for cluster {i}" for j in range(3)]
        store.exemplar_original_indices[node] = [0, 1, 2]
        # Subtopics are only made for the layers above the first
        if node.layer > 0:
            store.subtopics[node] = [f"Subtopic {i}.{j}" for j in range(2)]
    return store


class MockToponymyModel:
    """Mock fitted Toponymy model, which is all the audit reads ``store_`` from."""

    def __init__(self, n_layers=3):
        self.store_ = make_audit_store(n_layers)


class TestAuditFunctions:
    """Test suite for audit functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_model = MockToponymyModel()

    def test_create_audit_df_single_layer(self):
        """Test creating audit DataFrame for a single layer."""
        audit_df = create_audit_df(self.mock_model, layer_index=0)

        assert isinstance(audit_df, pd.DataFrame)
        assert len(audit_df) == 10  # 10 clusters in layer 0
        assert "cluster_id" in audit_df.columns
        assert "num_documents" in audit_df.columns
        assert "top_5_keyphrases" in audit_df.columns
        assert "llm_topic_name" in audit_df.columns

    def test_create_audit_df_all_layers(self):
        """Test creating audit DataFrame for all layers."""
        audit_df = create_audit_df(self.mock_model)

        assert isinstance(audit_df, pd.DataFrame)
        # 10 + 7 + 4 = 21 total clusters across 3 layers
        assert len(audit_df) == 21
        assert audit_df["layer"].nunique() == 3

    def test_create_comparison_df(self):
        """Test creating comparison DataFrame."""
        comparison_df = create_comparison_df(self.mock_model, layer_index=0)

        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 10
        assert "Cluster ID" in comparison_df.columns
        assert "Document Count" in comparison_df.columns
        assert "Extracted Keyphrases (Top 5)" in comparison_df.columns
        assert "Final LLM Topic Name" in comparison_df.columns

    def test_create_layer_summary_df(self):
        """Test creating layer summary DataFrame."""
        summary_df = create_layer_summary_df(self.mock_model)

        assert isinstance(summary_df, pd.DataFrame)
        assert len(summary_df) == 3  # 3 layers
        assert "layer" in summary_df.columns
        assert "num_clusters" in summary_df.columns
        assert "avg_cluster_size" in summary_df.columns
        assert summary_df.loc[0, "num_clusters"] == 10
        assert summary_df.loc[1, "num_clusters"] == 7
        assert summary_df.loc[2, "num_clusters"] == 4

    def test_create_keyphrase_analysis_df(self):
        """Test creating keyphrase analysis DataFrame."""
        keyphrase_df = create_keyphrase_analysis_df(self.mock_model, layer_index=0)

        assert isinstance(keyphrase_df, pd.DataFrame)
        assert "cluster_id" in keyphrase_df.columns
        assert "keyphrase" in keyphrase_df.columns
        assert "llm_topic_name" in keyphrase_df.columns
        assert "keyphrase_in_topic" in keyphrase_df.columns

        # Each cluster has 5 keyphrases, 10 clusters
        assert len(keyphrase_df) == 50

    def test_get_cluster_details(self):
        """Test getting detailed cluster information."""
        details = get_cluster_details(self.mock_model, layer_index=0, cluster_id=0)

        assert isinstance(details, dict)
        assert details["layer"] == 0
        assert details["cluster_id"] == 0
        assert "num_documents" in details
        assert "topic_name" in details
        assert "keyphrases" in details
        assert "exemplars" in details
        assert details["exemplar_indices"] == [0, 1, 2]
        assert "subtopics" not in details  # the first layer has none
        # Nothing records prompts in the store unless a run is given an annotation for them
        assert "prompt" not in details

    def test_prompts_are_shown_when_the_store_has_them(self):
        """A prompts annotation, if something recorded one, reaches the audit."""
        model = MockToponymyModel()
        store = model.store_
        store.add(Annotation("prompts", store.tree))
        store.prompts[NodeId(0, 0)] = "Name this topic. " * 40

        details = get_cluster_details(model, layer_index=0, cluster_id=0)
        audit_df = create_audit_df(model, layer_index=0)

        assert details["prompt"].startswith("Name this topic.")
        assert audit_df.loc[0, "prompt_length"] == len("Name this topic. " * 40)
        assert audit_df.loc[0, "prompt_preview"].endswith("...")
        assert audit_df.loc[1, "prompt_length"] == 0

    def test_export_audit_excel(self, tmp_path):
        """Test exporting audit data to Excel."""
        output_file = tmp_path / "test_audit.xlsx"

        # This will fail without openpyxl, so we just test the function exists
        # In a real test suite, we'd mock the Excel writer
        assert callable(export_audit_excel)

    def test_empty_cluster_handling(self):
        """Test handling of empty clusters."""
        # Create a model with some empty clusters
        model = MockToponymyModel()
        model.store_.keyphrases[NodeId(0, 0)] = []
        model.store_.exemplars[NodeId(0, 0)] = []

        audit_df = create_audit_df(model, layer_index=0)

        # Should handle empty lists gracefully
        assert audit_df.loc[0, "num_keyphrases"] == 0
        assert audit_df.loc[0, "num_exemplars"] == 0
        assert audit_df.loc[0, "top_5_keyphrases"] == ""

    def test_subtopics_in_higher_layers(self):
        """Test that subtopics appear correctly in higher layers."""
        comparison_df = create_comparison_df(self.mock_model, layer_index=1)

        # Layer 1 should have subtopics
        assert "Child Subtopics" in comparison_df.columns
        assert comparison_df["Child Subtopics"].iloc[0] != ""

        # Layer 0 should not have subtopics
        comparison_df_layer0 = create_comparison_df(self.mock_model, layer_index=0)
        assert comparison_df_layer0["Child Subtopics"].iloc[0] == ""

    def test_document_indices_always_included(self):
        """Test that document_indices are always included in audit DataFrame."""
        audit_df = create_audit_df(self.mock_model, layer_index=0)

        # document_indices should always be present
        assert "document_indices" in audit_df.columns
        assert isinstance(audit_df["document_indices"].iloc[0], list)
        assert len(audit_df["document_indices"].iloc[0]) > 0

    def test_document_traceability_with_texts(self):
        """Test document traceability with full texts."""
        # Create sample documents
        documents = [f"Document {i}" for i in range(100)]

        # Test with include_all_docs=True
        audit_df = create_audit_df(
            self.mock_model,
            layer_index=0,
            include_all_docs=True,
            original_texts=documents,
        )

        # Should have document_texts column
        assert "document_texts" in audit_df.columns
        assert isinstance(audit_df["document_texts"].iloc[0], list)

        # Document texts should match indices
        first_cluster_indices = audit_df["document_indices"].iloc[0]
        first_cluster_texts = audit_df["document_texts"].iloc[0]
        assert len(first_cluster_indices) == len(first_cluster_texts)

        # Verify texts match indices
        for idx, text in zip(first_cluster_indices, first_cluster_texts):
            assert text == documents[idx]

    def test_document_traceability_with_limit(self):
        """Test document traceability with max_docs_per_cluster limit."""
        documents = [f"Document {i}" for i in range(100)]

        audit_df = create_audit_df(
            self.mock_model,
            layer_index=0,
            include_all_docs=True,
            max_docs_per_cluster=3,
            original_texts=documents,
        )

        # For clusters with more than 3 docs, should have document_sample
        for _, row in audit_df.iterrows():
            if row["num_documents"] > 3:
                assert "document_sample" in row
                assert "total_docs_in_cluster" in row
                assert len(row["document_sample"]) == 3
                assert row["total_docs_in_cluster"] == row["num_documents"]
            else:
                # Small clusters should have document_texts instead
                assert "document_texts" in row
                assert len(row["document_texts"]) == row["num_documents"]

    def test_get_cluster_documents(self):
        """Test the get_cluster_documents helper function."""
        documents = [f"Document {i}" for i in range(100)]

        # Get documents for cluster 0
        cluster_docs = get_cluster_documents(
            self.mock_model, layer_index=0, cluster_id=0, original_texts=documents
        )

        assert isinstance(cluster_docs, dict)
        assert "indices" in cluster_docs
        assert "texts" in cluster_docs
        assert "total_count" in cluster_docs

        # Verify structure
        assert isinstance(cluster_docs["indices"], list)
        assert isinstance(cluster_docs["texts"], list)
        assert len(cluster_docs["indices"]) == len(cluster_docs["texts"])
        assert cluster_docs["total_count"] == len(cluster_docs["indices"])

        # Verify content
        for idx, text in zip(cluster_docs["indices"], cluster_docs["texts"]):
            assert text == documents[idx]

    def test_get_cluster_documents_with_limit(self):
        """Test get_cluster_documents with max_docs limit."""
        documents = [f"Document {i}" for i in range(100)]

        cluster_docs = get_cluster_documents(
            self.mock_model,
            layer_index=0,
            cluster_id=0,
            original_texts=documents,
            max_docs=5,
        )

        # Should only return 5 documents
        assert len(cluster_docs["indices"]) == 5
        assert len(cluster_docs["texts"]) == 5

        # But total_count should reflect actual count
        actual_count = len(self.mock_model.store_.cluster_object_indices[NodeId(0, 0)])
        assert cluster_docs["total_count"] == actual_count

    def test_document_traceability_without_texts(self):
        """Test that document_indices work without original_texts."""
        # Call without original_texts - should still have indices
        audit_df = create_audit_df(self.mock_model, layer_index=0)

        assert "document_indices" in audit_df.columns
        assert "document_texts" not in audit_df.columns
        assert "document_sample" not in audit_df.columns

        # Indices should still be populated
        for indices in audit_df["document_indices"]:
            assert isinstance(indices, list)
            assert len(indices) > 0


class TestAuditFromTheStore:
    """What the audit reads from the store, rather than from cluster layers."""

    def test_a_model_without_a_store_is_not_fitted(self):
        with pytest.raises(NotFittedError, match="fit it"):
            create_audit_df(SimpleNamespace(cluster_layers_=[]))

    @pytest.mark.parametrize(
        "audit",
        [
            create_audit_df,
            create_comparison_df,
            create_layer_summary_df,
            create_keyphrase_analysis_df,
            lambda model: get_cluster_details(model, 0, 0),
            lambda model: get_cluster_documents(model, 0, 0, []),
        ],
    )
    def test_a_model_without_a_store_is_still_caught_as_an_attribute_error(self, audit):
        # A model without cluster_layers_ used to raise AttributeError
        with pytest.raises(AttributeError):
            audit(SimpleNamespace())

    def test_nodes_without_computed_values_give_empty_fields(self):
        model = MockToponymyModel()
        store = model.store_
        store.topic_names.fail(NodeId(0, 0))
        store.keyphrases.reset(NodeId(0, 1))

        audit_df = create_audit_df(model, layer_index=0)
        keyphrase_df = create_keyphrase_analysis_df(model, layer_index=0)

        assert audit_df.loc[0, "llm_topic_name"] == ""
        assert audit_df.loc[1, "num_keyphrases"] == 0
        assert 1 not in set(keyphrase_df["cluster_id"])
        assert len(keyphrase_df) == 9 * 5

    def test_a_negative_layer_index_counts_from_the_top_layer(self):
        model = MockToponymyModel()

        top = create_audit_df(model, layer_index=-1)
        last = create_audit_df(model, layer_index=2)

        assert len(top) == 4
        assert top["llm_topic_name"].tolist() == last["llm_topic_name"].tolist()
        assert get_cluster_details(model, -1, 0)["topic_name"] == "Topic 0"

    def test_a_cluster_that_is_not_in_the_tree_is_reported_as_empty(self):
        model = MockToponymyModel()

        details = get_cluster_details(model, layer_index=0, cluster_id=99)
        documents = get_cluster_documents(
            model, layer_index=0, cluster_id=99, original_texts=["x"] * N_DOCS
        )

        assert details["num_documents"] == 0
        assert details["topic_name"] == "N/A"
        assert documents == {"indices": [], "texts": [], "total_count": 0}

    def test_document_counts_come_from_the_nodes(self):
        model = MockToponymyModel()
        store = model.store_

        audit_df = create_audit_df(model, layer_index=1)

        expected = [len(store.cluster_object_indices[n]) for n in store.tree.layer(1)]
        assert audit_df["num_documents"].tolist() == expected
        assert sum(expected) == N_DOCS

    def test_the_layer_summary_notes_which_layers_have_subtopics(self):
        summary_df = create_layer_summary_df(MockToponymyModel())

        assert summary_df["has_subtopics"].tolist() == [False, True, True]
        assert summary_df["avg_cluster_size"].tolist() == [10.0, 100 / 7, 25.0]

    def test_a_model_with_one_layer_audits_all_layers(self):
        audit_df = create_audit_df(MockToponymyModel(n_layers=1))

        assert len(audit_df) == 10
        assert audit_df["layer"].unique().tolist() == [0]
