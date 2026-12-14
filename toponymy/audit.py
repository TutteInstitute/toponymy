"""
Audit functionality for Toponymy - Compare intermediate results with LLM outputs
for transparency and debugging purposes.

The audit reads the annotation store of a fitted Toponymy model, ``store_``, rather
than its cluster layers.
"""

import pandas as pd
from typing import Optional, List, Dict, Union

from sklearn.exceptions import NotFittedError

from toponymy.annotation import NodeId


def _store_of(toponymy_instance):
    store = getattr(toponymy_instance, "store_", None)
    if store is None:
        raise NotFittedError(
            "the Toponymy model has no annotation store; fit it before auditing it"
        )
    return store


def _layer_nodes(store, layer_index: int):
    """The nodes of one layer, in cluster order; negative indices count from the top."""
    layer_ids = list(store.tree.layer_ids)
    return tuple(store.tree.layer(layer_ids[layer_index]))


def _computed(store, name: str, nodes) -> Dict:
    """The computed values of a store annotation for the nodes, {} if it isn't there."""
    if name not in store:
        return {}
    return dict(store[name].computed(nodes))


def _document_indices(store, nodes) -> Dict:
    """The sorted positions in the corpus of each node's documents."""
    return {
        node: sorted(int(i) for i in indices)
        for node, indices in _computed(store, "cluster_object_indices", nodes).items()
    }


def create_cluster_audit_df(
    toponymy_instance,
    layer_index: int = 0,
    include_all_docs: bool = False,
    max_docs_per_cluster: Optional[int] = None,
    original_texts: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Create a DataFrame comparing intermediate results with LLM outputs for a specific layer.

    Each row represents one cluster with columns showing:
    - Cluster metadata (id, size)
    - Intermediate results (keyphrases, exemplars, subtopics)
    - LLM results (final topic name)
    - Optional: document indices and texts for full traceability

    Args:
        toponymy_instance: Fitted Toponymy model
        layer_index: Which layer to audit (default: 0)
        include_all_docs: If True, includes document texts for each cluster (default: False)
        max_docs_per_cluster: Maximum number of documents to show per cluster (default: None)
        original_texts: Original document texts for traceability (required if include_all_docs=True)

    Returns:
        pd.DataFrame with audit information
    """
    store = _store_of(toponymy_instance)
    nodes = _layer_nodes(store, layer_index)
    names = _computed(store, "topic_names", nodes)
    all_keyphrases = _computed(store, "keyphrases", nodes)
    all_exemplars = _computed(store, "exemplars", nodes)
    all_subtopics = _computed(store, "subtopics", nodes)
    all_prompts = _computed(store, "prompts", nodes)
    all_document_indices = _document_indices(store, nodes)

    audit_data = []

    for node in nodes:
        cluster_idx = node.cluster

        # Extract intermediate data
        keyphrases = list(all_keyphrases.get(node, []))
        exemplars = list(all_exemplars.get(node, []))

        # Subtopics are only available for layers above the first
        subtopics = list(all_subtopics.get(node, []))

        # Documents in the cluster
        document_indices = all_document_indices.get(node, [])
        num_docs = len(document_indices)

        # The store keeps prompts only if something recorded them
        prompt = str(all_prompts[node]) if node in all_prompts else ""

        # Build the audit row data
        row_data = {
            # Metadata
            "layer": layer_index,
            "cluster_id": cluster_idx,
            "num_documents": num_docs,
            # Intermediate results
            "top_5_keyphrases": ", ".join(keyphrases[:5]),
            "all_keyphrases": keyphrases,
            "num_keyphrases": len(keyphrases),
            "num_exemplars": len(exemplars),
            "first_exemplar": exemplars[0][:300] + "..." if exemplars else "",
            "subtopics_list": subtopics[:5],
            "subtopics_text": ", ".join(subtopics[:5]),
            # LLM input/output
            "prompt_preview": prompt[:500] + "..." if len(prompt) > 500 else prompt,
            "prompt_length": len(prompt),
            "llm_topic_name": names.get(node, ""),
            # Document traceability
            "document_indices": document_indices,
        }

        # Add document texts if requested
        if include_all_docs and original_texts:
            doc_texts = [original_texts[i] for i in document_indices]
            if max_docs_per_cluster and len(doc_texts) > max_docs_per_cluster:
                row_data["document_sample"] = doc_texts[:max_docs_per_cluster]
                row_data["total_docs_in_cluster"] = len(doc_texts)
            else:
                row_data["document_texts"] = doc_texts

        audit_data.append(row_data)

    return pd.DataFrame(audit_data)


def create_audit_df(
    toponymy_instance,
    layer_index: Optional[int] = None,
    include_all_docs: bool = False,
    max_docs_per_cluster: Optional[int] = None,
    original_texts: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Create audit DataFrame for one or all layers.

    Args:
        toponymy_instance: Fitted Toponymy model
        layer_index: Specific layer to audit. If None, audits all layers.
        include_all_docs: If True, includes document texts for each cluster (default: False)
        max_docs_per_cluster: Maximum number of documents to show per cluster (default: None)
        original_texts: Original document texts for traceability (required if include_all_docs=True)

    Returns:
        pd.DataFrame with audit information

    Example:
        >>> from toponymy import Toponymy
        >>> from toponymy.audit import create_audit_df
        >>> # After fitting a Toponymy model
        >>> audit_df = create_audit_df(topic_model, layer_index=0)
        >>> print(audit_df[['cluster_id', 'num_documents', 'llm_topic_name']].head())
           cluster_id  num_documents          llm_topic_name
        0           0            245    NHL Hockey Discussion
        1           1            189  Windows Software Support

        >>> # Include all documents
        >>> audit_df = create_audit_df(topic_model, include_all_docs=True, original_texts=documents)
        >>> print(audit_df['document_indices'][0])  # List of document indices for cluster 0
        [2, 15, 27, 45, ...]
    """
    if layer_index is not None:
        return create_cluster_audit_df(
            toponymy_instance,
            layer_index,
            include_all_docs=include_all_docs,
            max_docs_per_cluster=max_docs_per_cluster,
            original_texts=original_texts,
        )

    # Audit all layers
    all_layers = []
    for layer_idx in range(len(list(_store_of(toponymy_instance).tree.layer_ids))):
        layer_df = create_cluster_audit_df(
            toponymy_instance,
            layer_idx,
            include_all_docs=include_all_docs,
            max_docs_per_cluster=max_docs_per_cluster,
            original_texts=original_texts,
        )
        all_layers.append(layer_df)

    return pd.concat(all_layers, ignore_index=True)


def create_comparison_df(toponymy_instance, layer_index: int = 0) -> pd.DataFrame:
    """
    Create a simplified DataFrame showing intermediate vs LLM results side by side.

    Args:
        toponymy_instance: Fitted Toponymy model
        layer_index: Which layer to analyze

    Returns:
        pd.DataFrame with side-by-side comparison
    """
    audit_df = create_cluster_audit_df(toponymy_instance, layer_index)

    # Select key columns for comparison
    comparison_df = audit_df[
        [
            "cluster_id",
            "num_documents",
            "top_5_keyphrases",
            "num_exemplars",
            "subtopics_text",
            "llm_topic_name",
        ]
    ].copy()

    # Rename for clarity
    comparison_df.columns = [
        "Cluster ID",
        "Document Count",
        "Extracted Keyphrases (Top 5)",
        "Exemplar Count",
        "Child Subtopics",
        "Final LLM Topic Name",
    ]

    return comparison_df


def create_keyphrase_analysis_df(
    toponymy_instance, layer_index: int = 0
) -> pd.DataFrame:
    """
    Analyze how keyphrases relate to final topic names.

    Args:
        toponymy_instance: Fitted Toponymy model
        layer_index: Which layer to analyze

    Returns:
        pd.DataFrame showing keyphrase to topic name mapping
    """
    store = _store_of(toponymy_instance)
    nodes = _layer_nodes(store, layer_index)
    names = _computed(store, "topic_names", nodes)
    all_keyphrases = _computed(store, "keyphrases", nodes)

    keyphrase_data = []

    for node in nodes:
        if node in all_keyphrases:
            keyphrases = all_keyphrases[node]
            topic_name = names.get(node, "")

            for kp in keyphrases[:10]:  # Top 10 keyphrases per cluster
                keyphrase_data.append(
                    {
                        "cluster_id": node.cluster,
                        "keyphrase": kp,
                        "llm_topic_name": topic_name,
                        "keyphrase_in_topic": kp.lower() in topic_name.lower(),
                    }
                )

    return pd.DataFrame(keyphrase_data)


def create_layer_summary_df(toponymy_instance) -> pd.DataFrame:
    """
    Create a summary DataFrame showing statistics for each layer.

    Args:
        toponymy_instance: Fitted Toponymy model

    Returns:
        pd.DataFrame with layer-level statistics
    """
    store = _store_of(toponymy_instance)
    summary_data = []

    for layer_idx in range(len(list(store.tree.layer_ids))):
        nodes = _layer_nodes(store, layer_idx)
        document_indices = _document_indices(store, nodes)
        names = _computed(store, "topic_names", nodes)

        # Clusters are the nodes of the layer; unclustered documents are in none
        unique_clusters = len(nodes)
        cluster_sizes = [len(document_indices.get(node, [])) for node in nodes]
        topic_names = [names.get(node, "") for node in nodes]

        summary_data.append(
            {
                "layer": layer_idx,
                "num_clusters": unique_clusters,
                "avg_cluster_size": (
                    sum(cluster_sizes) / len(cluster_sizes) if cluster_sizes else 0
                ),
                "min_cluster_size": min(cluster_sizes) if cluster_sizes else 0,
                "max_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
                "unique_topic_names": len(set(topic_names)),
                "duplicate_topic_names": len(topic_names) - len(set(topic_names)),
                "has_subtopics": bool(_computed(store, "subtopics", nodes)),
            }
        )

    return pd.DataFrame(summary_data)


def export_audit_excel(toponymy_instance, filename: str = "toponymy_audit.xlsx"):
    """
    Export comprehensive audit data to an Excel file with multiple sheets.

    Args:
        toponymy_instance: Fitted Toponymy model
        filename: Output Excel filename
    """
    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        # Summary sheet
        summary_df = create_layer_summary_df(toponymy_instance)
        summary_df.to_excel(writer, sheet_name="Layer Summary", index=False)

        # Full audit data
        full_audit_df = create_audit_df(toponymy_instance)
        full_audit_df.to_excel(writer, sheet_name="Full Audit", index=False)

        # Comparison for each layer
        for layer_idx in range(len(list(_store_of(toponymy_instance).tree.layer_ids))):
            comparison_df = create_comparison_df(toponymy_instance, layer_idx)
            comparison_df.to_excel(
                writer, sheet_name=f"Layer {layer_idx} Comparison", index=False
            )

            # Add keyphrase analysis for first few layers
            if layer_idx < 3:
                kp_df = create_keyphrase_analysis_df(toponymy_instance, layer_idx)
                kp_df.to_excel(
                    writer, sheet_name=f"Layer {layer_idx} Keyphrases", index=False
                )

    print(f"Audit data exported to {filename}")


def get_cluster_documents(
    toponymy_instance,
    layer_index: int,
    cluster_id: int,
    original_texts: List[str],
    max_docs: Optional[int] = None,
) -> Dict[str, Union[List[int], List[str]]]:
    """
    Get all documents belonging to a specific cluster.

    Args:
        toponymy_instance: Fitted Toponymy model
        layer_index: Layer containing the cluster
        cluster_id: ID of the cluster
        original_texts: Original document texts
        max_docs: Maximum number of documents to return (default: None returns all)

    Returns:
        Dictionary containing:
        - 'indices': List of document indices in the cluster
        - 'texts': List of document texts
        - 'total_count': Total number of documents in cluster

    Example:
        >>> cluster_docs = get_cluster_documents(model, 0, 5, documents)
        >>> print(f"Cluster 5 has {cluster_docs['total_count']} documents")
        >>> for idx, text in zip(cluster_docs['indices'][:3], cluster_docs['texts'][:3]):
        ...     print(f"Doc {idx}: {text[:50]}...")
    """
    store = _store_of(toponymy_instance)
    layer_id = list(store.tree.layer_ids)[layer_index]

    # Get all document indices for this cluster
    node = NodeId(layer_id, cluster_id)
    doc_indices = _document_indices(store, [node]) if node in store.tree else {}
    doc_indices = doc_indices.get(node, [])

    # Apply max_docs limit if specified
    if max_docs and len(doc_indices) > max_docs:
        limited_indices = doc_indices[:max_docs]
        doc_texts = [original_texts[i] for i in limited_indices]
        return {
            "indices": limited_indices,
            "texts": doc_texts,
            "total_count": len(doc_indices),
        }

    doc_texts = [original_texts[i] for i in doc_indices]
    return {"indices": doc_indices, "texts": doc_texts, "total_count": len(doc_indices)}


def get_cluster_details(toponymy_instance, layer_index: int, cluster_id: int) -> Dict:
    """
    Get detailed audit information for a specific cluster.

    Args:
        toponymy_instance: Fitted Toponymy model
        layer_index: Layer containing the cluster
        cluster_id: ID of the cluster to inspect

    Returns:
        Dictionary with detailed cluster information
    """
    store = _store_of(toponymy_instance)
    layer_id = list(store.tree.layer_ids)[layer_index]
    node = NodeId(layer_id, cluster_id)
    nodes = [node] if node in store.tree else []

    names = _computed(store, "topic_names", nodes)
    document_indices = _document_indices(store, nodes)

    details = {
        "layer": layer_index,
        "cluster_id": cluster_id,
        "num_documents": len(document_indices.get(node, [])),
        "topic_name": names.get(node, "N/A"),
    }

    # Add intermediate data
    keyphrases = _computed(store, "keyphrases", nodes)
    if node in keyphrases:
        details["keyphrases"] = keyphrases[node]

    exemplars = _computed(store, "exemplars", nodes)
    if node in exemplars:
        details["exemplars"] = exemplars[node]
        details["exemplar_indices"] = _computed(
            store, "exemplar_original_indices", nodes
        ).get(node, [])

    subtopics = _computed(store, "subtopics", nodes)
    if node in subtopics:
        details["subtopics"] = subtopics[node]

    # The store keeps prompts only if something recorded them
    prompts = _computed(store, "prompts", nodes)
    if node in prompts:
        details["prompt"] = prompts[node]

    return details
