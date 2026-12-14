"""Temporary bridge that copies annotations between the store and the legacy layers.

Remove once the prompt templates read from the annotation store.
"""

from toponymy.annotation import Annotation, EntryState
from toponymy.cluster_layer import ClusterLayerText
from toponymy.keyphrases import KeyphraseBuilder


def copy_layers_to_store(store, layers, name, attribute) -> None:
    """Copies each layer's ``attribute`` into ``store[name]`` for the nodes no annotator computed."""
    if name not in store:
        store.add(Annotation(name, store.tree))
    annotation = store[name]
    for layer_id, layer in enumerate(layers):
        nodes = store.tree.layer(layer_id)
        for node, value in zip(nodes, getattr(layer, attribute), strict=True):
            if annotation.states[node] is not EntryState.COMPUTED:
                annotation[node] = value


def has_stock_exemplars(layer) -> bool:
    """False for layer classes that override make_exemplar_texts."""
    return type(layer).make_exemplar_texts is ClusterLayerText.make_exemplar_texts


def copy_exemplars_to_layers(store, layers) -> None:
    """Copies the store's exemplars onto the layers whose exemplars were annotated."""
    for layer_id, layer in enumerate(layers):
        if has_stock_exemplars(layer):
            nodes = store.tree.layer(layer_id)
            layer.exemplars = [store.exemplars[node] for node in nodes]
            layer.exemplar_indices = [
                store.exemplar_original_indices[node] for node in nodes
            ]


def has_stock_keyphrases(layer) -> bool:
    """False for layer classes that override make_keyphrases."""
    return type(layer).make_keyphrases is ClusterLayerText.make_keyphrases


def copy_keyphrases_to_layers(store, layers) -> None:
    """Copies the store's keyphrases onto the layers whose keyphrases were annotated."""
    for layer_id, layer in enumerate(layers):
        if has_stock_keyphrases(layer):
            layer.keyphrases = [
                store.keyphrases[node] for node in store.tree.layer(layer_id)
            ]


def copy_subtopics_to_layers(store, layers) -> None:
    """Copies the store's subtopics onto the layers above layer 0."""
    for layer_id, layer in enumerate(layers[1:], 1):
        layer.subtopics = [store.subtopics[node] for node in store.tree.layer(layer_id)]


def copy_topics_to_layers(store, layers) -> None:
    """Copies the store's topics, and any summaries, onto the layers whose topics were annotated."""
    copied = [
        (store_name, layer_name)
        for store_name, layer_name in [
            ("topic_names", "topic_names"),
            ("topic_summaries", "topic_summaries"),
            ("topic_explanations", "topic_explanations"),
        ]
        if store_name in store
    ]
    for layer_id, layer in enumerate(layers):
        for store_name, layer_name in copied:
            annotation = store[store_name]
            setattr(
                layer,
                layer_name,
                [
                    (
                        annotation[node]
                        if annotation.states[node] == EntryState.COMPUTED
                        else ""
                    )
                    for node in store.tree.layer(layer_id)
                ],
            )


def has_producer_builder(builder):
    """Whether a keyphrase builder can run as a producer.

    It must have a produce method. A KeyphraseBuilder subclass that overrides
    the legacy fit or fit_transform without also overriding produce returns False.
    """
    produce = getattr(type(builder), "produce", None)
    if not callable(produce):
        return False
    if isinstance(builder, KeyphraseBuilder):
        overrides_fit = (
            type(builder).fit is not KeyphraseBuilder.fit
            or type(builder).fit_transform is not KeyphraseBuilder.fit_transform
        )
        overrides_produce = type(builder).produce is not KeyphraseBuilder.produce
        return overrides_produce or not overrides_fit
    return True


def copy_keyphrase_corpus_to_model(store, model):
    """Copies the keyphrase corpus from the store to the model's attributes."""
    model.object_x_keyphrase_matrix_ = store.object_x_keyphrase_matrix.value
    model.keyphrase_list_ = store.keyphrase_list.value
    model.keyphrase_vectors_ = store.keyphrase_vectors.value
