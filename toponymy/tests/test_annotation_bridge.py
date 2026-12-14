from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse

from toponymy._annotation_bridge import copy_layers_to_store
from toponymy.annotation import Annotation, Store, AnnotationTree
from toponymy.audit import create_audit_df
from toponymy.cluster_layer import ClusterLayerSummaryText, ClusterLayerText
from toponymy.clustering import build_cluster_tree, centroids_from_labels
from toponymy.exemplar_texts import DiverseExemplarAnnotator, diverse_exemplars
from toponymy.keyphrases import (
    BM25KeyphraseAnnotator,
    CentralKeyphraseAnnotator,
    InformationWeightedKeyphraseAnnotator,
    KeyphraseBuilder,
    SubmodularKeyphraseAnnotator,
)
from toponymy.tests.helpers.dummy_wrappers import CountingNamer, SummaryCountingNamer
from toponymy.toponymy import Toponymy, _keyphrase_annotator, _with_null_topic


@pytest.fixture(scope="module")
def fitted_clusterer(clusterer, clusterable_vectors, object_vectors):
    clusterer.fit(
        clusterable_vectors, object_vectors, show_progress_bar=False, verbose=False
    )
    return clusterer


@pytest.fixture
def make_model(llm, embedder, fitted_clusterer):
    def make(**kwargs):
        return Toponymy(
            llm,
            embedder,
            fitted_clusterer,
            keyphrase_builder=KeyphraseBuilder(n_jobs=1, embedder=embedder),
            verbose=False,
            **kwargs,
        )

    return make


@pytest.fixture
def make_counting_model(embedder, fitted_clusterer):
    def make(namer, clusterer=fitted_clusterer, **kwargs):
        return Toponymy(
            namer,
            embedder,
            clusterer,
            keyphrase_builder=KeyphraseBuilder(n_jobs=1, embedder=embedder),
            verbose=False,
            **kwargs,
        )

    return make


@pytest.fixture
def make_prefit_clusterer(fitted_clusterer, object_vectors):
    """Make a prefit clusterer whose layer i joins 2**i layer 0 clusters of the shared one."""
    fine = fitted_clusterer.cluster_layers_[0].cluster_labels

    def make(n_layers, layer_class=ClusterLayerText):
        labels = [np.where(fine >= 0, fine // 2**i, -1) for i in range(n_layers)]
        return SimpleNamespace(
            cluster_layers_=[
                layer_class(
                    layer_labels, centroids_from_labels(layer_labels, object_vectors), i
                )
                for i, layer_labels in enumerate(labels)
            ],
            cluster_tree_=build_cluster_tree(labels),
        )

    return make


def test_copy_layers_to_store_fills_only_nodes_no_annotator_computed():
    tree = AnnotationTree({(1, 0): [(0, 0), (0, 1)]})
    store = Store(tree)
    keyphrases = Annotation("keyphrases", tree)
    keyphrases[(0, 0)] = ["annotated"]
    store.add(keyphrases)
    layers = [SimpleNamespace(keyphrases=[["legacy a"], ["legacy b"]])]

    copy_layers_to_store(store, layers, "keyphrases", "keyphrases")

    assert store.keyphrases[(0, 0)] == ["annotated"]
    assert store.keyphrases[(0, 1)] == ["legacy b"]


@pytest.mark.parametrize(
    "method", ["central", "facility_location", "saturated_coverage"]
)
def test_fit_exemplars_match_the_layer_method(
    make_model, all_sentences, object_vectors, clusterable_vectors, method
):
    model = make_model().fit(
        all_sentences, object_vectors, clusterable_vectors, exemplar_method=method
    )

    for layer in model.cluster_layers_:
        expected = ClusterLayerText.make_exemplar_texts(
            layer, all_sentences, object_vectors, method=method
        )
        assert (layer.exemplars, layer.exemplar_indices) == expected


def test_fit_rejects_an_unknown_exemplar_method(
    make_model, all_sentences, object_vectors, clusterable_vectors
):
    with pytest.raises(ValueError, match="Unknown exemplar generation method"):
        make_model().fit(
            all_sentences,
            object_vectors,
            clusterable_vectors,
            exemplar_method="nonsense",
        )


def test_fit_reports_failed_exemplar_nodes(
    make_model, fitted_clusterer, all_sentences, object_vectors, clusterable_vectors
):
    layer = fitted_clusterer.cluster_layers_[1]
    layer.object_to_text_function = lambda objects: 1 / 0
    try:
        with pytest.raises(RuntimeError, match="ZeroDivisionError"):
            make_model().fit(all_sentences, object_vectors, clusterable_vectors)
    finally:
        layer.object_to_text_function = None


def test_fit_leaves_custom_layer_classes_alone(
    make_model, fitted_clusterer, all_sentences, object_vectors, clusterable_vectors
):
    class CustomLayer(ClusterLayerText):
        def make_exemplar_texts(self, objects, object_vectors, method="central"):
            self.custom_method = method
            return super().make_exemplar_texts(objects, object_vectors, method=method)

    layer = fitted_clusterer.cluster_layers_[-1]
    layer.__class__ = CustomLayer
    try:
        with pytest.warns(DeprecationWarning, match="CustomLayer"):
            model = make_model().fit(
                all_sentences,
                object_vectors,
                clusterable_vectors,
                exemplar_method="random",
            )
    finally:
        layer.__class__ = ClusterLayerText

    assert layer.custom_method == "random"
    nodes = model.store_.tree.layer(len(model.cluster_layers_) - 1)
    assert [model.store_.exemplars[node] for node in nodes] == layer.exemplars
    assert [
        model.store_.exemplar_original_indices[node] for node in nodes
    ] == layer.exemplar_indices


# One fit per annotator class; the keyphrases of each method are checked against the
# legacy functions in test_keyphrase_annotators.py. Fits are slow on CI, so they are few.
@pytest.mark.parametrize(
    "method", ["information_weighted", "central", "bm25", "facility_location"]
)
def test_fit_keyphrases_match_the_layer_method(
    make_model, monkeypatch, all_sentences, object_vectors, clusterable_vectors, method
):
    legacy = ClusterLayerText.make_keyphrases
    calls = []

    def counting(self, *args, **kwargs):
        calls.append(self)
        return legacy(self, *args, **kwargs)

    monkeypatch.setattr(ClusterLayerText, "make_keyphrases", counting)
    model = make_model().fit(
        all_sentences, object_vectors, clusterable_vectors, keyphrase_method=method
    )
    monkeypatch.setattr(ClusterLayerText, "make_keyphrases", legacy)

    assert calls == []
    for layer_id, layer in enumerate(model.cluster_layers_):
        fitted = layer.keyphrases
        expected = legacy(
            layer,
            model.keyphrase_list_,
            model.object_x_keyphrase_matrix_,
            model.keyphrase_vectors_.copy(),
            model.embedding_model,
            method=method,
        )
        assert fitted == [list(map(str, phrases)) for phrases in expected]
        nodes = model.store_.tree.layer(layer_id)
        assert [model.store_.keyphrases[node] for node in nodes] == fitted


@pytest.mark.parametrize(
    "method, annotator_class, settings",
    [
        (
            "information_weighted",
            InformationWeightedKeyphraseAnnotator,
            {"max_alpha": 0.7},
        ),
        ("central", CentralKeyphraseAnnotator, {"diversify_alpha": 0.7}),
        ("bm25", BM25KeyphraseAnnotator, {"diversify_alpha": 0.7}),
        ("saturated_coverage", SubmodularKeyphraseAnnotator, {}),
        ("facility_location", SubmodularKeyphraseAnnotator, {}),
        ("graph_cut", SubmodularKeyphraseAnnotator, {}),
    ],
)
def test_keyphrase_annotator_for_each_method_uses_the_layer_settings(
    method, annotator_class, settings
):
    fitted = SimpleNamespace(
        object_x_keyphrase_matrix_=scipy.sparse.csr_matrix((3, 2)),
        keyphrase_list_=["a", "b"],
        keyphrase_vectors_=np.zeros((2, 2)),
    )
    layer = ClusterLayerText(
        np.zeros(3, dtype=int),
        np.zeros((1, 2)),
        0,
        n_keyphrases=5,
        keyphrase_diversify_alpha=0.7,
    )

    annotator = _keyphrase_annotator(method, fitted, None, layer)

    assert type(annotator) is annotator_class
    assert annotator.n_keyphrases == 5
    assert {name: getattr(annotator, name) for name in settings} == settings
    if annotator_class is SubmodularKeyphraseAnnotator:
        assert annotator.submodular_function == method


def test_fit_rejects_an_unknown_keyphrase_method(
    make_model, all_sentences, object_vectors, clusterable_vectors
):
    with pytest.raises(ValueError, match="Unknown keyphrase generation method"):
        make_model().fit(
            all_sentences,
            object_vectors,
            clusterable_vectors,
            keyphrase_method="nonsense",
        )


def test_fit_leaves_custom_keyphrase_layers_alone(
    make_model, fitted_clusterer, all_sentences, object_vectors, clusterable_vectors
):
    class CustomLayer(ClusterLayerText):
        def make_keyphrases(self, *args, **kwargs):
            self.custom_keyphrases = True
            return super().make_keyphrases(*args, **kwargs)

    layer = fitted_clusterer.cluster_layers_[-1]
    layer.__class__ = CustomLayer
    try:
        with pytest.warns(DeprecationWarning, match="CustomLayer"):
            model = make_model().fit(all_sentences, object_vectors, clusterable_vectors)
    finally:
        layer.__class__ = ClusterLayerText

    assert layer.custom_keyphrases
    nodes = model.store_.tree.layer(len(model.cluster_layers_) - 1)
    assert [model.store_.keyphrases[node] for node in nodes] == layer.keyphrases


def test_fit_rejects_keyphrase_method_with_keyphrase_annotators(
    make_model, embedder, all_sentences, object_vectors, clusterable_vectors
):
    builder = KeyphraseBuilder(n_jobs=1, embedder=embedder)
    builder.fit_transform(all_sentences)
    model = make_model(
        annotators=[
            DiverseExemplarAnnotator(),
            CentralKeyphraseAnnotator(builder, embedder),
        ]
    )

    with pytest.raises(ValueError, match="keyphrase_method cannot be combined"):
        model.fit(
            all_sentences,
            object_vectors,
            clusterable_vectors,
            keyphrase_method="central",
        )


@pytest.mark.parametrize(
    "method", ["central", "facility_location", "saturated_coverage"]
)
def test_fit_subtopics_match_the_layer_method(
    make_counting_model,
    embedder,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    method,
):
    model = make_counting_model(CountingNamer()).fit(
        all_sentences, object_vectors, clusterable_vectors, subtopic_method=method
    )

    names = model.topic_names_[0]
    name_vectors = embedder.encode(names)
    for layer_id, layer in enumerate(model.cluster_layers_[1:], 1):
        fitted = layer.subtopics
        expected = ClusterLayerText.make_subtopics(
            layer,
            names,
            model.cluster_layers_[0].cluster_labels,
            name_vectors,
            method=method,
        )
        assert fitted == [list(map(str, phrases)) for phrases in expected]
        nodes = model.store_.tree.layer(layer_id)
        assert [model.store_.subtopics[node] for node in nodes] == expected


def test_fit_prompts_above_layer_1_list_the_subtopics(
    make_counting_model,
    make_prefit_clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    # Subtopics reach the prompts from layer 2 up, and the shared clusterer has two layers
    namer = CountingNamer()
    make_counting_model(namer, make_prefit_clusterer(3)).fit(
        all_sentences, object_vectors, clusterable_vectors
    )

    assert any("miscellaneous detailed subtopics" in str(p) for p in namer.prompts)


def test_fit_gives_clashing_topics_distinct_names(
    make_counting_model,
    make_prefit_clusterer,
    embedder,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    namer = CountingNamer(name="Same topic")
    model = make_counting_model(namer, make_prefit_clusterer(3)).fit(
        all_sentences, object_vectors, clusterable_vectors
    )

    store = model.store_
    names = model.topic_names_[0]
    assert len(set(names)) == len(names)
    layer_0 = store.tree.layer(0)
    assert {store.draft_topic_names[node] for node in layer_0} == {"Same topic"}
    assert {store.disambiguation_status[node] for node in layer_0} == {"renamed"}
    assert any("Major subtopics" in p["user"] for p in namer.disambiguation_prompts)
    # Layer 1 is named from the final layer 0 names, not the drafts
    naming_prompts = [p for p in namer.prompts if p not in namer.disambiguation_prompts]
    assert any(names[0] in p["user"] for p in naming_prompts)
    # The embeddings, which the subtopics read, are of the final names
    nodes = list(store.topic_name_embeddings)
    np.testing.assert_allclose(
        [store.topic_name_embeddings[node] for node in nodes],
        embedder.encode([store.topic_names[node] for node in nodes]),
        rtol=1e-5,
        atol=1e-6,
    )


def test_fit_without_disambiguation_names_topics_directly(
    make_counting_model,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    namer = CountingNamer(name="Same topic")
    model = make_counting_model(namer, disambiguate=False).fit(
        all_sentences, object_vectors, clusterable_vectors
    )

    assert not namer.disambiguation_prompts
    assert "draft_topic_names" not in model.store_
    assert "disambiguation_status" not in model.store_
    assert set(model.topic_names_[0]) == {"Same topic"}
    assert len(model.store_.topic_name_embeddings) == len(model.store_.tree)


@pytest.mark.parametrize("disambiguate", [True, False])
def test_fit_with_the_summary_layer_names_and_summarizes_every_topic(
    make_counting_model,
    make_prefit_clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    disambiguate,
):
    namer = SummaryCountingNamer()
    clusterer = make_prefit_clusterer(3, ClusterLayerSummaryText)
    model = make_counting_model(
        namer,
        clusterer,
        layer_class=ClusterLayerSummaryText,
        disambiguate=disambiguate,
    ).fit(all_sentences, object_vectors, clusterable_vectors)

    for layer_id, layer in enumerate(model.cluster_layers_):
        names = model.topic_names_[layer_id]
        summaries = model.topic_summaries_[layer_id]
        explanations = model.topic_explanations_[layer_id]
        labels = layer.cluster_labels
        assert names == layer.topic_names
        assert summaries == layer.topic_summaries
        assert explanations == layer.topic_explanations
        assert (
            model.topic_name_vectors_[layer_id].tolist()
            == layer.make_topic_name_vector().tolist()
        )
        assert model.topic_sizes_[layer_id] == [
            int(np.sum(labels == cluster)) for cluster in range(labels.max() + 1)
        ]
        assert (
            len(names) == len(summaries) == len(explanations) == len(layer.topic_names)
        )
        assert all(isinstance(name, str) and name for name in names)
        # A topic named from its only child inherits the child's summary too
        assert all(summary.startswith("Summary of Topic") for summary in summaries)
        assert all(text.startswith("Analysis of Topic") for text in explanations)

    # The audit reads the same results from the store as the layers hold
    audit_df = create_audit_df(model)
    for layer_id, layer in enumerate(model.cluster_layers_):
        rows = audit_df[audit_df["layer"] == layer_id]
        assert rows["llm_topic_name"].tolist() == layer.topic_names
        assert rows["all_keyphrases"].tolist() == [
            list(map(str, phrases)) for phrases in layer.keyphrases
        ]
        assert rows["num_exemplars"].tolist() == [len(e) for e in layer.exemplars]
        assert rows["num_documents"].tolist() == model.topic_sizes_[layer_id]
    assert set(namer.max_tokens_seen) - {1024} == {2048}


def test_fit_with_the_summary_layer_shows_children_summaries_to_parents(
    make_counting_model,
    make_prefit_clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    namer = SummaryCountingNamer()
    model = make_counting_model(
        namer,
        make_prefit_clusterer(3, ClusterLayerSummaryText),
        layer_class=ClusterLayerSummaryText,
        disambiguate=False,
    ).fit(all_sentences, object_vectors, clusterable_vectors)

    store, tree = model.store_, model.store_.tree
    child = next(
        child
        for node in tree.layer(1)
        if len(tree.children(node) or ()) > 1
        for child in tree.children(node)
    )
    child_block = "\n--\n".join(
        [
            store.topic_names[child],
            store.topic_summaries[child],
            store.topic_explanations[child],
        ]
    )
    assert any(child_block in prompt["user"] for prompt in namer.prompts)


def test_fit_leaves_unnamed_layer_0_topics_out_of_the_subtopics(
    make_counting_model, all_sentences, object_vectors, clusterable_vectors
):
    # fit names layer 0 before the other layers, so calls 0 and 1 are layer 0 topics
    model = make_counting_model(CountingNamer(fail_calls={0, 1})).fit(
        all_sentences, object_vectors, clusterable_vectors
    )

    assert model.topic_names_[0].count("") == 2
    tree = model.store_.tree
    for layer_id in range(1, len(model.cluster_layers_)):
        for node in tree.layer(layer_id):
            assert "" not in model.store_.subtopics[node]


def test_fit_rejects_an_unknown_subtopic_method(
    make_counting_model, all_sentences, object_vectors, clusterable_vectors
):
    namer = CountingNamer()
    with pytest.raises(ValueError, match="Unknown subtopic_method"):
        make_counting_model(namer).fit(
            all_sentences,
            object_vectors,
            clusterable_vectors,
            subtopic_method="nonsense",
        )
    assert not namer.prompts


def test_fit_runs_the_given_annotators(
    make_model, embedder, all_sentences, object_vectors, clusterable_vectors
):
    annotator = DiverseExemplarAnnotator(n_exemplars=3)
    builder = KeyphraseBuilder(n_jobs=1, embedder=embedder)
    builder.fit_transform(all_sentences)
    model = make_model(
        annotators=[
            annotator,
            CentralKeyphraseAnnotator(builder, embedder, n_keyphrases=3),
        ]
    ).fit(all_sentences, object_vectors, clusterable_vectors)

    for layer in model.cluster_layers_:
        expected = diverse_exemplars(
            layer.cluster_labels,
            all_sentences,
            object_vectors,
            layer.centroid_vectors,
            n_exemplars=3,
            object_to_text_function=None,
        )
        assert (layer.exemplars, layer.exemplar_indices) == expected
    assert annotator.null_topic is None

    # fit built no keyphrase corpus of its own, and copied the annotator's keyphrases
    assert not hasattr(model, "object_x_keyphrase_matrix_")
    for layer_id, layer in enumerate(model.cluster_layers_):
        nodes = model.store_.tree.layer(layer_id)
        stored = [model.store_.keyphrases[node] for node in nodes]
        assert stored == layer.keyphrases
        assert all(0 < len(phrases) <= 3 for phrases in stored)


def test_fit_with_several_annotators_keeps_the_last_exemplars(
    make_model, all_sentences, object_vectors, clusterable_vectors
):
    annotators = [
        DiverseExemplarAnnotator(n_exemplars=2),
        DiverseExemplarAnnotator(n_exemplars=3),
    ]
    model = make_model(annotators=annotators).fit(
        all_sentences, object_vectors, clusterable_vectors
    )

    for layer_id, layer in enumerate(model.cluster_layers_):
        expected = diverse_exemplars(
            layer.cluster_labels,
            all_sentences,
            object_vectors,
            layer.centroid_vectors,
            n_exemplars=3,
            object_to_text_function=None,
        )
        nodes = model.store_.tree.layer(layer_id)
        in_store = (
            [model.store_.exemplars[node] for node in nodes],
            [model.store_.exemplar_original_indices[node] for node in nodes],
        )
        assert (layer.exemplars, layer.exemplar_indices) == expected
        assert in_store == expected


def test_with_null_topic_only_fills_in_unset_exemplar_annotators():
    mean = np.ones(3)

    class Unmarked:
        null_topic = None

    unmarked = Unmarked()
    exemplar = DiverseExemplarAnnotator()
    set_already = DiverseExemplarAnnotator(null_topic=np.zeros(3))

    filled = _with_null_topic(exemplar, mean)

    assert filled.null_topic is mean and exemplar.null_topic is None
    assert _with_null_topic(unmarked, mean) is unmarked
    assert _with_null_topic(set_already, mean) is set_already


def test_fit_non_text_annotators_make_the_layer_0_exemplars(
    make_model, all_sentences, object_vectors, clusterable_vectors
):
    annotator = DiverseExemplarAnnotator(
        n_exemplars=3, object_to_text_function=lambda x: x
    )
    model = make_model(annotators=[annotator]).fit(
        all_sentences, object_vectors, clusterable_vectors
    )

    layer = model.cluster_layers_[0]
    expected = diverse_exemplars(
        layer.cluster_labels,
        all_sentences,
        object_vectors,
        layer.centroid_vectors,
        n_exemplars=3,
    )
    assert (layer.exemplars, layer.exemplar_indices) == expected


def test_fit_rejects_exemplar_method_with_annotators(
    make_model, all_sentences, object_vectors, clusterable_vectors
):
    model = make_model(annotators=[DiverseExemplarAnnotator()])

    with pytest.raises(ValueError, match="cannot be combined"):
        model.fit(
            all_sentences,
            object_vectors,
            clusterable_vectors,
            exemplar_method="random",
        )


def test_fit_requires_an_annotator_that_makes_exemplars(
    make_model, all_sentences, object_vectors, clusterable_vectors
):
    class OtherAnnotator:
        outputs = ("something_else",)

    model = make_model(annotators=[OtherAnnotator()])

    with pytest.raises(ValueError, match="must include one that outputs"):
        model.fit(all_sentences, object_vectors, clusterable_vectors)


def test_fit_non_text_layer_0_exemplars_ignore_exemplar_method(
    llm,
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    clusterer.fit(
        clusterable_vectors,
        object_vectors,
        object_to_text_function=lambda x: x,
        show_progress_bar=False,
        verbose=False,
    )
    model = Toponymy(
        llm,
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1, embedder=embedder),
        verbose=False,
    )
    model.fit(
        all_sentences, object_vectors, clusterable_vectors, exemplar_method="random"
    )

    layer = model.cluster_layers_[0]
    expected = layer.make_exemplar_texts(
        all_sentences, object_vectors, method="facility_location"
    )
    assert (layer.exemplars, layer.exemplar_indices) == expected
