from types import SimpleNamespace

import copy
import numpy as np
import pytest
import functools
import warnings

from toponymy._annotation_bridge import (
    copy_layers_to_store,
    copy_keyphrase_corpus_to_model,
)
from toponymy.annotation import Annotation, Store, AnnotationTree, CorpusEntry, Executor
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
    KeyphraseVectorProducer,
    KeyphraseCorpusProducer,
)
from toponymy.tests.helpers.dummy_wrappers import CountingNamer, SummaryCountingNamer
from toponymy.toponymy import (
    Toponymy,
    _keyphrase_annotator,
    _with_null_topic,
    _run_sources,
)


@pytest.fixture(autouse=True)
def single_process_keyphrases(monkeypatch):
    monkeypatch.setattr(
        "toponymy.toponymy.KeyphraseCorpusProducer",
        functools.partial(KeyphraseCorpusProducer, n_jobs=1),
    )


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


def test_fit_makes_keyphrases_with_the_given_method(
    make_model, monkeypatch, all_sentences, object_vectors, clusterable_vectors
):
    """Checking against legacy results happens in test_keyphrase_annotators.py and
    test_keyphrase_annotator_for_each_method_uses_the_layer_settings checks methods are
    wired to the correct annotators. This checks the general wiring so only needs one
    non-default method to check"""
    method = "central"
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

    store = model.store_
    for name in ("object_x_keyphrase_matrix", "keyphrase_list", "keyphrase_vectors"):
        assert store[name].kind == "corpus"

    assert model.keyphrase_list_ is store.keyphrase_list.value
    assert model.object_x_keyphrase_matrix_ is store.object_x_keyphrase_matrix.value
    assert model.keyphrase_vectors_ is store.keyphrase_vectors.value
    assert model.keyphrase_builder is None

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
        nodes = store.tree.layer(layer_id)
        assert [store.keyphrases[node] for node in nodes] == fitted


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

    layer = ClusterLayerText(
        np.zeros(3, dtype=int),
        np.zeros((1, 2)),
        0,
        n_keyphrases=5,
        keyphrase_diversify_alpha=0.7,
    )

    annotator = _keyphrase_annotator(method, layer)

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
    exemplar_annotator = DiverseExemplarAnnotator(n_exemplars=3)
    model = make_model(
        sources=[
            exemplar_annotator,
            KeyphraseCorpusProducer(n_jobs=1),
            KeyphraseVectorProducer(embedder),
            CentralKeyphraseAnnotator(n_keyphrases=3),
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
    assert exemplar_annotator.null_topic is None

    # The listed producers made the keyphrase corpus from the store's objects,
    # and fit made none of its own
    store = model.store_
    expected_corpus = KeyphraseCorpusProducer(n_jobs=1).produce(objects=all_sentences)
    assert store.keyphrase_list.value == expected_corpus["keyphrase_list"]
    assert len(store.keyphrase_vectors.value) == len(store.keyphrase_list.value)
    assert "aligned_texts" not in store
    assert store.keyphrase_list.value == model.keyphrase_list_

    # fit built no keyphrase corpus of its own, and copied the annotator's keyphrases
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
    model = make_model(sources=annotators).fit(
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
    source = DiverseExemplarAnnotator(
        n_exemplars=3, object_to_text_function=lambda x: x
    )
    model = make_model(sources=[source]).fit(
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


def test_fit_runs_sources_without_an_exemplar_annotator(
    make_model, embedder, all_sentences, object_vectors, clusterable_vectors
):
    model = make_model(
        sources=[
            KeyphraseCorpusProducer(n_jobs=1),
            KeyphraseVectorProducer(embedder),
            CentralKeyphraseAnnotator(n_keyphrases=3),
        ]
    ).fit(all_sentences, object_vectors, clusterable_vectors)

    store = model.store_
    assert "exemplars" not in store
    assert "keyphrases" in store
    assert "topic_names" in store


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
    legacy_texts = [""] * len(all_sentences)
    for cluster_idx, cluster_exemplars in enumerate(layer.exemplars):
        for index, text in zip(layer.exemplar_indices[cluster_idx], cluster_exemplars):
            legacy_texts[index] = text
    with pytest.warns(DeprecationWarning):
        legacy_builder = KeyphraseBuilder(n_jobs=1)
    matrix, keyphrases, _ = legacy_builder.fit_transform(legacy_texts)
    assert model.store_.keyphrase_list.value == keyphrases
    assert (model.store_.object_x_keyphrase_matrix.value != matrix).nnz == 0


def test_fit_non_text_keyphrase_corpus_comes_from_the_layer_0_exemplars(
    llm, embedder, clusterer, all_sentences, object_vectors, clusterable_vectors
):
    clusterer = copy.deepcopy(clusterer)
    clusterer.fit(
        clusterable_vectors,
        object_vectors,
        object_to_text_function=lambda x: x,
        show_progress_bar=False,
        verbose=False,
    )
    model = Toponymy(llm, embedder, clusterer, verbose=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(all_sentences, object_vectors, clusterable_vectors)

    # The default path: no keyphrase builder, and nothing deprecated was used
    assert model.keyphrase_builder is None
    assert not any(
        "Legacy overrides" in str(w.message) or "KeyphraseBuilder" in str(w.message)
        for w in caught
    )

    # The reference: the layer 0 exemplar texts at their objects' positions, ""
    # elsewhere, built into a corpus as text
    layer = model.cluster_layers_[0]
    texts = [""] * len(all_sentences)
    for cluster_exemplars, indices in zip(layer.exemplars, layer.exemplar_indices):
        for index, text in zip(indices, cluster_exemplars):
            texts[index] = text
    reference = KeyphraseCorpusProducer(n_jobs=1).produce(objects=texts)

    store = model.store_
    matrix = store.object_x_keyphrase_matrix.value
    assert store.keyphrase_list.value == reference["keyphrase_list"]
    assert (matrix != reference["object_x_keyphrase_matrix"]).nnz == 0
    assert len(store.keyphrase_vectors.value) == len(store.keyphrase_list.value)

    # Objects that aren't layer 0 exemplars contribute nothing
    non_exemplars = [i for i, text in enumerate(texts) if text == ""]
    assert non_exemplars
    assert matrix[non_exemplars].sum() == 0


class _RecordingProducer:
    """Test-only producer that records when it runs."""

    inputs = ()

    def __init__(self, name, log):
        self.outputs = (name,)
        self.name = name
        self.log = log

    def produce(self):
        self.log.append(self.name)
        return {self.name: 1}


class _RecordingAnnotator:
    """Test-only annotator that records when it runs."""

    inputs = ()

    def __init__(self, name, log):
        self.outputs = (name,)
        self.name = name
        self.log = log

    def annotate(self, unit):
        self.log.append(self.name)
        return {self.name: 1}


class TestFitWithSources:
    def test_runs_exactly_the_given_sources_in_order(
        self, make_model, all_sentences, object_vectors, clusterable_vectors
    ):
        log = []
        model = make_model(
            sources=[
                _RecordingProducer("recorded_first", log),
                _RecordingAnnotator("recorded_second", log),
                _RecordingProducer("recorded_third", log),
            ]
        ).fit(all_sentences, object_vectors, clusterable_vectors)

        # The annotator runs once per node; the order of first runs is what matters
        assert list(dict.fromkeys(log)) == [
            "recorded_first",
            "recorded_second",
            "recorded_third",
        ]
        # Nothing else ran: no exemplar annotator was needed, and nothing was filled in
        store = model.store_
        for name in (
            "exemplars",
            "keyphrases",
            "aligned_texts",
            "object_x_keyphrase_matrix",
            "keyphrase_list",
            "keyphrase_vectors",
        ):
            assert name not in store
        assert not hasattr(model, "keyphrase_list_")

    def test_runs_the_given_annotators_and_producers(
        self, make_model, embedder, all_sentences, object_vectors, clusterable_vectors
    ):
        exemplars = DiverseExemplarAnnotator(n_exemplars=3)
        builder = KeyphraseCorpusProducer(n_jobs=1)
        model = make_model(
            sources=[
                exemplars,
                builder,
                KeyphraseVectorProducer(embedder),
                CentralKeyphraseAnnotator(n_keyphrases=3),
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
        # fit gave the run a copy with the null topic, and left the given annotator alone
        assert exemplars.null_topic is None

        # The listed producers made the corpus from the store's objects; fit made none
        store = model.store_
        expected_corpus = KeyphraseCorpusProducer(n_jobs=1).produce(
            objects=all_sentences
        )
        assert store.keyphrase_list.value == expected_corpus["keyphrase_list"]
        assert "aligned_texts" not in store
        assert model.keyphrase_list_ is store.keyphrase_list.value

        # The keyphrases came from the listed annotator, and were copied to the layers
        for layer_id, layer in enumerate(model.cluster_layers_):
            nodes = store.tree.layer(layer_id)
            stored = [store.keyphrases[node] for node in nodes]
            assert stored == layer.keyphrases
            assert all(0 < len(phrases) <= 3 for phrases in stored)

    def test_does_not_reorder_sources(
        self, make_model, embedder, all_sentences, object_vectors, clusterable_vectors
    ):
        model = make_model(
            sources=[
                CentralKeyphraseAnnotator(),
                KeyphraseCorpusProducer(n_jobs=1),
                KeyphraseVectorProducer(embedder),
            ]
        )

        with pytest.raises(KeyError, match="missing input entries"):
            model.fit(all_sentences, object_vectors, clusterable_vectors)

    @pytest.mark.parametrize(
        "method", [{"exemplar_method": "central"}, {"keyphrase_method": "central"}]
    )
    def test_rejects_method_parameters(
        self, make_model, all_sentences, object_vectors, clusterable_vectors, method
    ):
        model = make_model(sources=[DiverseExemplarAnnotator()])

        with pytest.raises(ValueError, match="cannot be combined with sources"):
            model.fit(all_sentences, object_vectors, clusterable_vectors, **method)

    @pytest.mark.parametrize("override", ["make_exemplar_texts", "make_keyphrases"])
    def test_rejects_custom_layers(
        self,
        make_model,
        fitted_clusterer,
        all_sentences,
        object_vectors,
        clusterable_vectors,
        override,
    ):
        CustomLayer = type(
            "CustomLayer",
            (ClusterLayerText,),
            {override: lambda self, *args, **kwargs: None},
        )
        layer = fitted_clusterer.cluster_layers_[-1]
        layer.__class__ = CustomLayer
        try:
            model = make_model(sources=[DiverseExemplarAnnotator()])
            with pytest.raises(
                ValueError, match="sources cannot be combined with legacy"
            ):
                model.fit(all_sentences, object_vectors, clusterable_vectors)
        finally:
            layer.__class__ = ClusterLayerText


class TestFitLegacyPath:
    def test_a_legacy_builder_takes_the_legacy_path(
        self,
        llm,
        embedder,
        fitted_clusterer,
        all_sentences,
        object_vectors,
        clusterable_vectors,
    ):
        model = Toponymy(
            llm,
            embedder,
            fitted_clusterer,
            keyphrase_builder=KeyphraseBuilder(n_jobs=1),
            verbose=False,
        )
        with pytest.warns(DeprecationWarning, match="KeyphraseBuilder"):
            model.fit(all_sentences, object_vectors, clusterable_vectors)

        store = model.store_
        assert "aligned_texts" not in store  # the legacy route adds no texts entry
        for name in (
            "object_x_keyphrase_matrix",
            "keyphrase_list",
            "keyphrase_vectors",
        ):
            assert store[name].kind == "corpus"
        # The builder returned no vectors, so fit embedded them
        np.testing.assert_allclose(
            store.keyphrase_vectors.value,
            embedder.encode(store.keyphrase_list.value, show_progress_bar=False),
        )
        assert "keyphrases" in store

    def test_legacy_overrides_lists_every_override(
        self, llm, embedder, fitted_clusterer
    ):
        class CustomLayer(ClusterLayerText):
            def make_keyphrases(self, *args, **kwargs):
                return super().make_keyphrases(*args, **kwargs)

        model = Toponymy(
            llm,
            embedder,
            fitted_clusterer,
            keyphrase_builder=KeyphraseBuilder(n_jobs=1),
            verbose=False,
        )
        layer = fitted_clusterer.cluster_layers_[-1]
        layer.__class__ = CustomLayer
        try:
            model.cluster_layers_ = fitted_clusterer.cluster_layers_
            overrides = model._legacy_overrides()
            assert len(overrides) == 2
            assert any("CustomLayer" in entry for entry in overrides)
            assert any("KeyphraseBuilder" in entry for entry in overrides)
        finally:
            layer.__class__ = ClusterLayerText

    def test_rejects_a_keyphrase_builder_with_sources(
        self,
        llm,
        embedder,
        fitted_clusterer,
        all_sentences,
        object_vectors,
        clusterable_vectors,
    ):
        with pytest.warns(DeprecationWarning, match="KeyphraseCorpusProducer"):
            builder = KeyphraseBuilder(n_jobs=1)
        model = Toponymy(
            llm,
            embedder,
            fitted_clusterer,
            keyphrase_builder=builder,
            sources=[DiverseExemplarAnnotator()],
            verbose=False,
        )

        with pytest.raises(ValueError, match="keyphrase_builder=KeyphraseBuilder"):
            model.fit(all_sentences, object_vectors, clusterable_vectors)


class TestRunSources:
    @pytest.fixture
    def store(self):
        return Store(AnnotationTree({(1, 0): [(0, 0), (0, 1)]}))

    def test_reports_a_failing_producer(self, store):
        class FailingProducer:
            inputs = ()
            outputs = ("x",)

            def produce(self):
                raise ValueError("bad input")

        with pytest.raises(
            RuntimeError, match="FailingProducer.*'x'.*ValueError: bad input"
        ):
            _run_sources(Executor(store), [(FailingProducer(), None)])

    def test_reports_a_failing_annotator(self, store):
        class FailingAnnotator:
            inputs = ()
            outputs = ("y",)

            def annotate(self, unit):
                raise ValueError("bad input")

        with pytest.raises(
            RuntimeError, match="FailingAnnotator.*ValueError: bad input"
        ):
            _run_sources(Executor(store), [(FailingAnnotator(), None)])

    def test_passes_wiring_to_the_source(self, store):
        class Copies:
            inputs = ("objects",)
            outputs = ("copied",)

            def produce(self, *, objects):
                return {"copied": list(objects)}

        store.add(CorpusEntry("texts", ["a", "b"]))

        _run_sources(
            Executor(store), [(Copies(), None, {"input_names": {"objects": "texts"}})]
        )

        assert store.copied.value == ["a", "b"]
