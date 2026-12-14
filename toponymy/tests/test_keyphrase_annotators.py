import copy

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from toponymy.annotation import (
    CorpusEntry,
    CorpusInput,
    EntryState,
    Executor,
    NodeId,
    parse_annotator_input_specs,
    Store,
)

from toponymy.keyphrases import (
    BM25KeyphraseAnnotator,
    CentralKeyphraseAnnotator,
    InformationWeightedKeyphraseAnnotator,
    KeyphraseBuilder,
    SubmodularKeyphraseAnnotator,
    bm25_keyphrases,
    central_keyphrases,
    information_weighted_keyphrases,
    submodular_selection_information_keyphrases,
    KeyphraseVectorProducer,
)


@pytest.fixture(scope="module")
def fitted_clusterer(clusterer, clusterable_vectors, object_vectors):
    clusterer = copy.deepcopy(clusterer)
    clusterer.fit(
        clusterable_vectors, object_vectors, show_progress_bar=False, verbose=False
    )
    return clusterer


@pytest.fixture
def corpus(all_sentences, embedder):
    """The keyphrase corpus, produced once for the module."""
    built = KeyphraseBuilder(n_jobs=1).produce(objects=all_sentences)
    vectors = KeyphraseVectorProducer(embedder).produce(
        keyphrase_list=built["keyphrase_list"]
    )
    return {**built, **vectors}


@pytest.fixture
def store(fitted_clusterer, corpus):
    store = Store.from_clusterer(fitted_clusterer)
    for name, value in corpus.items():
        store.add(CorpusEntry(name, value))
    return store


@pytest.fixture
def builder(embedder, all_sentences):
    return KeyphraseBuilder(n_jobs=1, embedder=embedder).fit(all_sentences)


@pytest.fixture
def builder_with_missing_vectors(builder):
    # An all-zero vector marks a keyphrase to embed when it is first needed
    builder.keyphrase_vectors_[::2] = 0.0
    return builder


@pytest.fixture
def builder_without_vectors(all_sentences):
    return KeyphraseBuilder(n_jobs=1).fit(all_sentences)


def legacy_keyphrases(function, layers, corpus, embedder, **params):
    # Legacy shares one vectors array across layers and embeds into it
    vectors = corpus["keyphrase_vectors"].copy()
    return [
        function(
            layer.cluster_labels,
            corpus["object_x_keyphrase_matrix"],
            corpus["keyphrase_list"],
            vectors,
            embedder,
            **params,
        )
        for layer in layers
    ]


def stored_keyphrases(store, n_layers):
    return [
        [store.keyphrases[node] for node in store.tree.layer(layer_id)]
        for layer_id in range(n_layers)
    ]


def assert_plain_keyphrase_lists(layers):
    for layer in layers:
        for phrases in layer:
            assert type(phrases) is list
            assert all(type(phrase) is str for phrase in phrases)


def as_lists(layers_keyphrases):
    return [[list(keyphrases) for keyphrases in layer] for layer in layers_keyphrases]


class TestKeyphraseBuilderProduce:
    def test_matches_the_legacy_fit(self, all_sentences, corpus):
        with pytest.warns(FutureWarning, match="produce"):
            fitted = KeyphraseBuilder(n_jobs=1).fit(all_sentences)

        assert fitted.keyphrase_list_ == corpus["keyphrase_list"]
        difference = (
            fitted.object_x_keyphrase_matrix_ != corpus["object_x_keyphrase_matrix"]
        )
        assert difference.nnz == 0

    def test_sets_no_fitted_attributes(self, all_sentences):
        builder = KeyphraseBuilder(n_jobs=1)

        builder.produce(objects=all_sentences)

        assert not hasattr(builder, "keyphrase_list_")
        assert not hasattr(builder, "object_x_keyphrase_matrix_")

    def test_applies_object_to_text(self, all_sentences, corpus):
        objects = [{"text": sentence} for sentence in all_sentences]
        builder = KeyphraseBuilder(n_jobs=1, object_to_text=lambda o: o["text"])

        produced = builder.produce(objects=objects)

        assert produced["keyphrase_list"] == corpus["keyphrase_list"]

    def test_declares_its_inputs_and_outputs(self, all_sentences):
        produced = KeyphraseBuilder(n_jobs=1).produce(objects=all_sentences)

        assert KeyphraseBuilder.inputs == ("objects",)
        assert set(produced) == set(KeyphraseBuilder.outputs)

    def test_does_not_mutate_the_objects(self, all_sentences):
        objects = list(all_sentences)

        KeyphraseBuilder(n_jobs=1).produce(objects=objects)

        assert objects == all_sentences


class TestKeyphraseVectorProducer:
    def test_embeds_every_keyphrase_in_order(self, corpus, embedder):
        expected = embedder.encode(corpus["keyphrase_list"], show_progress_bar=False)

        np.testing.assert_allclose(corpus["keyphrase_vectors"], expected)

    def test_a_wrong_vector_count_fails_the_run(self, fitted_clusterer, corpus):
        class ShortEmbedder:
            def encode(self, texts, show_progress_bar=None):
                return np.zeros((len(texts) - 1, 3))

        store = Store.from_clusterer(fitted_clusterer)
        store.add(CorpusEntry("keyphrase_list", corpus["keyphrase_list"]))

        failures = Executor(store).run(KeyphraseVectorProducer(ShortEmbedder()))

        assert "keyphrase_vectors" in failures
        assert "keyphrase vectors for" in failures["keyphrase_vectors"]
        assert store.keyphrase_vectors.state is EntryState.FAILED

    def test_declares_its_inputs_and_outputs(self, corpus, embedder):
        produced = KeyphraseVectorProducer(embedder).produce(
            keyphrase_list=corpus["keyphrase_list"]
        )

        assert KeyphraseVectorProducer.inputs == ("keyphrase_list",)
        assert set(produced) == set(KeyphraseVectorProducer.outputs)


def test_producers_write_the_corpus_through_the_executor(
    fitted_clusterer, all_sentences, embedder, corpus
):
    store = Store.from_clusterer(fitted_clusterer)
    store.add(CorpusEntry("object_texts", all_sentences))
    executor = Executor(store)

    assert (
        executor.run(
            KeyphraseBuilder(n_jobs=1), input_names={"objects": "object_texts"}
        )
        == {}
    )
    assert executor.run(KeyphraseVectorProducer(embedder)) == {}

    assert store.keyphrase_list.value == corpus["keyphrase_list"]
    np.testing.assert_allclose(
        store.keyphrase_vectors.value, corpus["keyphrase_vectors"]
    )


# Tests that are the same across the keyphrase annotators are parametrized

# Chosen so that on this data, leaving any one at its default changes the keyphrases
INFO_WEIGHTED_PARAMS = dict(
    n_keyphrases=8,
    prior_strength=0.5,
    weight_power=1.0,
    max_alpha=0.8,
    min_alpha=0.4,
    alpha_tolerance=0.2,
)
CENTRAL_PARAMS = dict(n_keyphrases=8, diversify_alpha=0.6)
BM25_PARAMS = dict(n_keyphrases=8, k1=1.0, b=0.3, diversify_alpha=0.6)
SUBMODULAR_PARAMS = dict(n_keyphrases=8, prior_strength=0.5, weight_power=1.0)

ANNOTATOR_CLASSES = [
    InformationWeightedKeyphraseAnnotator,
    CentralKeyphraseAnnotator,
    BM25KeyphraseAnnotator,
    SubmodularKeyphraseAnnotator,
]
# (annotator class, legacy function, settings) for the checks every method shares
METHODS = [
    pytest.param(
        InformationWeightedKeyphraseAnnotator,
        information_weighted_keyphrases,
        INFO_WEIGHTED_PARAMS,
        id="information_weighted",
    ),
    pytest.param(
        CentralKeyphraseAnnotator, central_keyphrases, CENTRAL_PARAMS, id="central"
    ),
    pytest.param(BM25KeyphraseAnnotator, bm25_keyphrases, BM25_PARAMS, id="bm25"),
    *(
        pytest.param(
            SubmodularKeyphraseAnnotator,
            submodular_selection_information_keyphrases,
            {**SUBMODULAR_PARAMS, "submodular_function": function},
            id=function,
        )
        for function in SubmodularKeyphraseAnnotator.submodular_functions
    ),
]

every_annotator = pytest.mark.parametrize(
    "annotator_class",
    ANNOTATOR_CLASSES,
    ids=lambda cls: cls.__name__,
)


class TestEveryKeyphraseAnnotator:
    @pytest.mark.parametrize("annotator_class, function, params", METHODS)
    def test_matches_legacy(
        self,
        annotator_class,
        function,
        params,
        store,
        corpus,
        embedder,
        fitted_clusterer,
    ):
        Executor(store).run(annotator_class(**params))

        layers = fitted_clusterer.cluster_layers_
        expected = legacy_keyphrases(function, layers, corpus, embedder, **params)
        actual = stored_keyphrases(store, len(layers))
        assert_plain_keyphrase_lists(actual)
        assert actual == as_lists(expected)

    @every_annotator
    def test_leaves_the_stored_vectors_unchanged(self, annotator_class, store):
        before = store.keyphrase_vectors.value.copy()

        Executor(store).run(annotator_class())

        np.testing.assert_array_equal(store.keyphrase_vectors.value, before)

    @every_annotator
    def test_selects_n_keyphrases_for_each_node(self, annotator_class, store):
        failures = Executor(store).run(annotator_class(n_keyphrases=3))

        assert failures == {}
        assert max(len(keyphrases) for keyphrases in store.keyphrases.values()) == 3

    @every_annotator
    def test_annotate_rejects_indices_beyond_the_keyphrase_matrix(
        self, annotator_class, corpus
    ):
        n_objects = corpus["object_x_keyphrase_matrix"].shape[0]
        indices = {NodeId(0, 0): np.arange(5), NodeId(0, 1): np.array([n_objects])}

        with pytest.raises(ValueError, match="same corpus"):
            annotator_class().annotate(
                tuple(indices), cluster_object_indices=indices, **corpus
            )

    @every_annotator
    def test_rejects_a_partial_layer(self, annotator_class, store):
        first = next(iter(store.tree.layer(0)))

        with pytest.raises(ValueError, match="only partly selected"):
            Executor(store).run(annotator_class(), nodes=[first])

    @every_annotator
    def test_reads_the_keyphrase_corpus(self, annotator_class):
        specs = parse_annotator_input_specs(annotator_class())

        for name in (
            "object_x_keyphrase_matrix",
            "keyphrase_list",
            "keyphrase_vectors",
        ):
            assert isinstance(specs[name], CorpusInput)

    @every_annotator
    def test_takes_settings_only(self, annotator_class):
        """checks the keyword-only settings to make sure passing (builder, embedder) raises
        instead of silently binding to n_keyphrases"""
        with pytest.raises(TypeError):
            annotator_class(object())


# algorithm-specific tests


def test_information_weighted_annotate_needs_two_nodes_with_objects(corpus):
    annotator = InformationWeightedKeyphraseAnnotator()
    indices = {NodeId(0, 0): np.arange(5), NodeId(0, 1): np.array([], dtype=int)}

    with pytest.raises(ValueError, match="at least two nodes"):
        annotator.annotate(tuple(indices), cluster_object_indices=indices, **corpus)


def test_central_annotate_rejects_a_node_without_objects(corpus):
    indices = {NodeId(0, 0): np.arange(5), NodeId(0, 1): np.array([], dtype=int)}

    with pytest.raises(ValueError, match="no objects"):
        CentralKeyphraseAnnotator().annotate(
            tuple(indices), cluster_object_indices=indices, **corpus
        )


def test_bm25_annotate_matches_legacy_on_a_node_without_objects(corpus, embedder):
    annotator = BM25KeyphraseAnnotator(**BM25_PARAMS)
    indices = {
        NodeId(0, 0): np.arange(20),
        NodeId(0, 1): np.array([], dtype=int),
        NodeId(0, 2): np.arange(20, 40),
    }
    labels = np.full(corpus["object_x_keyphrase_matrix"].shape[0], -1)
    labels[:20] = 0
    labels[20:40] = 2

    result = annotator.annotate(
        tuple(indices), cluster_object_indices=indices, **corpus
    )

    expected = bm25_keyphrases(
        labels,
        corpus["object_x_keyphrase_matrix"],
        corpus["keyphrase_list"],
        corpus["keyphrase_vectors"].copy(),
        embedder,
        **BM25_PARAMS,
    )
    assert expected[1] == ["No notable keyphrases"]
    assert list(result["keyphrases"].values()) == expected


def test_submodular_annotator_rejects_an_unknown_submodular_function():
    with pytest.raises(ValueError, match="unknown submodular_function"):
        SubmodularKeyphraseAnnotator(submodular_function="greedy")


def test_submodular_annotate_matches_legacy_on_a_layer_with_one_node(corpus, embedder):
    annotator = SubmodularKeyphraseAnnotator(**SUBMODULAR_PARAMS)
    indices = {NodeId(0, 0): np.arange(40)}
    labels = np.full(corpus["object_x_keyphrase_matrix"].shape[0], -1)
    labels[:40] = 0

    result = annotator.annotate(
        tuple(indices), cluster_object_indices=indices, **corpus
    )

    expected = submodular_selection_information_keyphrases(
        labels,
        corpus["object_x_keyphrase_matrix"],
        corpus["keyphrase_list"],
        corpus["keyphrase_vectors"].copy(),
        embedder,
        **SUBMODULAR_PARAMS,
    )
    assert as_lists([list(result["keyphrases"].values())]) == as_lists([expected])
