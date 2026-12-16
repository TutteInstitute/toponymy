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
    KeyphraseCorpusProducer,
    _texts_from_exemplars,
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
    """The keyphrase corpus"""
    built = KeyphraseCorpusProducer(n_jobs=1).produce(objects=all_sentences)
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


class TestKeyphraseCorpusProducer:
    def test_matches_the_legacy_builder(self, all_sentences, corpus):
        with pytest.warns(DeprecationWarning, match="KeyphraseCorpusProducer"):
            builder = KeyphraseBuilder(n_jobs=1)
        matrix, keyphrases, _ = builder.fit_transform(all_sentences)

        assert keyphrases == corpus["keyphrase_list"]
        assert (matrix != corpus["object_x_keyphrase_matrix"]).nnz == 0

    def test_declares_its_inputs_and_outputs(self, all_sentences):
        produced = KeyphraseCorpusProducer(n_jobs=1).produce(objects=all_sentences)

        assert KeyphraseCorpusProducer().inputs == ("objects",)
        assert set(produced) == set(KeyphraseCorpusProducer.outputs)

    def test_non_text_objects_also_read_layer_0_exemplars(self):
        producer = KeyphraseCorpusProducer(objects_are_text=False)

        assert producer.inputs == ("objects", "exemplars", "exemplar_original_indices")
        assert producer.input_specs["exemplars"].layers == (0,)

    def test_does_not_mutate_the_objects(self, all_sentences):
        objects = list(all_sentences)

        KeyphraseCorpusProducer(n_jobs=1).produce(objects=objects)

        assert objects == all_sentences

    def test_non_text_keyphrases_come_from_the_exemplars(
        self, fitted_clusterer, all_sentences
    ):
        class WritesExemplars:
            """Each node's first three objects, as its exemplars."""

            inputs = ("cluster_object_indices",)
            outputs = ("exemplars", "exemplar_original_indices")

            def annotate(self, unit, cluster_object_indices):
                indices = [int(i) for i in cluster_object_indices[:3]]
                return {
                    "exemplars": [all_sentences[i] for i in indices],
                    "exemplar_original_indices": indices,
                }

        store = Store.from_clusterer(fitted_clusterer, all_sentences)
        executor = Executor(store)
        assert executor.run(WritesExemplars(), nodes=store.tree.layer(0)) == {}

        assert (
            executor.run(KeyphraseCorpusProducer(objects_are_text=False, n_jobs=1))
            == {}
        )

        # The same corpus as text objects whose only texts are the exemplars
        texts = [""] * len(all_sentences)
        for node in store.tree.layer(0):
            indices = store.exemplar_original_indices[node]
            for index, text in zip(indices, store.exemplars[node]):
                texts[index] = text
        expected = KeyphraseCorpusProducer(n_jobs=1).produce(objects=texts)
        assert store.keyphrase_list.value == expected["keyphrase_list"]
        matrix = store.object_x_keyphrase_matrix.value
        assert (matrix != expected["object_x_keyphrase_matrix"]).nnz == 0

        # Objects that aren't exemplars contribute nothing
        non_exemplars = [i for i, text in enumerate(texts) if text == ""]
        assert non_exemplars
        assert matrix[non_exemplars].sum() == 0

    def test_object_to_text_converts_each_object(self, all_sentences, corpus):
        objects = [{"text": sentence} for sentence in all_sentences]

        produced = KeyphraseCorpusProducer(
            object_to_text=lambda o: o["text"], n_jobs=1
        ).produce(objects=objects)

        assert produced["keyphrase_list"] == corpus["keyphrase_list"]

    def test_object_to_text_applies_to_the_exemplar_texts(self, all_sentences):
        received = []

        def to_text(text):
            received.append(text)
            return text.upper()

        objects = [object() for _ in all_sentences]  # not text
        half = len(all_sentences) // 2
        exemplars = {"a": all_sentences[:half:2], "b": all_sentences[half::2]}
        indices = {
            "a": list(range(0, half, 2)),
            "b": list(range(half, len(all_sentences), 2)),
        }

        produced = KeyphraseCorpusProducer(
            objects_are_text=False, object_to_text=to_text, n_jobs=1
        ).produce(
            objects=objects, exemplars=exemplars, exemplar_original_indices=indices
        )

        # The function got the exemplar texts at their positions, and "" elsewhere,
        # never the objects
        texts = _texts_from_exemplars(len(objects), exemplars, indices)
        assert received == texts

        # And the vocabulary is built from what it returned
        reference = KeyphraseCorpusProducer(n_jobs=1).produce(
            objects=[text.upper() for text in texts]
        )
        assert produced["keyphrase_list"] == reference["keyphrase_list"]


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
    store = Store.from_clusterer(fitted_clusterer, all_sentences)
    executor = Executor(store)

    assert executor.run(KeyphraseCorpusProducer(n_jobs=1)) == {}
    assert executor.run(KeyphraseVectorProducer(embedder)) == {}


def test_keyphrase_builder_is_deprecated():
    with pytest.warns(DeprecationWarning, match="KeyphraseCorpusProducer"):
        KeyphraseBuilder()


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

    @every_annotator
    @pytest.mark.parametrize(
        "change, match",
        [
            (
                lambda c: {**c, "keyphrase_vectors": c["keyphrase_vectors"][:-1]},
                "keyphrase vectors for",
            ),
            (lambda c: {**c, "keyphrase_list": c["keyphrase_list"][:-1]}, "columns"),
            (
                lambda c: {
                    **c,
                    "keyphrase_list": [c["keyphrase_list"][0]]
                    * len(c["keyphrase_list"]),
                },
                "duplicate",
            ),
        ],
        ids=["short vectors", "short list", "duplicates"],
    )
    def test_rejects_a_mismatched_corpus(self, annotator_class, corpus, change, match):
        indices = {NodeId(0, 0): np.arange(5), NodeId(0, 1): np.arange(5, 10)}

        with pytest.raises(ValueError, match=match):
            annotator_class().annotate(
                tuple(indices), cluster_object_indices=indices, **change(corpus)
            )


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


class TestTextsFromExemplars:
    def test_places_each_exemplar_at_its_object(self):
        texts = _texts_from_exemplars(
            6,
            {"a": ["red barn", "tractor"], "b": ["skyline"], "c": []},
            {"a": [1, 4], "b": [3], "c": []},
        )

        assert texts == ["", "red barn", "", "skyline", "tractor", ""]

    def test_accepts_numpy_indices(self):
        texts = _texts_from_exemplars(3, {"a": ["x"]}, {"a": np.array([2])})

        assert texts == ["", "", "x"]

    @pytest.mark.parametrize(
        "exemplars, indices, match",
        [
            ({"a": ["x", "y"]}, {"a": [1]}, "2 exemplars but 1 indices"),
            ({"a": ["x"]}, {"a": [6]}, "outside the corpus"),
            ({"a": ["x"]}, {"a": [-1]}, "outside the corpus"),
            ({"a": ["x"], "b": ["y"]}, {"a": [2], "b": [2]}, "exemplar of two nodes"),
        ],
        ids=["length mismatch", "past the end", "negative", "duplicate"],
    )
    def test_rejects_misaligned_exemplars(self, exemplars, indices, match):
        with pytest.raises(ValueError, match=match):
            _texts_from_exemplars(6, exemplars, indices)
