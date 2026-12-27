from toponymy.keyphrases import (
    create_tokenizers_ngrammer,
    build_object_x_keyphrase_matrix,
    build_keyphrase_vocabulary,
    build_keyphrase_count_matrix,
    information_weighted_keyphrases,
    central_keyphrases,
    bm25_keyphrases,
    submodular_selection_information_keyphrases,
    subset_matrix_and_class_labels,
)
from toponymy.clustering import (
    centroids_from_labels,
)

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from collections import Counter
from pathlib import Path
from vectorizers.transformers import InformationWeightTransformer

import numpy as np

import pytest
import json
import bm25s
import sentence_transformers


def create_ngrammer(ngram_range, token_pattern=r"(?u)\b\w\w+\b"):
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        token_pattern=token_pattern,
    )
    return vectorizer.build_analyzer()


@pytest.fixture
def base_ngrammer():
    return create_ngrammer((1, 1))


@pytest.fixture
def cluster_layer():
    return np.concatenate([np.arange(10).repeat(10), np.full(10, -1)])


@pytest.fixture
def matrix_and_keyphrases(all_topic_objects):
    return build_object_x_keyphrase_matrix(
        all_topic_objects,
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1),
        min_occurrences=1,
    )


@pytest.fixture
def matrix(matrix_and_keyphrases):
    return matrix_and_keyphrases[0]


@pytest.fixture
def keyphrases(matrix_and_keyphrases):
    return matrix_and_keyphrases[1]


@pytest.fixture
def keyphrase_vectors(keyphrases, embedder):
    return embedder.encode(keyphrases)


@pytest.mark.parametrize("max_features", [900, 300])
@pytest.mark.parametrize("ngram_range", [4, 3, 2, 1])
def test_vocabulary_building(test_objects, max_features, ngram_range):
    ngrammer = create_ngrammer((1, ngram_range))
    vocabulary = build_keyphrase_vocabulary(
        test_objects, n_jobs=4, max_features=max_features, ngrammer=ngrammer
    )
    assert len(vocabulary) <= max_features
    assert "the" not in vocabulary
    assert (" ".join(["quick", "brown", "fox", "jumps"][:ngram_range])) in vocabulary
    assert (" ".join(["sleeping", "dogs", "lie"][:ngram_range])) in vocabulary


@pytest.mark.parametrize("max_features", [900, 450])
@pytest.mark.parametrize("ngram_range", [4, 3, 2, 1])
def test_tokenizer_vocabulary_building(
    test_objects, embedder, max_features, ngram_range
):
    ngrammer = create_tokenizers_ngrammer(embedder.tokenizer, (1, ngram_range))
    vocabulary = build_keyphrase_vocabulary(
        test_objects, n_jobs=4, max_features=max_features, ngrammer=ngrammer
    )
    assert len(vocabulary) <= max_features
    assert "the" not in vocabulary
    assert (" ".join(["quick", "brown", "fox", "jumps"][:ngram_range])) in vocabulary
    assert (" ".join(["sleeping", "dogs", "lie"][:ngram_range])) in vocabulary


@pytest.mark.parametrize("ngram_range", [4, 3, 2, 1])
def test_count_matrix_building(test_objects, ngram_range):
    ngrammer = create_ngrammer((1, ngram_range))
    vocabulary = build_keyphrase_vocabulary(
        test_objects, n_jobs=2, max_features=1000, ngrammer=ngrammer
    )
    vocabulary_map = {word: i for i, word in enumerate(vocabulary)}
    count_matrix = build_keyphrase_count_matrix(
        test_objects, vocabulary_map, n_jobs=4, ngrammer=ngrammer
    )
    assert count_matrix.shape[0] == len(test_objects)
    assert count_matrix.shape[1] == len(vocabulary)
    assert count_matrix.nnz > 0
    assert (
        count_matrix[
            0,
            vocabulary_map[" ".join(["quick", "brown", "fox", "jumps"][:ngram_range])],
        ]
        == 1
    )
    assert (
        count_matrix[
            -1,
            vocabulary_map[" ".join(["quick", "brown", "fox", "jumps"][-ngram_range:])],
        ]
        == 1
    )


@pytest.mark.parametrize("ngram_range", [3, 1])
@pytest.mark.parametrize("token_pattern", [r"(?u)\b\w[-'\w]+\b", r"(?u)\b\w\w+\b"])
def test_count_matrix_building_in_parts(test_objects, ngram_range, token_pattern):
    ngrammer = create_ngrammer((1, ngram_range), token_pattern=token_pattern)
    vocabulary_split = build_keyphrase_vocabulary(
        test_objects, max_features=1000, ngrammer=ngrammer, n_jobs=4, min_chunk_size=10
    )
    vocabulary_map = {word: i for i, word in enumerate(vocabulary_split)}
    count_matrix_split = build_keyphrase_count_matrix(
        test_objects, vocabulary_map, ngrammer=ngrammer, n_jobs=4, min_chunk_size=10
    )

    # vocabulary = build_keyphrase_vocabulary(
    #     test_objects, max_features=1000, ngrammer=ngrammer, n_jobs=4
    # )
    vocabulary_map = {word: i for i, word in enumerate(vocabulary_split)}
    count_matrix = build_keyphrase_count_matrix(
        test_objects, vocabulary_map, ngrammer=ngrammer, n_jobs=4
    )
    assert count_matrix_split.shape[0] == count_matrix.shape[0]
    assert count_matrix_split.shape[1] == count_matrix.shape[1]
    assert count_matrix_split.nnz == count_matrix.nnz
    assert count_matrix_split.shape[0] == len(test_objects)
    assert count_matrix_split.shape[1] == len(vocabulary_split)
    assert count_matrix_split.nnz > 0

    assert np.all(count_matrix_split.data == count_matrix.data)


@pytest.mark.parametrize("ngram_range", [3, 2])
@pytest.mark.parametrize("token_pattern", [r"(?u)\b\w[-'\w]+\b", r"(?u)\b\w\w+\b"])
@pytest.mark.parametrize("max_features", [1000, 100])
def test_matching_sklearn(test_objects, ngram_range, token_pattern, max_features):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    ngrammer = create_ngrammer((1, ngram_range), token_pattern=token_pattern)
    vocabulary = build_keyphrase_vocabulary(
        test_objects,
        n_jobs=1,
        max_features=max_features,
        min_occurrences=1,
        ngrammer=ngrammer,
        stop_words=ENGLISH_STOP_WORDS,
    )
    vocabulary_map = {word: i for i, word in enumerate(sorted(vocabulary))}
    count_matrix = build_keyphrase_count_matrix(
        test_objects,
        vocabulary_map,
        n_jobs=1,
        ngrammer=ngrammer,
    )

    vectorizer = CountVectorizer(
        ngram_range=(1, ngram_range),
        token_pattern=token_pattern,
        stop_words=None,
    ).fit(test_objects)
    matrix = vectorizer.transform(test_objects)

    vocab_subset = sorted(
        [
            x
            for x in vectorizer.get_feature_names_out()
            if x.split()[0] not in ENGLISH_STOP_WORDS
            and x.split()[-1] not in ENGLISH_STOP_WORDS
        ],
        key=lambda x: (
            vocabulary_map[x] if x in vocabulary_map else len(vocabulary_map) + 1
        ),
    )
    all_counts = np.squeeze(np.asarray(matrix.sum(axis=0)))
    vocab_counts = np.asarray(
        [all_counts[vectorizer.vocabulary_[x]] for x in vocab_subset]
    )
    vocab_counter = Counter(dict(zip(vocab_subset, vocab_counts)))
    vocab_subset = [x[0] for x in vocab_counter.most_common(max_features)]
    assert len(vocab_subset) == len(vocabulary)
    assert set(vocab_subset) == set(vocabulary)

    sklearn_matrix = CountVectorizer(
        ngram_range=(1, ngram_range),
        token_pattern=token_pattern,
        vocabulary=vocabulary_map,
    ).fit_transform(test_objects)

    assert count_matrix.shape == sklearn_matrix.shape
    assert np.all(count_matrix.toarray() == sklearn_matrix.toarray())


def assert_same_as_with_text_ngrams(
    objects, token_pattern, ngram_range, stop_words, max_features, min_occurrences
):
    ngrammer = CountVectorizer(
        token_pattern=token_pattern, ngram_range=ngram_range
    ).build_analyzer()
    keyphrases = build_keyphrase_vocabulary(
        objects,
        ngrammer=ngrammer,
        max_features=max_features,
        min_occurrences=min_occurrences,
        stop_words=stop_words,
        n_jobs=1,
    )
    expected = build_keyphrase_count_matrix(
        objects,
        {keyphrase: i for i, keyphrase in enumerate(keyphrases)},
        ngrammer=ngrammer,
        n_jobs=1,
    )

    matrix, result = build_object_x_keyphrase_matrix(
        objects,
        token_pattern=token_pattern,
        ngram_range=ngram_range,
        stop_words=stop_words,
        max_features=max_features,
        min_occurrences=min_occurrences,
        n_jobs=1,
    )
    assert result == keyphrases
    assert matrix.shape == expected.shape
    assert matrix.dtype == expected.dtype
    np.testing.assert_array_equal(matrix.indptr, expected.indptr)
    np.testing.assert_array_equal(matrix.indices, expected.indices)
    np.testing.assert_array_equal(matrix.data, expected.data)


@pytest.mark.parametrize("ngram_range", [(1, 4), (2, 3), (1, 1)])
@pytest.mark.parametrize("stop_words", [ENGLISH_STOP_WORDS, frozenset()])
@pytest.mark.parametrize("max_features, min_occurrences", [(50_000, 2), (300, 1)])
def test_word_ngrams_counted_as_numbers(
    test_objects, ngram_range, stop_words, max_features, min_occurrences
):
    assert_same_as_with_text_ngrams(
        test_objects
        + ["", "of the", test_objects[0], "Ünder 東京 CAFÉ, ünder 東京 café"],
        r"(?u)\b\w[-'\w]+\b",
        ngram_range,
        stop_words,
        max_features,
        min_occurrences,
    )


@pytest.mark.parametrize("max_features", range(1, 12))
def test_ties_between_word_ngrams(max_features):
    # Equally common n-grams stay in the order of the documents, then by length and place
    objects = ["d c b a", "b d c e", "e d c"]
    assert_same_as_with_text_ngrams(
        objects, r"\w", (1, 3), frozenset(), max_features, 1
    )


@pytest.mark.parametrize("token_pattern", [r"\w+ \w+|\w+", r"\w+ ?", r"\w*"])
def test_ngrams_of_tokens_that_are_not_words(token_pattern):
    # "a b" and "c" have the same text as "a" and "b c"
    objects = ["a b, c, d", "a, b c, d", "b, a b c d", "d. a, c d"]
    assert_same_as_with_text_ngrams(
        objects, token_pattern, (1, 3), frozenset(["a"]), 50, 1
    )


def test_many_different_words():
    # With 32-bit numbers "w0 w5" and "w32768 w5" would be the same
    objects = [" ".join(f"w{i}" for i in range(2**17)), "w0 w5", "w32768 w5"]
    assert_same_as_with_text_ngrams(objects, r"\w+", (2, 2), frozenset(), 10, 1)


def test_word_ngrams_do_not_use_the_text_functions(monkeypatch):
    # The tests above would also pass if the functions for tokenizers did all the work
    monkeypatch.setattr("toponymy.keyphrases.build_keyphrase_vocabulary", None)
    matrix, keyphrases = build_object_x_keyphrase_matrix(
        ["the red fox", "red fox", ""], min_occurrences=2, verbose=True
    )
    assert keyphrases == ["red", "fox", "red fox"]
    assert matrix.toarray().tolist() == [[1, 1, 1], [1, 1, 1], [0, 0, 0]]


@pytest.mark.parametrize("objects", [["", "a"], ["of the"], ["red green", "blue sky"]])
def test_no_word_ngram_is_frequent_enough(objects):
    with pytest.raises(ValueError, match="No keyphrases found"):
        build_object_x_keyphrase_matrix(objects, min_occurrences=2, n_jobs=1)


@pytest.mark.parametrize("n_keyphrases", [3, 5])
@pytest.mark.parametrize("diversify_alpha", [0.0, 0.5, 1.0])
def test_central_keyphrases_result_sizes(
    cluster_layer,
    matrix,
    keyphrases,
    keyphrase_vectors,
    embedder,
    n_keyphrases,
    diversify_alpha,
):
    central_keyphrases_results = central_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        keyphrase_vectors,
        embedder,
        diversify_alpha=diversify_alpha,
        n_keyphrases=n_keyphrases,
    )
    assert len(central_keyphrases_results) == len(np.unique(cluster_layer)) - 1
    if diversify_alpha == 1.0:
        print(central_keyphrases_results)
    assert (
        all([len(x) == n_keyphrases for x in central_keyphrases_results])
        and central_keyphrases_results
    )
    assert all([len(set(x)) == n_keyphrases for x in central_keyphrases_results])


def test_central_keyphrases(
    cluster_layer, matrix, keyphrases, keyphrase_vectors, embedder
):
    central_results = central_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        keyphrase_vectors,
        embedder,
        diversify_alpha=0.0,
        n_keyphrases=10,
    )
    for cluster_num, keyphrases_list in enumerate(central_results):
        phrases_indices_in_cluster = np.unique(
            matrix[cluster_layer == cluster_num].indices
        )
        weights = np.sum(matrix[cluster_layer == cluster_num].toarray(), axis=0)
        null_centroid = np.mean(keyphrase_vectors, axis=0)
        shifted_keyphrase_vectors = normalize(keyphrase_vectors - null_centroid)
        keyphrase_centroid = np.average(
            keyphrase_vectors[phrases_indices_in_cluster] - null_centroid,
            axis=0,
            weights=weights[phrases_indices_in_cluster],
        )
        assert keyphrases_list == sorted(
            keyphrases_list,
            key=lambda x: 1.0
            - (shifted_keyphrase_vectors[keyphrases.index(x)] @ keyphrase_centroid),
        )
        worst_keyphrase_match_similarity = min(
            [
                shifted_keyphrase_vectors[keyphrases.index(x)] @ keyphrase_centroid
                for x in keyphrases_list
            ]
        )
        assert worst_keyphrase_match_similarity >= max(
            [
                shifted_keyphrase_vectors[i] @ keyphrase_centroid
                for i in phrases_indices_in_cluster
                if keyphrases[i] not in keyphrases_list
            ]
        )


@pytest.mark.parametrize("n_keyphrases", [3, 5])
@pytest.mark.parametrize("diversify_alpha", [0.0, 0.5, 1.0])
def test_bm25_keyphrases_result_sizes(
    cluster_layer,
    matrix,
    keyphrases,
    keyphrase_vectors,
    embedder,
    n_keyphrases,
    diversify_alpha,
):
    bm25_keyphrases_results = bm25_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        keyphrase_vectors,
        embedder,
        diversify_alpha=diversify_alpha,
        n_keyphrases=n_keyphrases,
    )
    assert len(bm25_keyphrases_results) == len(np.unique(cluster_layer)) - 1
    assert all([len(x) == n_keyphrases for x in bm25_keyphrases_results])
    assert all([len(set(x)) == n_keyphrases for x in bm25_keyphrases_results])


def test_bm25_keyphrases(
    cluster_layer, matrix, keyphrases, keyphrase_vectors, embedder, topic_objects
):
    bm25_results = bm25_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        keyphrase_vectors,
        embedder,
        diversify_alpha=0.0,
    )
    bm25_objects = [
        "\n".join(x["paragraphs"]) for x in topic_objects if x["topic"] != "No topic"
    ]
    retriever = bm25s.BM25()
    corpus_tokens = bm25s.tokenize(bm25_objects)
    retriever.index(corpus_tokens)
    scoring = [
        [retriever.get_scores([x]) for x in bm25_results[i]]
        for i in range(len(bm25_results))
    ]

    for i in range(len(scoring)):
        score_for_cluster = [x[i] for x in scoring[i]]
        assert sorted(score_for_cluster, reverse=True) == score_for_cluster
        for j in range(len(scoring)):
            if i == j:
                continue
            assert min(score_for_cluster) >= max(
                [
                    x[i]
                    for n, x in enumerate(scoring[j])
                    if bm25_results[j][n] not in bm25_results[i]
                ]
            )


def test_bm25_keyphrases_do_not_depend_on_object_order(
    cluster_layer, matrix, keyphrases, keyphrase_vectors, embedder
):
    order = np.random.default_rng(0).permutation(len(cluster_layer))
    original = bm25_keyphrases(
        cluster_layer, matrix, keyphrases, keyphrase_vectors.copy(), embedder
    )
    shuffled = bm25_keyphrases(
        cluster_layer[order],
        matrix[order],
        keyphrases,
        keyphrase_vectors.copy(),
        embedder,
    )
    assert shuffled == original


@pytest.mark.parametrize("n_keyphrases", [3, 5])
@pytest.mark.parametrize("diversify_alpha", [0.0, 0.5, 1.0])
def test_information_weighted_keyphrases_result_sizes(
    cluster_layer,
    matrix,
    keyphrases,
    keyphrase_vectors,
    embedder,
    n_keyphrases,
    diversify_alpha,
):
    bm25_keyphrases_results = information_weighted_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        keyphrase_vectors,
        embedder,
        max_alpha=diversify_alpha,
        n_keyphrases=n_keyphrases,
    )
    assert len(bm25_keyphrases_results) == len(np.unique(cluster_layer)) - 1
    assert all([len(x) == n_keyphrases for x in bm25_keyphrases_results])
    assert all([len(set(x)) == n_keyphrases for x in bm25_keyphrases_results])


def test_information_weighted_keyphrases(
    cluster_layer, matrix, keyphrases, keyphrase_vectors, embedder
):
    iwt_results = information_weighted_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        np.zeros_like(keyphrase_vectors),
        embedder,
        min_alpha=0.0,
        max_alpha=0.0,
    )
    sub_matrix, class_layer, column_map = subset_matrix_and_class_labels(
        cluster_layer, matrix
    )
    iwt_transformer = InformationWeightTransformer(weight_power=2.0, prior_strength=0.1)
    class_layer = cluster_layer[cluster_layer >= 0]
    iwt_transformer.fit(sub_matrix, class_layer)
    iwt_weights = iwt_transformer.information_weights_
    iwt_matrix = np.log1p(sub_matrix.toarray()) * iwt_weights
    scoring = [
        np.asarray(
            [
                iwt_matrix[class_layer == j][
                    :, [column_map[keyphrases.index(x)] for x in iwt_results[i]]
                ].sum(axis=0)
                for j in range(cluster_layer.max() + 1)
            ]
        ).T
        for i in range(len(iwt_results))
    ]
    for i in range(len(scoring)):
        score_for_cluster = [x[i] for x in scoring[i]]
        assert sorted(score_for_cluster, reverse=True) == score_for_cluster
        for j in range(len(scoring)):
            if i == j:
                continue
            assert min(score_for_cluster) >= max(
                [
                    x[i]
                    for n, x in enumerate(scoring[j])
                    if iwt_results[j][n] not in iwt_results[i]
                ]
            )


@pytest.mark.parametrize("n_keyphrases", [3, 5])
@pytest.mark.parametrize(
    "submodular_function", ["saturated_coverage", "facility_location", "graph_cut"]
)
def test_submodular_keyphrases_result_sizes(
    cluster_layer,
    matrix,
    keyphrases,
    keyphrase_vectors,
    embedder,
    n_keyphrases,
    submodular_function,
):
    submodular_keyphrases_results = submodular_selection_information_keyphrases(
        cluster_layer,
        matrix,
        keyphrases,
        keyphrase_vectors,
        embedder,
        submodular_function=submodular_function,
        n_keyphrases=n_keyphrases,
    )
    assert len(submodular_keyphrases_results) == len(np.unique(cluster_layer)) - 1
    assert (
        all([len(x) == n_keyphrases for x in submodular_keyphrases_results])
        and submodular_keyphrases_results
    )
    assert all([len(set(x)) == n_keyphrases for x in submodular_keyphrases_results])
