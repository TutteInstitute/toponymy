from unittest.mock import MagicMock
from functools import partial
from toponymy.cluster_layer import (
    ClusterLayerSummaryText,
    ClusterLayerText,
)
from toponymy.templates import PROMPT_TEMPLATES, SUMMARY_PROMPT_TEMPLATES

from toponymy.toponymy import Toponymy
from toponymy.llm_wrappers import (
    OllamaNamer,
    AsyncOllamaNamer,
    LLMWrapper,
)
from toponymy.tools.notebook_test_helpers import get_test_ollama_model
from toponymy.tests.conftest import ollama_has_model
from toponymy.keyphrases import KeyphraseBuilder

import itertools
from sklearn.metrics import pairwise_distances
from scipy.optimize import linear_sum_assignment
from pathlib import Path

import numpy as np
import pandas as pd

import pytest
import logging

logger = logging.getLogger(__name__)


def test_toponymy_clusterer_keyword_args_override_defaults():
    clusterer = MagicMock(spec=["fit_predict"])
    clusterer.fit_predict.side_effect = RuntimeError("stop after clusterer call")
    model = Toponymy(MagicMock(), MagicMock(), clusterer, verbose=True)

    with pytest.raises(RuntimeError, match="stop after clusterer call"):
        model.fit(
            [],
            np.empty((0, 2)),
            np.empty((0, 2)),
            verbose=False,
            show_progress_bar=False,
        )

    assert clusterer.fit_predict.call_args.kwargs["verbose"] is False
    assert clusterer.fit_predict.call_args.kwargs["show_progress_bar"] is False


def test_toponymy(
    llm,
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    cluster_label_vector,
    subtopic_objects,
):
    model = Toponymy(
        llm,
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1),
        object_description="sentences",
        corpus_description="collection of sentences",
        lowest_detail_level=0.8,
        highest_detail_level=1.0,
        verbose=True,
    )
    model.fit(all_sentences, object_vectors, clusterable_vectors)
    embedded_topic_names = embedder.encode(model.topic_names_[1])
    logger.info(f"Topic names: {model.topic_names_[1]}")
    distance_matrix = pairwise_distances(
        embedded_topic_names,
        embedder.encode([topic["topic"] for topic in subtopic_objects]),
        metric="cosine",
    )
    row_matching, col_matching = linear_sum_assignment(distance_matrix)
    assert distance_matrix[row_matching, col_matching].mean() < 0.6
    assert np.all(
        pd.Series(model.cluster_layers_[1].cluster_labels)
        .map(dict(np.vstack([np.arange(5), col_matching]).T))
        .values
        == cluster_label_vector
    )


def test_toponymy_resyncs_runtime_layer_config_for_prefit_clusterer(
    llm,
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    # Pre-fit clusterer with old settings
    clusterer.fit(
        clusterable_vectors,
        object_vectors,
        exemplar_delimiters=["<<OLD>>", "<</OLD>>"],
        show_progress_bar=False,
        verbose=False,
    )

    new_exemplar_delimiters = ["<EXAMPLE>", "</EXAMPLE>"]

    model = Toponymy(
        llm,
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1),
        object_description="sentences",
        corpus_description="collection of sentences",
        lowest_detail_level=0.8,
        highest_detail_level=1.0,
        exemplar_delimiters=new_exemplar_delimiters,
        verbose=True,
    )

    model.fit(all_sentences, object_vectors, clusterable_vectors)

    # runtime config should be updated
    assert all(
        layer.exemplar_delimiters == new_exemplar_delimiters
        for layer in model.cluster_layers_
    )

    assert all(
        layer.show_progress_bar == model.show_progress_bars
        for layer in model.cluster_layers_
    )

    assert all(layer.verbose == model.verbose for layer in model.cluster_layers_)


# @pytest.mark.skip(reason="Lowering runtime for CI")
def test_toponymy_alternative_options(
    async_llm,
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    subtopic_objects,
    cluster_label_vector,
):
    clusterer.fit(
        clusterable_vectors,
        object_vectors,
        object_to_text_function=lambda x: x,
    )
    model = Toponymy(
        async_llm,
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1, verbose=True, embedder=embedder),
        object_description="sentences",
        corpus_description="collection of sentences",
        lowest_detail_level=0.8,
        highest_detail_level=1.0,
        verbose=True,
    )
    topic_name_vectors = model.fit_predict(
        all_sentences,
        object_vectors,
        clusterable_vectors,
        keyphrase_method="bm25",
        subtopic_method="information_weighted",
    )
    embedded_topic_names = embedder.encode(model.topic_names_[1])
    distance_matrix = pairwise_distances(
        embedded_topic_names,
        embedder.encode([topic["topic"] for topic in subtopic_objects]),
        metric="cosine",
    )
    row_matching, col_matching = linear_sum_assignment(distance_matrix)
    assert distance_matrix[row_matching, col_matching].sum() < 2.7
    assert np.all(
        pd.Series(model.cluster_layers_[1].cluster_labels)
        .map(dict(np.vstack([np.arange(5), col_matching]).T))
        .values
        == cluster_label_vector
    )
    assert len(str(model.topic_tree_)) > 10


# @pytest.mark.skip(reason="Lowering runtime for CI")
def test_toponymy_alternative_options_2(
    async_llm,
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    subtopic_objects,
    cluster_label_vector,
):
    clusterer.fit(
        clusterable_vectors,
        object_vectors,
        object_to_text_function=lambda x: x,
    )
    model = Toponymy(
        async_llm,
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1, verbose=True, embedder=embedder),
        object_description="sentences",
        corpus_description="collection of sentences",
        lowest_detail_level=0.8,
        highest_detail_level=1.0,
        verbose=True,
    )
    topic_name_vectors = model.fit_predict(
        all_sentences,
        object_vectors,
        clusterable_vectors,
        keyphrase_method="bm25",
        subtopic_method="information_weighted",
    )
    embedded_topic_names = embedder.encode(model.topic_names_[1])
    distance_matrix = pairwise_distances(
        embedded_topic_names,
        embedder.encode([topic["topic"] for topic in subtopic_objects]),
        metric="cosine",
    )
    row_matching, col_matching = linear_sum_assignment(distance_matrix)
    assert distance_matrix[row_matching, col_matching].sum() < 2.7
    assert np.all(
        pd.Series(model.cluster_layers_[1].cluster_labels)
        .map(dict(np.vstack([np.arange(5), col_matching]).T))
        .values
        == cluster_label_vector
    )
    assert len(str(model.topic_tree_)) > 10


# @pytest.mark.skip(reason="Lowering runtime for CI")
def test_toponymy_with_ollama(
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    cluster_label_vector,
    subtopic_objects,
    ollama_running,
):
    """Integration test using Ollama for local LLM inference.

    Uses a very small model suitable for CI environments with limited resources.
    The test will check system resources and skip if insufficient.
    """

    model_name = get_test_ollama_model()
    if not ollama_running:
        pytest.skip("Ollama service is not available or failed to start")

    if not ollama_has_model(model_name):
        pytest.skip(f"Ollama model {model_name} is not available")

    ollama_llm = OllamaNamer(
        model=model_name,  # Very small model for CI
        api_base="http://localhost:11434",
    )

    # Set a timeout for the entire model fitting process
    import signal

    def timeout_handler(signum, frame):
        raise TimeoutError("Ollama test timed out")

    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(120)  # 2 minute timeout for model fitting
    else:
        logger.warning("SIGALRM unavailable; relying on the CI job timeout")

    try:
        model = Toponymy(
            ollama_llm,
            embedder,
            clusterer,
            keyphrase_builder=KeyphraseBuilder(n_jobs=1),
            object_description="sentences",
            corpus_description="collection of sentences",
            lowest_detail_level=0.8,
            highest_detail_level=1.0,
            verbose=True,
        )

        model.fit(all_sentences, object_vectors, clusterable_vectors)

        # Verify that topic names were generated
        n_topic_names = len(model.topic_names_[1])
        logger.info(f"Number of sync Ollama generated topic names: {n_topic_names}")
        logger.info(f"Ollama generated topic names: {model.topic_names_[1]}")
        assert n_topic_names > 0

        # Check that topic names are mostly reasonable strings
        non_empty = [t for t in model.topic_names_[1] if t.strip()]
        assert len(non_empty) > 0, "No topic names were generated at all"
        assert (
            len(non_empty) / n_topic_names >= 0.8
        ), f"Too many empty topic names: {len(non_empty)}/{n_topic_names} non-empty"

        # Verify cluster structure is maintained
        assert len(model.cluster_layers_[1].cluster_labels) == len(cluster_label_vector)

    except TimeoutError:
        pytest.skip("Ollama test timed out - likely too slow for CI environment")
    finally:
        if has_alarm:
            signal.alarm(0)  # Cancel the alarm


# @pytest.mark.skip(reason="Lowering runtime for CI")
def test_toponymy_async_ollama(
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    cluster_label_vector,
    subtopic_objects,
    ollama_running,
):
    """Integration test using AsyncOllama for concurrent local LLM inference.

    Uses a very small model suitable for CI environments with limited resources.
    The test will check system resources and skip if insufficient.
    """

    model_name = get_test_ollama_model()
    if not ollama_running:
        pytest.skip("Ollama service is not available or failed to start")

    if not ollama_has_model(model_name):
        pytest.skip(f"Ollama model {model_name} is not available")

    # Use async Ollama with very limited concurrency for small models
    async_ollama_llm = AsyncOllamaNamer(
        model=model_name,  # Very small model for CI
        api_base="http://localhost:11434",
        max_concurrent_requests=1,  # Very conservative for small models and CI
    )

    clusterer.fit(
        clusterable_vectors,
        object_vectors,
        object_to_text_function=lambda x: x,
    )

    # Set a timeout for the entire async model fitting process
    import signal

    def timeout_handler(signum, frame):
        raise TimeoutError("AsyncOllama test timed out")

    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(180)  # 3 minute timeout for async model fitting
    else:
        logger.warning("SIGALRM unavailable; relying on the CI job timeout")

    try:
        model = Toponymy(
            async_ollama_llm,
            embedder,
            clusterer,
            keyphrase_builder=KeyphraseBuilder(
                n_jobs=1, verbose=True, embedder=embedder
            ),
            object_description="sentences",
            corpus_description="collection of sentences",
            lowest_detail_level=0.8,
            highest_detail_level=1.0,
            verbose=True,
        )

        topic_name_vectors = model.fit_predict(
            all_sentences,
            object_vectors,
            clusterable_vectors,
            keyphrase_method="bm25",
            subtopic_method="information_weighted",
        )

        # Verify that topic names were generated
        n_topic_names = len(model.topic_names_[1])
        logger.info(f"Number of async Ollama generated topic names: {n_topic_names}")
        logger.info(f"Async Ollama generated topic names: {model.topic_names_[1]}")

        assert n_topic_names > 0

        # Check that topic names are mostly reasonable strings
        non_empty = [t for t in model.topic_names_[1] if t.strip()]
        assert len(non_empty) > 0, "No topic names were generated at all"
        assert (
            len(non_empty) / n_topic_names >= 0.8
        ), f"Too many empty topic names: {len(non_empty)}/{n_topic_names} non-empty"

        # Verify cluster structure is maintained
        assert len(model.cluster_layers_[1].cluster_labels) == len(cluster_label_vector)

        # Verify topic tree was generated
        assert len(str(model.topic_tree_)) > 10

    except TimeoutError:
        pytest.skip("AsyncOllama test timed out - likely too slow for CI environment")
    finally:
        if has_alarm:
            signal.alarm(0)  # Cancel the alarm


class MockNamer(LLMWrapper):
    """In-memory namer returning canned JSON. Distinguishes single-topic
    naming (max_tokens=128) from cluster naming (max_tokens=1024) similarly
    to the original Ollama mock."""

    def __init__(self, single_responses, cluster_responses):
        self.model = "mock-model"
        self._single = itertools.cycle(single_responses)
        self._cluster = itertools.cycle(cluster_responses)

    def _next(self, max_tokens):
        return next(self._cluster if max_tokens > 500 else self._single)

    def _call_llm(self, prompt, temperature, max_tokens):
        return self._next(max_tokens)

    def _call_llm_with_system_prompt(self, prompt, temperature, max_tokens):
        return self._next(max_tokens)


def test_toponymy_with_mock_namer(
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
    cluster_label_vector,
):
    single_topic_responses = [
        '{"topic_name": "Technology and Innovation", "topic_specificity": 0.8}',
        '{"topic_name": "Data Science Methods", "topic_specificity": 0.7}',
        '{"topic_name": "Machine Learning Applications", "topic_specificity": 0.9}',
        '{"topic_name": "AI Research", "topic_specificity": 0.6}',
        '{"topic_name": "Computing Technologies", "topic_specificity": 0.5}',
    ]

    cluster_topic_responses = [
        '{"new_topic_name_mapping": ["Advanced Technology", "Data Analytics", "ML Systems", "AI Studies", "Tech Infrastructure"], "topic_specificities": [0.8, 0.7, 0.9, 0.6, 0.5]}',
        '{"new_topic_name_mapping": ["Innovation Hub", "Science Methods", "Learning Apps", "Research Areas", "Computing Tech"], "topic_specificities": [0.75, 0.65, 0.85, 0.55, 0.45]}',
    ]

    namer = MockNamer(single_topic_responses, cluster_topic_responses)

    model = Toponymy(
        namer,
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1),
        object_description="sentences",
        corpus_description="collection of sentences",
        lowest_detail_level=0.8,
        highest_detail_level=1.0,
        verbose=True,
    )
    model.fit(all_sentences, object_vectors, clusterable_vectors)

    # Verify topic names
    assert len(model.topic_names_[1]) > 0
    for topic_name in model.topic_names_[1]:
        assert isinstance(topic_name, str)
        assert len(topic_name.strip()) > 0
    # Verify cluster structure
    assert len(model.cluster_layers_[1].cluster_labels) == len(cluster_label_vector)


@pytest.mark.parametrize(
    "keyphrase_method", ["saturated_coverage", "facility_location", "graph_cut"]
)
def test_fit_with_submodular_keyphrases(
    keyphrase_method,
    embedder,
    clusterer,
    all_sentences,
    object_vectors,
    clusterable_vectors,
):
    prompts = []

    class Namer(MockNamer):
        def _call_llm_with_system_prompt(self, prompt, temperature, max_tokens):
            prompts.append(prompt["user"])
            return self._next(max_tokens)

        def generate_topic_cluster_names(self, prompt, old_names, **kwargs):
            return old_names

    clusterer.fit(clusterable_vectors, object_vectors)
    model = Toponymy(
        Namer(['{"topic_name": "A topic", "topic_specificity": 0.5}'], []),
        embedder,
        clusterer,
        keyphrase_builder=KeyphraseBuilder(n_jobs=1),
    )
    model.fit(
        all_sentences,
        object_vectors,
        clusterable_vectors,
        keyphrase_method=keyphrase_method,
    )

    clusters = model.cluster_layers_[0].keyphrases
    assert clusters
    for keyphrases in clusters:
        assert any(", ".join(keyphrases) in prompt for prompt in prompts)


def test_toponymy_uses_summary_templates_for_summary_layer_class():
    model = Toponymy(
        MagicMock(),
        MagicMock(),
        layer_class=ClusterLayerSummaryText,
        prompt_template=PROMPT_TEMPLATES,
    )

    assert model.prompt_template == SUMMARY_PROMPT_TEMPLATES


def test_toponymy_uses_default_templates_for_regular_layer_class():
    model = Toponymy(
        MagicMock(),
        MagicMock(),
        layer_class=ClusterLayerText,
    )

    assert model.prompt_template == PROMPT_TEMPLATES


def test_toponymy_does_not_override_custom_prompt_templates():
    custom_template = {"custom": "template"}

    model = Toponymy(
        MagicMock(),
        MagicMock(),
        layer_class=ClusterLayerSummaryText,
        prompt_template=custom_template,
    )

    assert model.prompt_template is custom_template


def test_toponymy_uses_summary_templates_for_partial_summary_layer_class():
    partial_layer_class = partial(ClusterLayerSummaryText, n_keyphrases=32)

    model = Toponymy(
        MagicMock(),
        MagicMock(),
        layer_class=partial_layer_class,
    )

    assert model.prompt_template == SUMMARY_PROMPT_TEMPLATES


def test_toponymy_accepts_partial_regular_layer_class():
    model = Toponymy(
        MagicMock(),
        MagicMock(),
        layer_class=partial(ClusterLayerText, n_keyphrases=32),
    )

    assert model.prompt_template == PROMPT_TEMPLATES


def test_toponymy_accepts_non_class_layer_factory():
    def make_layer(*args, **kwargs):
        return ClusterLayerText(*args, **kwargs)

    model = Toponymy(
        MagicMock(),
        MagicMock(),
        layer_class=make_layer,
    )

    assert model.prompt_template == PROMPT_TEMPLATES


def test_toponymy_rejects_layer_class_that_prefit_clusterer_did_not_build():
    clusterer = MagicMock()
    clusterer.cluster_layers_ = [MagicMock(spec=ClusterLayerText)]
    clusterer.cluster_tree_ = {}
    model = Toponymy(
        MagicMock(),
        MagicMock(),
        clusterer,
        layer_class=ClusterLayerSummaryText,
    )

    with pytest.raises(
        ValueError, match="incompatible with layer_class=ClusterLayerSummaryText"
    ):
        model.fit(["a"], np.zeros((1, 2)), np.zeros((1, 2)))


class _StopAfterLayerSetup(Exception):
    pass


def _fit_until_layer_setup(model, monkeypatch):
    real_sync = Toponymy._sync_layer_runtime_config

    def stop(self):
        real_sync(self)
        raise _StopAfterLayerSetup

    monkeypatch.setattr(Toponymy, "_sync_layer_runtime_config", stop)
    with pytest.raises(_StopAfterLayerSetup):
        model.fit(["a"], np.zeros((1, 2)), np.zeros((1, 2)))
    return model.cluster_layers_[0].prompt_template


def _prefit_clusterer(layer):
    clusterer = MagicMock()
    clusterer.cluster_layers_ = [layer]
    clusterer.cluster_tree_ = {}
    return clusterer


def test_toponymy_applies_custom_prompt_template_to_prefit_layers(monkeypatch):
    custom_template = {"layer": {}, "disambiguate_topics": {}}
    layer = ClusterLayerText(np.zeros(1, dtype=int), np.zeros((1, 2)), layer_id=0)
    model = Toponymy(
        MagicMock(),
        MagicMock(),
        _prefit_clusterer(layer),
        prompt_template=custom_template,
    )

    assert _fit_until_layer_setup(model, monkeypatch) is custom_template


@pytest.mark.parametrize("layer_class", [ClusterLayerText, ClusterLayerSummaryText])
def test_toponymy_default_template_keeps_prefit_layer_template(
    layer_class, monkeypatch
):
    layer_template = {"layer": {}, "disambiguate_topics": {}}
    layer = ClusterLayerSummaryText(
        np.zeros(1, dtype=int),
        np.zeros((1, 2)),
        layer_id=0,
        prompt_template=layer_template,
    )
    model = Toponymy(
        MagicMock(), MagicMock(), _prefit_clusterer(layer), layer_class=layer_class
    )

    assert _fit_until_layer_setup(model, monkeypatch) is layer_template
