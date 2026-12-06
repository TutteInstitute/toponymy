"""A LiteLLM based namer sends the JSON schema a prompt carries to the provider."""

import asyncio
import json
import warnings
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from toponymy.llm_wrappers import (
    DEFAULT_CONNECTIVITY_JSON_SCHEMA,
    DEFAULT_CONNECTIVITY_PROMPT,
    AnthropicNamer,
    AsyncAnthropicNamer,
    AsyncAzureAINamer,
    AsyncCohereNamer,
    AsyncGoogleGeminiNamer,
    AsyncLiteLLMNamer,
    AsyncLLMWrapper,
    AsyncOllamaNamer,
    AsyncOpenAINamer,
    AsyncTogether,
    AzureAINamer,
    CohereNamer,
    FailFastLLMError,
    GoogleGeminiNamer,
    InvalidLLMInputError,
    LiteLLMNamer,
    LLMWrapper,
    OllamaNamer,
    OpenAINamer,
    ReplicateNamer,
    TogetherNamer,
    _connectivity_probe_prompt,
)
from toponymy.prompt_construction import (
    distinguish_topic_names_prompt,
    topic_name_prompt,
)
from toponymy.tests.helpers.errors import (
    LiteLLMBadRequestError,
    LiteLLMRateLimitError,
    LiteLLMUnprocessableEntityError,
    make_litellm_error,
)
from toponymy.tests.helpers.llm_test_config import make_prompt

NAMERS = pytest.mark.parametrize(
    "namer_class", [LiteLLMNamer, AsyncLiteLLMNamer], ids=["sync", "async"]
)

JSON_SCHEMA = {
    "type": "object",
    "properties": {"topic_name": {"type": "string"}},
    "required": ["topic_name"],
    "additionalProperties": False,
}

TOPIC_NAME_RESPONSE = json.dumps({"topic_name": "Machine Learning"})

ALL_TOPIC_NAMES = [["Topic A", "Topic B"], ["Topic C", "Topic D"]]
EXEMPLAR_TEXTS = [["Example text for Topic A"], ["Example text for Topic B"]]
KEYPHRASES = [["keyphrase1", "keyphrase2"], ["keyphrase3", "keyphrase4"]]

# Factories that leave both response_format options to detection.
AUTODETECTING_FACTORIES = [
    (OpenAINamer, {}),
    (AsyncOpenAINamer, {}),
    (AnthropicNamer, {}),
    (AsyncAnthropicNamer, {}),
    (AzureAINamer, {"model": "gpt-4o-mini", "endpoint": "https://example.invalid"}),
    (
        AsyncAzureAINamer,
        {"model": "gpt-4o-mini", "endpoint": "https://example.invalid"},
    ),
    (GoogleGeminiNamer, {}),
    (AsyncGoogleGeminiNamer, {}),
    (TogetherNamer, {}),
    (AsyncTogether, {}),
    (OllamaNamer, {}),
    (AsyncOllamaNamer, {}),
]
# Factories that turn JSON object output off.
JSON_OBJECT_OFF_FACTORIES = [
    (CohereNamer, {}),
    (AsyncCohereNamer, {}),
    (ReplicateNamer, {}),
]
ALL_FACTORIES = AUTODETECTING_FACTORIES + JSON_OBJECT_OFF_FACTORIES

IGNORE_DEPRECATED_FACTORIES = pytest.mark.filterwarnings(
    "ignore:.* is deprecated:FutureWarning"
)


def factory_ids(factories):
    return [factory.__name__ for factory, _ in factories]


def prompt_with_schema(label="test"):
    return {**make_prompt(label), "json_schema": dict(JSON_SCHEMA)}


def make_namer(
    namer_class, *, json_schema_detected=True, json_object_detected=True, **kwargs
):
    """A namer for which litellm reports the given support, without asking litellm."""
    namer = namer_class(api_key="dummy", model="openai/gpt-4o-mini", **kwargs)
    namer._detect_json_schema_support = Mock(return_value=json_schema_detected)
    namer._detect_json_object_support = Mock(return_value=json_object_detected)
    return namer


def chat_response(content=TOPIC_NAME_RESPONSE):
    return Mock(choices=[Mock(message=Mock(content=content))])


def bad_request(message="test error"):
    return LiteLLMBadRequestError(message=message, llm_provider="openai", model="gpt-4")


@contextmanager
def litellm_completion(namer, side_effect):
    """Replace the litellm call a namer makes, with a mock that records each request."""
    if isinstance(namer, AsyncLiteLLMNamer):
        completion = AsyncMock(side_effect=side_effect)
        with patch("litellm.acompletion", new=completion):
            yield completion
    else:
        with patch("litellm.completion", side_effect=side_effect) as completion:
            yield completion


def send(namer, prompt, rendering="system"):
    """Send one prompt the way naming does, below retries and error translation."""
    if isinstance(namer, AsyncLiteLLMNamer):
        method = (
            namer._call_single_llm_with_system
            if rendering == "system"
            else namer._call_single_llm
        )
        return asyncio.run(method(prompt, temperature=0.4, max_tokens=20))

    method = (
        namer._call_llm_with_system_prompt if rendering == "system" else namer._call_llm
    )
    return method(prompt, temperature=0.4, max_tokens=20)


def check_connectivity(namer, *args, **kwargs):
    if isinstance(namer, AsyncLiteLLMNamer):
        return asyncio.run(namer.aconnectivity_status(*args, **kwargs))
    return namer.connectivity_status(*args, **kwargs)


def response_format_type(request):
    response_format = request.kwargs.get("response_format")
    return None if response_format is None else response_format["type"]


def resolved_response_format(namer, prompt):
    return namer._provider_kwargs(
        messages=[], temperature=0.4, max_tokens=20, prompt=prompt
    ).get("response_format")


# Which response_format goes out


@NAMERS
@pytest.mark.parametrize(
    "use_json_schema, use_json_object, json_schema_detected, json_object_detected, "
    "expected",
    [
        # An explicit use_json_schema decides, whatever litellm reports.
        (True, None, False, True, "json_schema"),
        (True, False, False, False, "json_schema"),
        (False, True, True, False, "json_object"),
        (False, False, True, True, None),
        (False, None, True, True, "json_object"),
        (False, None, True, False, None),
        # An explicit use_json_object keeps schemas from being detected.
        (None, True, True, False, "json_object"),
        (None, False, True, True, None),
        # With neither set, a schema is preferred, then json_object, then nothing.
        (None, None, True, True, "json_schema"),
        (None, None, False, True, "json_object"),
        (None, None, False, False, None),
    ],
)
def test_response_format_for_a_prompt_with_a_schema(
    namer_class,
    use_json_schema,
    use_json_object,
    json_schema_detected,
    json_object_detected,
    expected,
):
    namer = make_namer(
        namer_class,
        use_json_schema=use_json_schema,
        use_json_object=use_json_object,
        json_schema_detected=json_schema_detected,
        json_object_detected=json_object_detected,
    )

    response_format = resolved_response_format(namer, prompt_with_schema())

    assert (response_format or {}).get("type") == expected


@NAMERS
@pytest.mark.parametrize(
    "json_object_detected, expected", [(True, {"type": "json_object"}), (False, None)]
)
def test_prompt_without_a_schema_falls_back_to_json_object(
    namer_class, json_object_detected, expected
):
    """Template sets written before schemas existed are sent the way they were."""
    namer = make_namer(namer_class, json_object_detected=json_object_detected)

    assert resolved_response_format(namer, make_prompt()) == expected


@NAMERS
def test_schema_is_sent_as_a_strict_json_schema(namer_class):
    namer = make_namer(namer_class)
    prompt = prompt_with_schema()

    assert resolved_response_format(namer, prompt) == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": JSON_SCHEMA, "strict": True},
    }


@NAMERS
def test_request_built_without_a_prompt_carries_no_schema(namer_class):
    namer = make_namer(namer_class, use_json_schema=True)

    kwargs = namer._provider_kwargs(messages=[], temperature=0.4, max_tokens=20)

    assert kwargs["response_format"] == {"type": "json_object"}


@NAMERS
def test_using_both_json_object_and_json_schema_is_an_error(namer_class):
    with pytest.raises(ValueError, match="cannot both be True"):
        namer_class(api_key="dummy", use_json_object=True, use_json_schema=True)


@NAMERS
@pytest.mark.parametrize("rendering", ["system", "combined"])
def test_use_json_schema_requires_a_schema_on_the_prompt(namer_class, rendering):
    namer = make_namer(namer_class, use_json_schema=True)

    with litellm_completion(namer, [chat_response()]) as completion:
        with pytest.raises(InvalidLLMInputError, match="carry a json_schema"):
            send(namer, make_prompt(), rendering)

    completion.assert_not_called()


def test_missing_schema_stops_topic_naming():
    namer = make_namer(LiteLLMNamer, use_json_schema=True)

    with litellm_completion(namer, [chat_response()]) as completion:
        with pytest.raises(InvalidLLMInputError, match="carry a json_schema"):
            namer.generate_topic_name(make_prompt())

    completion.assert_not_called()


def test_missing_schema_stops_async_topic_naming():
    namer = make_namer(AsyncLiteLLMNamer, use_json_schema=True)

    with litellm_completion(namer, [chat_response()]) as completion:
        with pytest.raises(InvalidLLMInputError, match="carry a json_schema"):
            asyncio.run(namer.generate_topic_names([make_prompt()]))

    completion.assert_not_called()


@NAMERS
def test_use_json_schema_accepts_a_prompt_that_declares_no_schema(namer_class):
    """A prompt can say it has no schema, which a connectivity check relies on."""
    namer = make_namer(namer_class, use_json_schema=True)
    prompt = {**make_prompt(), "json_schema": None}

    assert resolved_response_format(namer, prompt) == {"type": "json_object"}


# Reporting support


@NAMERS
@pytest.mark.parametrize(
    "use_json_schema, use_json_object, json_schema_detected, expected",
    [
        (True, None, False, True),
        (False, None, True, False),
        (None, True, True, False),
        (None, False, True, False),
        (None, None, True, True),
        (None, None, False, False),
    ],
)
def test_supports_json_schema(
    namer_class, use_json_schema, use_json_object, json_schema_detected, expected
):
    namer = make_namer(
        namer_class,
        use_json_schema=use_json_schema,
        use_json_object=use_json_object,
        json_schema_detected=json_schema_detected,
    )

    assert namer.supports_json_schema is expected
    assert namer.supports_json_schema is expected

    detected = use_json_schema is None and use_json_object is None
    assert namer._detect_json_schema_support.call_count == (1 if detected else 0)


@NAMERS
def test_json_schema_support_is_what_litellm_reports(namer_class):
    namer = namer_class(api_key="dummy", model="openai/gpt-4o-mini")

    with patch("litellm.supports_response_schema", return_value=True) as supports:
        assert namer._detect_json_schema_support() is True
    supports.assert_called_once_with(model="openai/gpt-4o-mini")

    with patch("litellm.supports_response_schema", return_value=False):
        assert namer._detect_json_schema_support() is False

    with patch("litellm.supports_response_schema", side_effect=RuntimeError("boom")):
        assert namer._detect_json_schema_support() is False


def test_wrappers_outside_litellm_report_no_json_schema_support():
    class OtherWrapper(LLMWrapper):
        def _call_llm(self, prompt, temperature, max_tokens):
            return ""

        def _call_llm_with_system_prompt(self, prompt, temperature, max_tokens):
            return ""

    class OtherAsyncWrapper(AsyncLLMWrapper):
        pass

    assert OtherWrapper().supports_json_schema is False
    assert OtherAsyncWrapper().supports_json_schema is False


# A provider that turns a schema down


@NAMERS
@pytest.mark.parametrize(
    "error_class", [LiteLLMBadRequestError, LiteLLMUnprocessableEntityError]
)
@pytest.mark.parametrize("rendering", ["system", "combined"])
def test_rejected_schema_is_sent_again_without_it(namer_class, error_class, rendering):
    namer = make_namer(namer_class)
    responses = [make_litellm_error(error_class), chat_response()]

    with litellm_completion(namer, responses) as completion:
        with pytest.warns(UserWarning, match="turned down a request"):
            result = send(namer, prompt_with_schema(), rendering)

    first, second = completion.call_args_list
    assert result == TOPIC_NAME_RESPONSE
    assert response_format_type(first) == "json_schema"
    assert response_format_type(second) == "json_object"
    assert second.kwargs["messages"] == first.kwargs["messages"]
    assert second.kwargs["temperature"] == first.kwargs["temperature"]
    assert second.kwargs["max_tokens"] == first.kwargs["max_tokens"]


@NAMERS
def test_rejected_schema_is_sent_again_with_nothing_when_json_object_is_unsupported(
    namer_class,
):
    namer = make_namer(namer_class, json_object_detected=False)

    with litellm_completion(namer, [bad_request(), chat_response()]) as completion:
        with pytest.warns(UserWarning, match="turned down a request"):
            send(namer, prompt_with_schema())

    assert "response_format" not in completion.call_args_list[1].kwargs


@NAMERS
def test_rejected_schema_warns_once_and_does_not_stop_later_schemas(namer_class):
    """One schema being turned down says nothing about the next prompt's schema."""
    namer = make_namer(namer_class)
    responses = [bad_request(), chat_response(), bad_request(), chat_response()]

    with litellm_completion(namer, responses) as completion:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            send(namer, prompt_with_schema("first"))
            send(namer, prompt_with_schema("second"))

    assert [response_format_type(request) for request in completion.call_args_list] == [
        "json_schema",
        "json_object",
        "json_schema",
        "json_object",
    ]
    assert len([w for w in caught if "turned down a request" in str(w.message)]) == 1


@NAMERS
def test_rejected_schema_raises_when_use_json_schema_is_true(namer_class):
    namer = make_namer(namer_class, use_json_schema=True)

    with litellm_completion(namer, [bad_request(), chat_response()]) as completion:
        with pytest.raises(LiteLLMBadRequestError):
            send(namer, prompt_with_schema())

    assert completion.call_count == 1


@NAMERS
def test_rejected_request_without_a_schema_is_not_sent_again(namer_class):
    namer = make_namer(namer_class)

    with litellm_completion(namer, [bad_request(), chat_response()]) as completion:
        with pytest.raises(LiteLLMBadRequestError):
            send(namer, make_prompt())

    assert completion.call_count == 1


@NAMERS
def test_error_that_is_not_a_rejection_is_not_sent_again_without_the_schema(
    namer_class,
):
    """Rate limits and the like are retried as they were, schema included."""
    namer = make_namer(namer_class)
    responses = [make_litellm_error(LiteLLMRateLimitError), chat_response()]

    with litellm_completion(namer, responses) as completion:
        with pytest.raises(LiteLLMRateLimitError):
            send(namer, prompt_with_schema())

    assert completion.call_count == 1


@NAMERS
def test_request_rejected_without_its_schema_too_raises_and_does_not_warn(namer_class):
    """The schema was not the problem, so nothing is said about it."""
    namer = make_namer(namer_class)
    responses = [bad_request("first"), bad_request("second")]

    with litellm_completion(namer, responses) as completion:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(LiteLLMBadRequestError, match="second"):
                send(namer, prompt_with_schema())

    assert completion.call_count == 2


@pytest.mark.filterwarnings("ignore:.*turned down a request:UserWarning")
def test_rejected_schema_does_not_stop_topic_naming():
    namer = make_namer(LiteLLMNamer)

    with litellm_completion(namer, [bad_request(), chat_response()]):
        assert namer.generate_topic_name(prompt_with_schema()) == "Machine Learning"


@pytest.mark.filterwarnings("ignore:.*turned down a request:UserWarning")
def test_rejected_schema_does_not_stop_async_topic_naming():
    namer = make_namer(AsyncLiteLLMNamer)

    with litellm_completion(namer, [bad_request(), chat_response()]):
        names = asyncio.run(namer.generate_topic_names([prompt_with_schema()]))

    assert names == ["Machine Learning"]


def test_rejected_schema_fails_fast_when_use_json_schema_is_true():
    namer = make_namer(LiteLLMNamer, use_json_schema=True)

    with litellm_completion(namer, [bad_request(), chat_response()]) as completion:
        with pytest.raises(FailFastLLMError):
            namer.generate_topic_name(prompt_with_schema())

    assert completion.call_count == 1


# Prompts as the builders make them


def test_topic_name_prompt_is_sent_with_its_schema():
    namer = make_namer(LiteLLMNamer)
    prompt = topic_name_prompt(
        0,
        1,
        ALL_TOPIC_NAMES,
        EXEMPLAR_TEXTS,
        KEYPHRASES,
        None,
        None,
        "document",
        "corpus",
        "summary",
    )

    with litellm_completion(namer, [chat_response()]) as completion:
        name = namer.generate_topic_name(prompt)

    request = completion.call_args
    assert name == "Machine Learning"
    assert request.kwargs["response_format"]["json_schema"]["schema"] == (
        prompt["json_schema"]
    )
    assert list(prompt["json_schema"]["properties"]) == [
        "topic_name",
        "topic_specificity",
    ]


def test_disambiguation_prompt_is_sent_with_the_schema_built_for_its_topics():
    namer = make_namer(AsyncLiteLLMNamer)
    prompt = distinguish_topic_names_prompt(
        np.array([0, 1]),
        1,
        ALL_TOPIC_NAMES,
        EXEMPLAR_TEXTS,
        KEYPHRASES,
        None,
        None,
        "document",
        "corpus",
        "summary",
    )
    response = json.dumps(
        {
            "new_topic_name_mapping": {"1. Topic C": "Cats", "2. Topic D": "Dogs"},
            "topic_specificities": [0.5, 0.5],
        }
    )

    with litellm_completion(namer, [chat_response(response)]) as completion:
        names = asyncio.run(
            namer.generate_topic_cluster_names([prompt], [["Topic C", "Topic D"]])
        )

    sent = completion.call_args.kwargs["response_format"]["json_schema"]["schema"]
    assert names == [["Cats", "Dogs"]]
    assert list(sent["properties"]["new_topic_name_mapping"]["properties"]) == [
        "1. Topic C",
        "2. Topic D",
    ]


# Connectivity checks


@NAMERS
@pytest.mark.parametrize("system_prompt", [None, "You are a helpful assistant."])
def test_default_connectivity_prompt_is_sent_with_its_schema(
    namer_class, system_prompt
):
    namer = make_namer(namer_class)

    with litellm_completion(namer, [chat_response('{"status": "ok"}')]) as completion:
        status = check_connectivity(namer, system_prompt=system_prompt)

    response_format = completion.call_args.kwargs["response_format"]
    assert status["success"] is True
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"] == DEFAULT_CONNECTIVITY_JSON_SCHEMA


@NAMERS
@pytest.mark.parametrize("use_json_schema", [None, True])
def test_connectivity_prompt_from_the_caller_is_sent_without_a_schema(
    namer_class, use_json_schema
):
    """Its response has no known shape, so requiring schemas does not fail it."""
    namer = make_namer(namer_class, use_json_schema=use_json_schema)

    with litellm_completion(namer, [chat_response("hello")]) as completion:
        status = check_connectivity(namer, "Say hello, as JSON.")

    assert status["success"] is True
    assert status["response"] == "hello"
    assert completion.call_args.kwargs["response_format"] == {"type": "json_object"}


def test_connectivity_probe_prompt_copies_the_default_schema():
    prompt = _connectivity_probe_prompt(DEFAULT_CONNECTIVITY_PROMPT)
    prompt["json_schema"]["properties"].clear()

    assert DEFAULT_CONNECTIVITY_JSON_SCHEMA["properties"] == {
        "status": {"type": "string"}
    }
    assert _connectivity_probe_prompt(DEFAULT_CONNECTIVITY_PROMPT) == {
        "combined": DEFAULT_CONNECTIVITY_PROMPT,
        "json_schema": DEFAULT_CONNECTIVITY_JSON_SCHEMA,
    }


def test_connectivity_probe_prompt_uses_the_rendering_asked_for():
    assert _connectivity_probe_prompt("hello") == {
        "combined": "hello",
        "json_schema": None,
    }
    assert _connectivity_probe_prompt("hello", "be brief") == {
        "system": "be brief",
        "user": "hello",
        "json_schema": None,
    }


# The provider factories


@IGNORE_DEPRECATED_FACTORIES
@pytest.mark.parametrize(
    "factory, kwargs",
    AUTODETECTING_FACTORIES,
    ids=factory_ids(AUTODETECTING_FACTORIES),
)
def test_factory_leaves_the_response_format_to_detection(factory, kwargs):
    namer = factory(api_key="dummy", **kwargs)

    assert namer.use_json_object is None
    assert namer.use_json_schema is None


@IGNORE_DEPRECATED_FACTORIES
@pytest.mark.parametrize(
    "factory, kwargs",
    JSON_OBJECT_OFF_FACTORIES,
    ids=factory_ids(JSON_OBJECT_OFF_FACTORIES),
)
def test_factory_without_json_object_sends_a_schema_only_when_asked(factory, kwargs):
    namer = factory(api_key="dummy", **kwargs)

    assert namer.use_json_object is False
    assert namer.use_json_schema is None
    assert namer.supports_json_schema is False
    assert resolved_response_format(namer, prompt_with_schema()) is None

    namer = factory(api_key="dummy", use_json_schema=True, **kwargs)

    assert namer.supports_json_schema is True
    assert resolved_response_format(namer, prompt_with_schema())["type"] == (
        "json_schema"
    )


@IGNORE_DEPRECATED_FACTORIES
@pytest.mark.parametrize(
    "factory, kwargs", ALL_FACTORIES, ids=factory_ids(ALL_FACTORIES)
)
@pytest.mark.parametrize("use_json_schema", [True, False])
def test_factory_passes_use_json_schema_through(factory, kwargs, use_json_schema):
    namer = factory(api_key="dummy", use_json_schema=use_json_schema, **kwargs)

    assert namer.use_json_schema is use_json_schema


@IGNORE_DEPRECATED_FACTORIES
@pytest.mark.parametrize(
    "factory, kwargs",
    AUTODETECTING_FACTORIES[:8],
    ids=factory_ids(AUTODETECTING_FACTORIES[:8]),
)
@pytest.mark.parametrize("use_json_object", [True, False])
def test_factory_that_used_to_force_json_object_takes_it_as_an_option(
    factory, kwargs, use_json_object
):
    """Setting it gets back what the factory sent before prompts carried schemas."""
    namer = factory(api_key="dummy", use_json_object=use_json_object, **kwargs)

    assert namer.use_json_object is use_json_object
    assert namer.supports_json_schema is False
