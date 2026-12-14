"""A prompt carries the JSON schema of the response it asks for."""

import json

import jinja2
import numpy as np
import pytest

from toponymy.llm_wrappers import llm_output_to_result
from toponymy.prompt_construction import (
    PROMPT_RENDERINGS,
    distinguish_topic_names_prompt,
    render_prompt,
    topic_name_prompt,
    topic_summary_prompt,
)
from toponymy.templates import (
    MULTILINGUAL_EN_FR_PROMPT_TEMPLATES,
    PROMPT_TEMPLATES,
    SUMMARY_PROMPT_TEMPLATES,
)

jsonschema = pytest.importorskip("jsonschema")

TEMPLATE_SETS = pytest.mark.parametrize(
    "template_set",
    [PROMPT_TEMPLATES, MULTILINGUAL_EN_FR_PROMPT_TEMPLATES, SUMMARY_PROMPT_TEMPLATES],
    ids=["default", "multilingual", "summary"],
)

OLD_NAMES = ["Machine learning", "Machine learning", "Cats, dogs & other pets (misc.)"]

ALL_TOPIC_NAMES = [["Topic A", "Topic B"], ["Topic C", "Topic D"]]
EXEMPLAR_TEXTS = [["Example text for Topic A"], ["Example text for Topic B"]]
KEYPHRASES = [["keyphrase1", "keyphrase2"], ["keyphrase3", "keyphrase4"]]


def example_response(json_schema, name="response"):
    """A response a schema allows, with properties in the order it declares them."""
    if json_schema["type"] == "object":
        return {
            key: example_response(value, key)
            for key, value in json_schema["properties"].items()
        }
    if json_schema["type"] == "array":
        return [example_response(json_schema["items"], name)]
    if json_schema["type"] == "number":
        return 0.5
    return f"<{name}>"


def object_schemas(json_schema):
    """Every object schema in a schema, itself included."""
    if json_schema["type"] == "object":
        yield json_schema
        for value in json_schema["properties"].values():
            yield from object_schemas(value)
    elif json_schema["type"] == "array":
        yield from object_schemas(json_schema["items"])


def renderings_only_template_set(**extra):
    template_set = {
        rendering: jinja2.Template(rendering + ": {{ topics }}")
        for rendering in PROMPT_RENDERINGS
    }
    template_set.update(extra)
    return template_set


def simple_topic_name_prompt(**kwargs):
    return topic_name_prompt(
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
        **kwargs,
    )


def simple_distinguish_topic_names_prompt(**kwargs):
    return distinguish_topic_names_prompt(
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
        **kwargs,
    )


def simple_topic_summary_prompt(**kwargs):
    return topic_summary_prompt(
        0,
        1,
        ALL_TOPIC_NAMES,
        [["Summary A", "Summary B"], ["Summary C", "Summary D"]],
        [["Explanation A", "Explanation B"], ["Explanation C", "Explanation D"]],
        EXEMPLAR_TEXTS,
        KEYPHRASES,
        None,
        None,
        "document",
        "corpus",
        "summary",
        **kwargs,
    )


@TEMPLATE_SETS
def test_topic_name_schema_response_is_parsed(template_set):
    """
    A response following a layer's schema, written in the order the schema declares
    its properties, is what the layer's regex and extractor already parse.
    """
    layer = template_set["layer"]
    response = example_response(layer["json_schema"])
    jsonschema.validate(response, layer["json_schema"])

    parsed = llm_output_to_result(
        json.dumps(response, ensure_ascii=False), layer["get_topic_name_regex"]
    )

    assert parsed == response
    assert layer["extract_topic_name"](parsed)


@TEMPLATE_SETS
def test_topic_cluster_names_schema_response_is_parsed(template_set):
    """
    A response following a disambiguation schema is what the regex and extractor
    already parse, giving one new name for each old name, in order.
    """
    disambiguate = template_set["disambiguate_topics"]
    json_schema = disambiguate["json_schema"]({"topics": OLD_NAMES})
    response = example_response(json_schema)
    jsonschema.validate(response, json_schema)
    raw_response = json.dumps(response, ensure_ascii=False)

    parsed = llm_output_to_result(raw_response, disambiguate["get_topic_names_regex"])
    new_names = disambiguate["extract_topic_names"](parsed, OLD_NAMES, raw_response)

    assert parsed == response
    assert new_names == list(response["new_topic_name_mapping"].values())
    assert len(set(new_names)) == len(OLD_NAMES)


@TEMPLATE_SETS
def test_topic_cluster_names_schema_keys_are_the_numbered_old_names(template_set):
    """Topics sharing a name still get a key each, because the keys are numbered."""
    json_schema = template_set["disambiguate_topics"]["json_schema"](
        {"topics": OLD_NAMES}
    )

    assert list(json_schema["properties"]["new_topic_name_mapping"]["properties"]) == [
        "1. Machine learning",
        "2. Machine learning",
        "3. Cats, dogs & other pets (misc.)",
    ]


@TEMPLATE_SETS
def test_schemas_require_every_property_and_allow_no_others(template_set):
    """The shape a provider needs in order to enforce a schema."""
    json_schemas = [
        template_set["layer"]["json_schema"],
        template_set["disambiguate_topics"]["json_schema"]({"topics": OLD_NAMES}),
    ]

    for json_schema in json_schemas:
        jsonschema.validators.validator_for(json_schema).check_schema(json_schema)
        for object_schema in object_schemas(json_schema):
            assert object_schema["required"] == list(object_schema["properties"])
            assert object_schema["additionalProperties"] is False


def test_render_prompt_copies_a_schema_given_as_a_dictionary():
    json_schema = PROMPT_TEMPLATES["layer"]["json_schema"]
    template_set = renderings_only_template_set(json_schema=json_schema)

    prompt = render_prompt(template_set, {"topics": OLD_NAMES})
    prompt["json_schema"]["properties"].clear()

    assert template_set["json_schema"] is json_schema
    assert json_schema["properties"]
    assert render_prompt(template_set, {"topics": OLD_NAMES})["json_schema"] == (
        json_schema
    )


def test_render_prompt_builds_a_schema_given_as_a_callable():
    render_params = {"topics": OLD_NAMES}
    seen = []

    def build_json_schema(params):
        seen.append(params)
        return {"type": "array", "maxItems": len(params["topics"])}

    prompt = render_prompt(
        renderings_only_template_set(json_schema=build_json_schema), render_params
    )

    assert seen == [render_params]
    assert prompt["json_schema"] == {"type": "array", "maxItems": 3}


def test_render_prompt_without_a_schema_carries_only_renderings():
    """Template sets written before schemas existed keep working unchanged."""
    prompt = render_prompt(renderings_only_template_set(), {"topics": OLD_NAMES})

    assert set(prompt) == set(PROMPT_RENDERINGS)


def test_render_prompt_leaves_renderings_unchanged_by_a_schema():
    render_params = {"topics": OLD_NAMES}
    with_schema = render_prompt(
        renderings_only_template_set(json_schema={"type": "object"}), render_params
    )
    without_schema = render_prompt(renderings_only_template_set(), render_params)

    assert set(with_schema) == set(PROMPT_RENDERINGS) | {"json_schema"}
    for rendering in PROMPT_RENDERINGS:
        assert with_schema[rendering] == without_schema[rendering]


def test_render_prompt_rejects_an_invalid_schema():
    template_set = renderings_only_template_set(json_schema={"type": "objekt"})

    with pytest.raises(ValueError, match="not a valid JSON schema"):
        render_prompt(template_set, {"topics": OLD_NAMES})


@pytest.mark.parametrize(
    "json_schema",
    ['{"type": "object"}', lambda render_params: ["type", "object"]],
    ids=["string", "callable_returning_list"],
)
def test_render_prompt_rejects_a_schema_that_is_not_a_dictionary(json_schema):
    template_set = renderings_only_template_set(json_schema=json_schema)

    with pytest.raises(TypeError, match="json_schema as a dictionary"):
        render_prompt(template_set, {"topics": OLD_NAMES})


@pytest.mark.parametrize(
    "make_prompt, prompt_template, template_set",
    [
        (simple_topic_name_prompt, None, PROMPT_TEMPLATES),
        (
            simple_topic_name_prompt,
            MULTILINGUAL_EN_FR_PROMPT_TEMPLATES,
            MULTILINGUAL_EN_FR_PROMPT_TEMPLATES,
        ),
        (simple_topic_summary_prompt, None, SUMMARY_PROMPT_TEMPLATES),
    ],
    ids=["topic_name", "topic_name_custom_template", "topic_summary"],
)
def test_naming_prompt_carries_the_schema_of_its_template_set(
    make_prompt, prompt_template, template_set
):
    prompt = make_prompt(prompt_template=prompt_template)

    assert prompt["json_schema"] == template_set["layer"]["json_schema"]


@TEMPLATE_SETS
def test_distinguish_prompt_schema_keys_are_the_topics_the_prompt_lists(template_set):
    prompt = simple_distinguish_topic_names_prompt(prompt_template=template_set)

    keys = list(
        prompt["json_schema"]["properties"]["new_topic_name_mapping"]["properties"]
    )

    assert keys == ["1. Topic C", "2. Topic D"]
    for key in keys:
        assert f'"{key}":' in prompt["user"]
        assert f'"{key}":' in prompt["combined"]
