"""Regression tests for GPT-5.6 rejecting `reasoning_effort` alongside tools.

On /v1/chat/completions, GPT-5.6 returns a hard 400 when function tools and a
non-"none" `reasoning_effort` are sent together:

    Function tools with reasoning_effort are not supported for gpt-5.6 in
    /v1/chat/completions. To use function tools, use /v1/responses or set
    reasoning_effort to 'none'.

The completions path drops the parameter instead of failing the call. The
Responses API accepts `reasoning: {"effort": ...}` with tools and is untouched.
"""

import pytest

from crewai.llms.providers.openai.completion import OpenAICompletion


MESSAGES = [{"role": "user", "content": "hi"}]

# Pre-converted OpenAI tool schema — passed through by
# _convert_tools_for_interference, keeping these tests focused on param handling.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def build(model: str, **kwargs) -> OpenAICompletion:
    return OpenAICompletion(model=model, api_key="sk-test", **kwargs)


class TestGpt56ToolsReasoningEffort:
    def test_drops_reasoning_effort_when_tools_present(self):
        """The exact reported failure: gpt-5.6 + tools + reasoning_effort."""
        llm = build("gpt-5.6", reasoning_effort="high")

        params = llm._prepare_completion_params(MESSAGES, tools=TOOLS)

        assert "reasoning_effort" not in params
        # Tools must survive — they are the reason the call exists.
        assert params["tools"]
        assert params["tool_choice"] == "auto"

    def test_drops_reasoning_effort_supplied_via_additional_params(self):
        """additional_params bypasses the typed field, so it must be checked too."""
        llm = build("gpt-5.6", additional_params={"reasoning_effort": "medium"})

        params = llm._prepare_completion_params(MESSAGES, tools=TOOLS)

        assert "reasoning_effort" not in params

    def test_keeps_reasoning_effort_without_tools(self):
        """Without tools the combination is legal, so nothing should change."""
        llm = build("gpt-5.6", additional_params={"reasoning_effort": "high"})

        params = llm._prepare_completion_params(MESSAGES, tools=None)

        assert params["reasoning_effort"] == "high"

    def test_keeps_explicit_none_effort_with_tools(self):
        """OpenAI explicitly allows reasoning_effort='none' with tools."""
        llm = build("gpt-5.6", additional_params={"reasoning_effort": "none"})

        params = llm._prepare_completion_params(MESSAGES, tools=TOOLS)

        assert params["reasoning_effort"] == "none"

    @pytest.mark.parametrize(
        "model",
        ["gpt-5.6", "openai/gpt-5.6", "gpt-5.6-sol", "GPT-5.6-Terra"],
    )
    def test_matches_prefixed_and_suffixed_variants(self, model: str):
        """Provider prefixes and named variants are all gpt-5.6 under the hood."""
        llm = build(model, additional_params={"reasoning_effort": "high"})

        params = llm._prepare_completion_params(MESSAGES, tools=TOOLS)

        assert "reasoning_effort" not in params

    @pytest.mark.parametrize("model", ["o1", "o3-mini", "gpt-5.5", "gpt-5.4"])
    def test_unaffected_models_keep_reasoning_effort_with_tools(self, model: str):
        """Only the incompatible families are constrained; others are untouched."""
        llm = build(model, additional_params={"reasoning_effort": "high"})

        params = llm._prepare_completion_params(MESSAGES, tools=TOOLS)

        assert params["reasoning_effort"] == "high"

    def test_responses_api_keeps_effort_with_tools(self):
        """The Responses API has no such restriction — it takes reasoning.effort."""
        llm = build("gpt-5.6", api="responses", reasoning_effort="high")

        params = llm._prepare_responses_params(MESSAGES, tools=TOOLS)

        assert params["reasoning"] == {"effort": "high"}

    def test_helper_flags_only_incompatible_families(self):
        assert OpenAICompletion._supports_reasoning_effort_with_tools("gpt-5.5")
        assert OpenAICompletion._supports_reasoning_effort_with_tools("o1")
        assert not OpenAICompletion._supports_reasoning_effort_with_tools("gpt-5.6")
