"""The request bodies of the routes that generate: chat and completion requests (the generation fields every one
shares) and an image model's (OpenAI's image generations, AUTOMATIC1111's txt2img; their shared options are the
pipelines' ``txt2img`` options). Other fields are accepted: clients send many."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .app_base import validation_message
from .errors import bad_request
from .tools import whole

ROLES = ("system", "developer", "user", "assistant", "tool")


class Message(BaseModel):
    """A chat message: its other fields (tool_calls, name, ...) go to the template as they are."""

    model_config = ConfigDict(extra="allow")
    role: str
    content: str | list[dict[str, Any]] | None = None
    reasoning_content: str | None = None


class GenerationRequest(BaseModel):
    """The fields that every generation request shares (the others are accepted: clients send many)."""

    model_config = ConfigDict(extra="allow")
    model: str | None = None
    stream: bool | None = False
    max_tokens: int | None = None
    n_predict: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    repeat_last_n: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    n: int | None = 1
    cache_prompt: bool | None = None
    id_slot: int | None = None  # (llama-server's: the sequence that runs it, of -np; -1: any)
    return_progress: bool | None = False
    timings_per_token: bool | None = False
    sse_ping_interval: float | None = None
    stream_options: dict[str, Any] | None = None
    n_probs: int | None = None
    post_sampling_probs: bool | None = None
    spec_n_max: int | None = Field(None, alias="speculative.n_max")  # (llama-server's: draft tokens per step at most)
    # structured output (``constraints``; vLLM's guided_* fields come as extras)
    grammar: Any = None
    json_schema: Any = None
    response_format: Any = None
    structured_outputs: Any = None

    @model_validator(mode="before")
    @classmethod
    def _read(cls, body: Any) -> Any:
        """The body as it is read: its texts ``whole``, ``repetition_penalty`` (vLLM's and llama-server's alias) by its
        other name."""
        if not isinstance(body, dict):
            return body
        body = whole(body)
        penalty = body.pop("repetition_penalty", None)
        return body if penalty is None or body.get("repeat_penalty") is not None else {**body, "repeat_penalty": penalty}

    def constraint_fields(self) -> dict[str, Any]:
        """The fields that may ask for structured output (``constraints.constraint_of``)."""
        return {**(self.model_extra or {}), "grammar": self.grammar, "json_schema": self.json_schema,
                "response_format": self.response_format, "structured_outputs": self.structured_outputs}


class ChatRequest(GenerationRequest):
    messages: list[Message]
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_completion_tokens: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    reasoning_format: str | None = None
    # llama-server's reasoning budget (``thinking_budget_tokens``: its alias, the web UI's) and runtime control
    reasoning_budget_tokens: int | None = None
    thinking_budget_tokens: int | None = None
    reasoning_budget_message: str | None = None
    reasoning_control: bool | None = None
    continue_final_message: bool | str | None = None  # (true, "content" or "reasoning_content")
    add_generation_prompt: bool | None = None
    tools: list[Any] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    prompt_hints: bool | None = None  # (llama-server's: over ``--prompt-hints``)


class CompletionRequest(GenerationRequest):
    prompt: str | list[int] | list[str]
    logprobs: int | None = None  # (n_probs: llama-server's alias)


class TokenizeRequest(BaseModel):
    content: str
    add_special: bool = False
    with_pieces: bool = False


class DetokenizeRequest(BaseModel):
    tokens: list[int]


def chat_request(body: dict[str, Any]) -> ChatRequest:
    """A converted request (the agents' APIs', the transcriptions') as the chat route's."""
    try:
        return ChatRequest.model_validate(body)
    except ValidationError as e:
        raise bad_request(validation_message(e.errors(), skip=0)) from None


class ImageRequest(BaseModel):
    """The pipelines' ``txt2img`` options that both image APIs take, under its names (None: not given)."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    negative_prompt: str | None = None
    steps: int | None = None
    cfg_scale: float | None = None
    seed: int | None = None
    shift: float | None = None
    uncond_skip_layers: list[int] | None = None
    slg_layers: list[int] | None = None
    slg_scale: float | None = None
    slg_start: float | None = None
    slg_stop: float | None = None
    cfg_reuse: int | None = None


class ImagesRequest(ImageRequest):
    """OpenAI's ``/v1/images/generations`` (``sampler``: an Artlite field)."""

    prompt: str = Field(min_length=1)
    model: str | None = None
    n: int | None = Field(None, ge=1, le=10)  # (OpenAI's range)
    size: str | None = None
    response_format: str | None = None
    output_format: str | None = None
    stream: bool | None = None
    sampler: str | None = None


class Txt2ImgRequest(ImageRequest):
    """AUTOMATIC1111's ``/sdapi/v1/txt2img``."""

    prompt: str = ""
    width: int | None = None
    height: int | None = None
    batch_size: int = Field(1, ge=1, le=100)
    n_iter: int = Field(1, ge=1, le=100)
    sampler_name: str | None = None
    sampler_index: str | None = None  # (A1111's old name of sampler_name)
    scheduler: str | None = None
    override_settings: dict[str, Any] | None = None
    enable_hr: bool | None = None
    restore_faces: bool | None = None
    tiling: bool | None = None
    subseed_strength: float | None = None
    script_name: str | None = None
