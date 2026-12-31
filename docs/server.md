# artlite-server

Serves GGUF models as llama.cpp's `llama-server` does: an OpenAI-compatible API with llama-server's own routes and
fields, so that clients written for either work unchanged, and a web chat at `/`. With `-m` it serves that model;
without, every model of the models directory, loaded when the web chat's model picker or a request asks for it
([router mode](#several-models-router-mode)). With `-m` an image model's directory, it generates [images](#images)
instead.

```bash
artlite-server -m ggml-org/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_0.gguf -rea on    # then open http://127.0.0.1:8080
artlite-server                                                                      # the models directory's models
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/server-dark.png">
  <img alt="The web chat on Gemma 4 E4B: a question, its collapsed reasoning, the answer and its speed" src="images/server.png" width="640">
</picture>

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Factorize x^2 + x - 6"}]}'
```

## API

| route | |
|---|---|
| `/v1/chat/completions` | chat, streamed or not, with `reasoning_content`, tool calls, `timings`, `prompt_progress`, `usage` |
| `/v1/chat/completions/control` | ends a running completion's thought (`{"id": ..., "action": "reasoning_end"}`, the completion asked with `reasoning_control: true`), as llama-server's |
| `/v1/chat/completions/input_tokens` | the prompt tokens of a chat request (`input_tokens`), which is not answered, as llama-server's |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic's Messages API ([agents](#agents)) |
| `/v1/responses`, `/v1/responses/input_tokens` | OpenAI's Responses API ([agents](#agents)) |
| `/v1/completions`, `/completion` | raw prompts (OpenAI's and llama-server's shapes) |
| `/v1/models`, `/props`, `/health`, `/slots` | the model, the server's settings, its state |
| `/tokenize`, `/detokenize`, `/apply-template` | the model's tokenizer and chat template |
| `/v1/embeddings`, `/embeddings`, `/embedding` | embeddings (with `--embedding`: [below](#embeddings-and-rerank)) |
| `/v1/rerank`, `/rerank`, `/v1/reranking`, `/reranking` | a reranker's scores of documents (with `--rerank`) |
| `/classify` | a classifier's label probabilities (vLLM's shape; with `--rerank`) |
| `/v1/systemone` | a decision model's answers to questions about a state ([below](#decisions)) |
| `/v1/audio/transcriptions`, `/audio/transcriptions` | a transcription of an audio file (LFM3-Audio, MOSS-Transcribe-Diarize: [below](#speech)) |
| `/v1/realtime` | live transcription (`?intent=transcription`) and voice conversations over a websocket (OpenAI's realtime API, as llama-server: [below](#speech)) |
| `/tts`, `/v1/audio/speech`, `/audio/speech` | text to speech (llama-server's and OpenAI's; LFM3-Audio: [below](#speech)) |
| `/v1/images/generations`, `/sdapi/v1/txt2img` | image generation (OpenAI's and AUTOMATIC1111's; an image model's server: [below](#images)) |

Sampling has the repetition, presence and frequency penalties, the temperature, top-k, top-p and min-p. The other
sampler fields (DRY, XTC, typical-p, mirostat, ...) are accepted and ignored, and logged when not neutral: the web UI's
settings for them have no effect. Log-probabilities come as llama-server's: chat's `logprobs: true` with
`top_logprobs` (default 20) and `/v1/completions`' `logprobs: N` give each generated token's (`logprobs.content`:
`id`, `token`, `bytes`, `logprob` and the `top_logprobs`), `/completion`'s `n_probs` gives them as
`completion_probabilities`, and `post_sampling_probs` the probabilities the sampler drew from instead (`prob`,
`top_probs`). A request's `speculative.n_max` (llama-server's field) caps the draft tokens per step of its
generation, up to `--spec-draft-n-max` (0: steps of one token; a drafter still follows the tokens, so the next request
drafts as before); `/props` and `/slots` report the cap in `params`.
Images (a model with `--mmproj`: [Qwen3.5 / 3.6 / 3.8, Qwen4](models/qwen35.md#images-qwen35--36--38-qwen4),
[MiniCPM-V 4.7](models/qwen35.md#images-minicpm-v-47), [LFM3-VL-2B](models/lfm3.md#lfm3-vl-2b-images), [Inkling
2](models/inkling2.md#images)) come as a chat message's `image_url` parts, as llama-server takes them: a data URI,
base64 alone, or an http(s) URL, which the server reads (10 MB and 10 seconds at most, from public addresses; with
`--media-allow-private-urls` from this machine and its network too); the web UI attaches them; the decision models d3
and d1 take data URIs alone ([below](#decisions)); audio (LFM3-Audio, LFM3-Omni: [below](#speech)) as `input_audio`
parts or `audio_url` data URIs; videos ([LFM3-VL-2B, LFM3-Omni-2B](models/lfm3.md#videos), [Qwen3.5 / 3.6 / 3.8,
Qwen4](models/qwen35.md#videos-qwen35--36--38-qwen4); FFmpeg's `ffmpeg` and `ffprobe` on the server's PATH) as `input_video` or `video_url` parts (`{"data": ...}` or `{"url": ...}`:
a data URL or base64), as llama-server takes them (`/props`' `modalities.video`); and a chat's `modalities` with
`"audio"` gets a spoken reply. A model without an image encoder answers 400 to an image in the last user message; an
image before it, or in a tool's result, becomes a line of text that tells the model so, and the conversation goes on.

Thought budgets work as in llama-server. A chat request's `reasoning_budget_tokens` caps the tokens of its thought; the
web UI's `thinking_budget_tokens`, an Anthropic request's `thinking.budget_tokens` or the request's effort (below) can
set it instead, and `--reasoning-budget` sets the default. When the budget runs out, the server writes
`reasoning_budget_message` (default `--reasoning-budget-message`) and the end of the thought, as the chat template
writes it, for the model, and the answer follows. Qwen's end is `\n</think>\n\n`, so the next request, which renders the
thought again, continues the cache. A budget of 0 ends the thought at once; where the template renders an empty thought
as its prompt without a thought, the server uses that prompt. With `reasoning_control: true`, the control route ends the
thought on demand (the web UI's button). A request's effort (chat's `reasoning_effort`, Responses' `reasoning.effort`,
Anthropic's `output_config.effort`) sets the budget when the chat template renders no effort levels itself (Qwen3.5 /
3.6, Gemma 4, LFM3, MiniCPM5; Qwen3.8, Qwen4, Spark-X, Inkling 2 and gpt-oss render their own): `none` disables the
thought, `minimal` gives 0 tokens, `low` 1024, `medium` 4096, and `high` and above the server's budget. Inkling 2 writes
a short thought even at effort `none` (its template's budget is 0), and gpt-oss always thinks (`none` and `minimal` are
its `low`, more than `high` is `high`). `continue_final_message` (`true`, `"content"` or
`"reasoning_content"`) continues the last message, an assistant's, from where its content (or its thought) ends, as the
chat template renders it (the web UI's Continue), and the answer is the new text; a conversation that ends with an
assistant's message is continued the same way (`--prefill-assistant`, on by default: Anthropic's prefill). Not provided:
infill, `/metrics`, LoRA, model downloads; their routes answer 501.

Tool calls (OpenAI's function calling): a request's `tools` go to the model's chat template, and the calls the model
writes come back as `message.tool_calls` (streamed: `delta.tool_calls`, a call's id and name first, then its
arguments) with `finish_reason: tool_calls`; the results go back as `role: tool` messages. Qwen3.5 / 3.6 / 3.8, Qwen4,
MiniCPM-V 4.7, Occamy and LFM3 (Qwen's XML calls), Qwen3 (Hermes's JSON calls), Gemma 4, Spark-X and Flint (GLM-4.5's
calls), Llama 3.1 / 3.2, MiniCPM5 (its `<function name="...">` calls), Inkling 2 (a call is a block of its turn:
[inkling2](models/inkling2.md#thinking-and-tools)) and gpt-oss (a call is a message to `functions.NAME`:
[gpt-oss](models/gpt-oss.md#thinking-and-tools)) have them; a template without tools (Llama 3.2 1B Q3_K_L's file) or
with calls of another form ignores them. `tool_choice` takes `auto`, `none` (the tools stay in the prompt; a call's
opener of one token, Qwen's, Gemma's, GLM-4.5's, MiniCPM5's, is never sampled, Inkling's turn holds thought and text
blocks alone, and a call Llama 3 writes stays text), `required`, a named function (the answer begins with the call,
after the model's thought; a named function's call is the only one) and `allowed_tools` (the calls are of its tools,
the prompt keeps them all), and `parallel_tool_calls: false` ends the answer after its first call: the default where the
chat template takes no message of several calls (Llama 3.1 / 3.2), as llama-server's. With `none` and `allowed_tools`
the last message also ends with a sentence that tells the model which tools it cannot call: a model
that is not told often invents their results (`--prompt-hints off`, or a request's `"prompt_hints": false`: no
sentence). An answer that `max_tokens` cuts inside a call ends with `finish_reason: length` and without that call. A
tool with `"defer_loading": true` stays out of the prompt until a tool's result has a part `{"type": "tool_reference",
"name": ...}` of its name (llama-server's tool search): then it is in the prompt's list of tools, and the prompt is
processed anew once. A grammar in the template's own call syntax holds the calls to the tools: a call's name is one of
the functions' (with `required` where no function fits, the model calls the closest one instead of inventing a name),
its arguments follow the function's `parameters` (types, enums, required and nested properties; an object that lists
its properties takes no others unless `additionalProperties` says so), so every call parses; the text around the calls
stays free, and with a `response_format` beside the tools the answer is a call or that JSON. A tool with `strict:
true` is held exactly: a keyword its call syntax cannot hold (`format`, `uniqueItems`, ...) is a 400 that names it;
without, such a keyword, a `pattern` with a look-around or a reference to nothing is not enforced. OpenAI's custom
tools take text in a grammar's form: [Custom tools](#custom-tools). The thoughts' and the calls' markers (`<think>`,
`</think>`, `<tool_call>`, Gemma 4's `<|channel>`, `<|tool_call>`, `<|"|>`, MiniCPM5's `<function`, `<param` and their
closing tags, Inkling's blocks, the headers of gpt-oss's messages) count only where the model writes them as their
tokens, as in llama.cpp's parsers: a thought or an answer that quotes them keeps them as text, and neither ends the
thought nor opens a call. Qwen4's messages and tools are text, as its encoder writes data: a control token's text in
them reaches the model as text, never as the token.

## Structured output

Every route that generates holds its answer to a JSON schema, a grammar, a regular expression or a list of texts
when the request asks for one: as the model writes, only the tokens that keep the answer valid can come
([llguidance](https://github.com/guidance-ai/llguidance) masks the others), so the answer parses; the schema does not
go into the prompt. A model that thinks first thinks freely, and the constraint holds the answer after the thought
(Inkling 2: its thought blocks, then the answer in a text block; gpt-oss: its analysis messages, then the answer as the
final one; as llama-server holds them).
The content is the answer alone (a JSON one loads with `json.loads`): a JSON schema or object, a grammar, a regex or
choices put the thought in `reasoning_content` even where `reasoning_format` (or `--reasoning-format`) `none` leaves
it in the content otherwise (llama-server leaves Gemma 4's there, before the JSON; vLLM and Ollama always split it
off).

| field | API |
|---|---|
| `response_format`: `{"type": "json_schema", "json_schema": {"name", "schema", "strict"}}` (or `"schema"` beside `"type"`), `{"type": "json_object"}` (any JSON object, or its `"schema"`) | OpenAI's chat completions, llama-server's |
| `json_schema` (`{}`: any JSON object), `grammar` (GBNF, or Lark when it starts with `%llguidance`) | llama-server's chat and completions |
| `structured_outputs` (one of `json`, `regex`, `choice`, `grammar`, `json_object`, `structural_tag`, with `whitespace_pattern`, `disable_any_whitespace`, `disable_additional_properties`), `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`, `response_format` `structural_tag` | vLLM's |
| `text.format` (`json_schema`, `json_object`) | OpenAI's Responses API |
| `output_config.format` (`json_schema`; its deprecated spelling `output_format`) | Anthropic's Messages API |

`--grammar`, `--grammar-file`, `-j` / `--json-schema` and `-jf` / `--json-schema-file` constrain every answer whose
request sets no constraint itself, as llama-server's options do ([artlite-cli](cli.md#text) takes them too). When a
request has tools, a JSON schema constrains only an answer that is not a call, and a grammar does not apply (the server
logs this once). The
openai SDK's `chat.completions.parse` and `responses.parse` and the anthropic SDK's `messages.parse` work with their
pydantic models.

A JSON answer:

- its keys come in the schema's order; an object that lists its `properties` takes no others unless its
  `additionalProperties` says so (llama.cpp's rule; an object that `allOf` or another subschema extends stays open);
- up to 8 blanks before the value, between its tokens a space or a newline and indentation (llama.cpp's), none after
  it, no Markdown fence; a run of digits outside strings is 16 digits at most;
- a schema is held exactly when strict (OpenAI's `json_schema` with `"strict": true`, Anthropic's always): a
  keyword llguidance does not implement is a 400 that names it; otherwise that keyword, or a `pattern` that it cannot
  read, is logged once and not enforced;
- a schema has 2 MiB, 5000 properties, 1000 `enum` and `const` values and 256 levels at most.

Once the answer is complete, only the end of the turn can come (`finish_reason: stop`); `max_tokens` can still cut it
(`length`). Two constraints in one request are a 400 ("Cannot use both json_schema and grammar"), as are a grammar or
schema that does not compile (llguidance's message, after the field's name; on `/v1/messages` in Anthropic's error
shape) and tools beside a grammar, a regex or choices (a JSON schema can go with them). `logprobs` are the model's
before the mask (a token the grammar forbids can be among the top ones), `post_sampling_probs` the sampler's after it.
Should the model's text and the grammar part ways (a forced call out of step), the answer goes on unconstrained, with a
log line.

Holding an answer costs little: the next mask is computed while the NPU runs a step (a step takes 0-2% longer), and
the tokens the grammar forces (a JSON answer's keys and punctuation) go into the step as draft tokens it keeps, so
MiniCPM-V 4.7 writes a 400-token JSON list in 360 steps instead of 399. Drafters (MTP, DSpark, the prompt's draft
tokens) guess within the grammar; a greedy generation with them writes the same text as without.

### Custom tools

OpenAI's custom tools take text instead of JSON arguments: `{"type": "custom", "custom": {"name", "description",
"format"}}` in chat completions, `{"type": "custom", "name", "description", "format"}` in the Responses API, the
format `{"type": "text"}` (any text, the default) or a grammar, `{"type": "grammar", "grammar": {"syntax": "lark" or
"regex", "definition"}}` (Responses: `"syntax"` and `"definition"` in the format); `tool_choice`
`{"type": "custom", "custom": {"name"}}` (Responses: `{"type": "custom", "name"}`) calls one. The template sees a
function of one string parameter `input`, and the grammar holds the call's input (OpenAI's Lark is llguidance's); a
call comes back as `{"type": "custom", "custom": {"name", "input"}}` (streamed: `delta.tool_calls[].custom.input`),
in the Responses API as a `custom_tool_call` item (`response.custom_tool_call_input.delta` and `.done`), and goes back
in the history the same way, its result as a tool message (Responses: a `custom_tool_call_output` item). A regex
matches the whole input (`^` and `$` around it change nothing). llguidance's lexemes are greedy, so a Lark grammar
with a lexeme (a terminal, a literal, a regex in a rule) that can go on, after a complete match, with the text that
closes the template's call, or whose lexemes after the input spell part of that text, would never let the call end: a
catch-all such as `/[\s\S]+/` (Codex's code tool), a terminal of several lines before Qwen's `</parameter>`, a line's
`/(.+)/` that may end the input before Gemma 4's and Spark-X's closing tags, a `"</"` that may follow it before
Spark-X's, one that can both begin with `<![CDATA[` and go on with `]]>` (a catch-all does) before MiniCPM5's (Codex's
`apply_patch` is held in all of them). There, in a grammar the server cannot analyse (llguidance's `&`, `%regex` or
inline grammars, a lexeme that may match nothing beside `%ignore`), and in Llama 3's calls (JSON, whose strings hold a
regex but not a grammar), the input is any text, with a log line.

### Options and their probabilities

A chat request whose `response_format` (or `json_schema`) is a few options, with `logprobs: true`, gets each option's
probability instead of a generation, on any chat model: an `enum`, a `oneOf` / `anyOf` of `const` values, a
`{"type": "boolean"}`, or an object of one required property of those (2 to 64 options). `message.content` is the
most likely option as JSON in the schema's shape, and `logprobs.content[0].top_logprobs` has one entry per option
(`token`: a string option as it is, another as JSON; `logprob`: the log of its probability; the probabilities sum
to 1), as Halogen's
decisions read them. An option's probability is that of its text as the model's next tokens, then the end of the turn:
the prompt runs, then a decode step from a checkpoint for each token several options share (the opening quote, a
common first word); nothing is generated. A model whose template opens a thought, or that writes a thought anyway
(Inkling 2, at any effort), and a request with tools generate text like any other request.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user",
  "content": "Classify the sentiment: the worst purchase I ever made."}], "logprobs": true, "response_format":
  {"type": "json_schema", "json_schema": {"name": "s", "schema": {"enum": ["positive", "negative", "neutral"]}}}}'
```

## Chat template

A chat's messages go through the model file's chat template (`tokenizer.chat_template`), rendered as transformers and
llama.cpp render it. `--chat-template-file FILE` (or `--chat-template` with the template's text) replaces it, as
llama-server's options do: to change a tool-call syntax, a thinking switch or a broken upstream template without
rewriting the GGUF file, and, as a preset's key (`chat-template-file = ...`), to give several models one template.
It gets the variables the file's template gets (`enable_thinking`, `preserve_thinking`, `bos_token`, ...), and the
server reads from it what it reads from the file's (the tool-call syntax, whether it takes a message as text parts
and a system message after the first); `/props` and `/apply-template` show it. A template that does not render a user
message fails at load. Where a template opens or closes the thought against `enable_thinking` (inline switches in a
message such as `<|think_off|>` or `<|think_low|>`), the prompt decides, as llama.cpp's parser reads it: the thought's
split, the model's thinking or plain sampling defaults and a forced call's place follow it.

A request's `chat_template_kwargs` and the server's `--chat-template-kwargs` are the template's variables, as in
llama-server (the request's over the server's). A request's `reasoning_effort` (and a Responses request's
`reasoning.effort`) sets the template's `reasoning_effort` and turns the thought on, `none` off; Spark-X's levels
take the template's two (`minimal` and `low` its `low`, `medium` .. `xhigh` its `high`); a level that the template
refuses (Qwen3.8's takes `xhigh`, `medium` and `low`; clients send `high` or `minimal`) gives way to
`--reasoning-effort`, else the template's own default, with a log line. A level given in `chat_template_kwargs` or
by `--reasoning-effort` is the template's to take: a refused one fails the request, or the server's start.

The text of a control token (`<|im_end|>`) in a message or a tool's result is the token, as in llama-server, so a file
about chat templates that an agent reads can end its turn for the model; with `--no-chat-input-special` it stays text
(Qwen4's always does).

## Agents

Coding agents and other clients that call tools use the API they speak: chat completions (opencode, Open WebUI, the
web chat), Anthropic's Messages API at `/v1/messages` (Claude Code, the Anthropic SDKs) or OpenAI's Responses API at
`/v1/responses` (Codex CLI, the OpenAI Agents SDK). All three run as the same chat request: tool calls, thoughts and
the prompt cache work alike.

```bash
artlite-server -m lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q4_K_M.gguf -rea on -c 131072
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=none CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 \
    claude --model qwen3.6-35b-a3b          # Claude Code
codex -m qwen3.6-35b-a3b -c model_context_window=131072 -c model_provider=artlite \
    -c 'model_providers.artlite={name="artlite", base_url="http://127.0.0.1:8080/v1", wire_api="responses"}'
```

Give both clients the model's name and the server's context (`-c`): they summarize a conversation that nears the end of
its context, and assume one of 1M tokens (Claude Code) or 272K (Codex) for a model that they do not know. Claude Code
reads the variable only for a name that is not Claude's, and summarizes 33K tokens before the end, so that a server for
it needs `-c 65536` at least; Codex does at 90%. In router mode add `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1`; without it a
subagent that asks for Sonnet names Anthropic's model, which the server does not have. Codex needs a name that it does
not recognize (a server started with `-m` answers to any): for OpenAI's models it sends a built-in JavaScript tool
instead of functions, which the server refuses; and a `model_provider`, as above: with `openai_base_url` alone it asks
for a summary on a route of OpenAI's own. opencode takes the server as a provider in `~/.config/opencode/opencode.json`,
without a timeout (its default ends a request after 5 minutes, and a turn that thinks can take longer), and with a title
model that does not think: opencode asks its `small_model` for each session's title before the first turn, and a
thinking model spends 0.5-2K tokens on a title of 50 characters (Qwen3.5-9B: 235 s of a 249 s question):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "artlite": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Artlite",
      "options": {"baseURL": "http://127.0.0.1:8080/v1", "timeout": false},
      "models": {
        "qwen3.6-35b-a3b": {"name": "Qwen3.6 35B-A3B", "tool_call": true, "reasoning": true,
                            "limit": {"context": 131072, "output": 32768}},
        "title": {"id": "qwen3.6-35b-a3b", "name": "Titles", "tool_call": false, "reasoning": false,
                  "options": {"chat_template_kwargs": {"enable_thinking": false}}}
      }
    }
  },
  "model": "artlite/qwen3.6-35b-a3b",
  "small_model": "artlite/title"
}
```

A model's `options` go into its requests as they are: `"reasoningEffort": "low"` sends `reasoning_effort`, and
`"reasoning_budget_tokens": 4096` a thought's budget.

- Messages API: `system`, the blocks `text`, `image` (base64), `document` and `search_result` (their text; a PDF is a
  line that says it cannot be read), `thinking`, `tool_use` and `tool_result` (one with `is_error` tells the model
  that the tool failed), other blocks left out, `tools`, `tool_choice`, tools' `strict` and `defer_loading` (Claude
  Code's tool search: the tools of its MCP servers come into the prompt as the model finds them),
  `output_config.format` ([Structured output](#structured-output)), `stop_sequences`, and Anthropic's event stream.
  `thinking` turns the model's thought on (`enabled`, `adaptive`) or off (`disabled`); without it `-rea` decides, and
  a structured answer has none. `enabled`'s `budget_tokens` (10000 where it names none, as llama-server's) is the
  thought's [budget](#api), `output_config.effort` the template's `reasoning_effort` or the budget of its level
  ([API](#api)), and a conversation that ends with an assistant's message continues it (its prefill). Claude Code
  sends `thinking: {type: adaptive}` and its effort (`--effort low|medium|high|xhigh|max`, `CLAUDE_CODE_EFFORT_LEVEL`
  or the setting `effortLevel`; `high` by default), and no `budget_tokens` for a model name that is not Claude's
  (`MAX_THINKING_TOKENS` does not reach the server); `CLAUDE_CODE_DISABLE_THINKING=1` turns the thought off. A prompt
  longer than the context answers "prompt is too long: N tokens > M maximum", which Claude Code acts on. Its web
  search is Anthropic's own: a request for it is an error that says so.
- Responses API: `instructions`, the items `message`, `reasoning`, `function_call`, `function_call_output`,
  `custom_tool_call`, `custom_tool_call_output`, `item_reference` (an item of a response the server keeps) and
  `agent_message` (between Codex's agents), function and [custom](#custom-tools) tools, also in a `namespace` (Codex's
  MCP servers and subagents: the model sees `NAMESPACE__NAME`; other tools, such as `web_search`, are left out),
  `tool_choice`, `text.format`, `reasoning.effort` (`none`: no thought; another: a thought, and the template's
  `reasoning_effort`, [above](#chat-template), or its level's budget, [API](#api); Codex sends `-c
  model_reasoning_effort=LEVEL`'s, none by default), `max_output_tokens`, and OpenAI's event stream.
  `previous_response_id` continues one of the last 1024 responses the server keeps (not those with `store: false`);
  `GET` and `DELETE /v1/responses/{id}` read and drop one. A prompt longer than the context fails with the code
  `context_length_exceeded`; an answer that a limit cuts is `incomplete`, its reason `max_output_tokens` or
  `context_limit`.
- Both APIs take llama-server's fields too (`min_p`, `seed`, `grammar`, `chat_template_kwargs`, ...), under their own
  names or in `extra_params`, and return its `timings`; on the Responses API's stream `return_progress` and
  `timings_per_token` work as in a chat's.
- On every route a `developer` message is a system message, and where a template takes a system message only first
  (Qwen's), the later ones become user messages: Claude Code and Codex send them during a conversation.
- Agents copy their context (an edit's old text, a file they rewrite, a command again): generation takes draft tokens
  from it ([artlite-cli](cli.md#text)), so on recorded agent sessions Qwen3.6-27B, Qwen3.5-9B and Llama 3.1 8B generate
  1.46-1.52x faster and MiniCPM-V 1.25x (Qwen3.6-35B-A3B and Gemma 4 guess with their drafters: +0-4% more).
- Models: Qwen3.6-35B-A3B is the one these three clients ran whole tasks on (each fixed a bug in a Python package, its
  tests run); with its drafter it generates ~36 tokens/s after a 1K-token prompt and ~30 after 32K. Occamy 1.0, a
  fine-tune of it for agentic tool use, takes 15.8 GB instead of 21. On 150 function-calling cases (BFCL's simple,
  multiple and parallel calls) Qwen3.6-35B-A3B, Gemma 4 E4B and Llama 3.1 8B call right in 131, 134 and 129, none
  malformed. Most of a session's time is generation, most of it the model's thoughts: a client's own thinking
  setting, or `-rea off`, turns them off.
- Context and memory: the clients' first prompts are 7-12K tokens (their instructions and tools), and a task's
  conversation often grows past the default 32K positions: give `-c 131072`. The weights stay in host RAM (21 GB for
  Qwen3.6-35B-A3B), with the KV cache (its 131072 positions: 2.3 GB) and the prompt cache (`--cache-ram`,
  [below](#requests)).

## Web chat

llama.cpp's own web UI, Llama Chat (MIT license, copyright The ggml authors), prebuilt, pinned by build and checksum,
downloaded on the first start into the build cache (later starts need no network). Its reasoning menu offers the
`reasoning_effort` levels the chat template renders distinctly (`/props`' `chat_template_caps.reasoning_effort_levels`,
as llama-server finds them), else token budgets. `--path DIR` serves another build, `--no-ui`
none.

## Embeddings and rerank

With `--embedding` the server returns embeddings as llama-server does: `/v1/embeddings` (OpenAI's: `input` a text, a
list of texts or token ids; `encoding_format` `float` or `base64`; OpenAI's `dimensions`: the first N values,
normalized again) and `/embeddings` (llama-server's own: `content`). An embedding is the last layer's output after the
model's final norm, pooled by `--pooling` (else the model file's `pooling_type`): `mean` over the tokens, `cls` the
first token's, `last` the last token's, `none` every token's (`/embeddings` only), normalized by `embd_normalize`
(Euclidean by default: `--embd-normalize`). An embedding model's file sets its pooling and whether a text ends with its
end token (Qwen3-Embedding: `last`, appended). A generative model (Llama 3.x, Qwen3, Qwen3.5 / 3.6 / 3.8, MiniCPM-V
4.7) defines no pooling, so pass one. Gemma 4 has no embeddings (501).

```bash
artlite-server -m Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf --embedding
curl http://127.0.0.1:8080/v1/embeddings -H "Content-Type: application/json" -d '{"input": ["a text", "another"]}'
```

A request's texts run entirely as prefill chunks (no decode steps, no LM head). Several texts in one request run
packed into one chunk (up to 4096 tokens; 2048 on Qwen3.5's path), each with separate positions, attention and Gated
DeltaNet state, so they share the chunk's fixed cost. The server plans a request by the prefill's
estimates and runs a text alone where packing would not be faster (on Qwen3's path, any text longer than 512 tokens).
A prefix the texts share (a rerank query's prompt before its documents) runs once, through the prompt cache, and every
text after it sees it (on Qwen3's path a new prefix of one cache group, 64 tokens, runs inside the first packed chunk). Qwen3-Embedding-0.6B: a 30-token query in 26 ms, a 430-token passage in 55 ms (HTTP included),
11.6K tokens/s for requests of 32 texts of 64-512 tokens (7.1K one after another); Qwen3-Reranker-0.6B: 25.6 pairs/s at
~510-token pairs (16). `--rerank` serves `/v1/rerank` (Jina's shape: `query`, `documents` as strings or
`{"text": ...}`, `top_n`, Cohere's `return_documents`; TEI's with `texts`) for a reranker's file (Qwen3-Reranker): its
classifier head (`cls.output`) on the last token of its rerank prompt (the file's `rerank` template). With it,
`/classify` returns vLLM's classification of each `input` (a text or token ids): the labels' probabilities (`probs`:
the softmax of the head's outputs, a sigmoid of a single one), the likeliest `label` (the file's
`classifier.output_labels`, else its index) and `num_classes`.

The embeddings and scores come within llama.cpp's own spread of each other on retrieval and ranking (Qwen3-Embedding
0.6B and 4B: the same top-10 passages for 30 queries but one at most; Qwen3-Reranker-0.6B: the target passages ranked
first as often), not to its digits: the prefill's weights and activations are 8-bit bfp16 blocks, so an embedding is
within a cosine of 0.994-0.999 of llama.cpp's CPU result (its CPU and Vulkan builds: 0.997-0.9995; an exact fp32 model:
0.999) and a rerank score within 0.18. Model pages: [Qwen3](models/qwen3.md).

An embedding or rerank model's file (one with a pooling type: Qwen3-Embedding, Qwen3-Reranker) generates no text: its
weights go to the NPU without the LM head, which its readouts never take (Qwen3-Embedding-4B's 157 MB), and its text
routes (chat, completions, Messages, Responses) answer 501 (Qwen3-Embedding-0.6B's weights: 0.50 instead of 0.68 GB).

## Decisions

Any chat model also gives the probabilities of a few options, as a chat request: [Structured
output](#options-and-their-probabilities).

A decision model (a GGUF file with `{arch}.decision.*` metadata and a `systemone` template) answers `/v1/systemone`
as llama-server does (TypeSafe's System One API): a `state` (text, a JSON value or chat messages) and `questions`, each
`{"type": "choice" | "score" | "noul", "instructions", "criteria"}` (a choice's options as an object, a score's 2 to
10 levels as a list, a noul's optional `true` / `false` descriptions; d1 has more types: [below](#d1s-typed-answers)).
Each question is one forward pass over its
prompt, no token generated: a choice's `choice`, `probabilities` and `confidence`, a score's expected level `score`,
`legend`, `probabilities` and `confidence`, a noul's probability of true `noul`; `usage.input_tokens` counts every
question's prompt. `/v1/models` reports such a model's `output_modalities` as `["decisions"]`, and its text routes (chat,
completions, Messages, Responses, transcriptions) answer 501, as llama-server's; its weights go to the NPU without the
LM head (an option label's logit is the host's, from the file's row: Kev-4B's weights 430 MB less, d3-nano's 575 MB).

```bash
artlite-server -m ggml-org/vllm-d3-lite-GGUF/vllm-d3-lite-Q8_0.gguf
curl http://127.0.0.1:8080/v1/systemone -H "Content-Type: application/json" -d '{
  "state": "I was charged twice for my order and nobody replied.",
  "questions": {
    "route": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": null, "shipping": null}},
    "angry": {"type": "noul", "instructions": "Is the customer angry?"}}}'
```

The decision types artlite-server reads: vllm-d3, pplx-decider, openjev, lev, nimble (the logits of the options' label
tokens), lfm3-d1 and lfm3-d1-omni (LiquidAI's d1: the largest logit of each option's label tokens), kev (its head's products of the last
token's and each option's rows) and vllm-decision2 (a joint head over the rows at the ends of the options and of the
question), computed on the host from the prompt's output rows. Of the published files, vllm-sr's d3-lite and d3-nano
(ggml-org's Q8_0), ggml-org's Kev-4B (Q4_K_M), Decision-2.0-Kai-0.6B (llama.cpp's converter run on vllm-sr's
checkpoint: vllm-sr's own GGUF is a fork's format), LiquidAI's d1-2B (Q4_0, Q4_K_M, Q8_0) and d1-Omni-2B (Q8_0) run. A vllm-d3 model reads a prompt whole (its attention is non-causal): one prefill chunk of
at most 4096 tokens (a longer prompt: 400), and it generates no text (d3-lite: a question of 103 / 256 / 1024 prompt
tokens in 31 / 37 / 109 ms, HTTP included); other types' questions share the state's tokens through the prompt cache. A request's questions run packed as embeddings' texts do: a vllm-d3 model's whole prompts;
on a causal Qwen3.5 model the state once, then the questions packed after it, each continuing the state's Gated
DeltaNet and attention state, or the questions' whole prompts packed, whichever the estimates say is faster (Kev-4B, 8
questions of 64 tokens after a 256-token state: 387 ms, 1006 one after another; S0's requests of 4-8 questions after
a 150-650-token state: 1.6-2.1x faster, the same answers). Other types (laya, clef, lfm2-d1, lfm2-d1-omni)
answer 501.

Pictures (a d3 or d1 model started with its `--mmproj`; the router pairs the mmproj of the model's directory by
itself): a request's `images` (or `files`) as data URIs, or a chat state's messages with `image_url` parts, at most 8
files (d1: 16); they head the state, each through the vision encoder once ([d3](models/qwen35.md#decision-models-vllm-d3-kev),
[d1](models/lfm3.md#d1-2b-decision-model)), as llama-server places them (`usage.input_tokens` counts their tokens).
The answers are llama-server's within the model's usual difference (d1-2B Q4_0 57 / 57, d3-lite 56 / 57, d3-nano
57 / 57 on 57 questions about pictures); a question about a 512 x 512 picture takes 68-104 ms through the server
(1280 x 1280: 0.5-1.1 s), 8 questions about it 126 ms (d1, one sequence) to 561 ms (d3-nano). A file's
`decision.temperature.image` (llama-server's), where it has one, calibrates a request with pictures.
Both also take videos (data URIs in `files`, or d3's in `videos`; a chat state's `video_url` parts; FFmpeg on PATH):
their frames, as each model's runner reads them (d3: 4 to 32 frames of at most 196 tokens a pair, after its pictures).
d1-Omni takes audio clips (data URIs in `files` or `audio`, `input_audio` parts) and spoken questions (a question's
`instructions` an `input_audio` part: heard where its text would be, after the state's media), as llama-server
reads them (d1-Omni-2B Q8_0: all 9 answers about a clip, a picture with a spoken question and a video llama-server's, the
probabilities within 0.024). Without the encoder they take, pictures, video and audio answer 501, as do the
media that a type does not read.

A d1 model reads a request's questions the way d1's own runner and llama-server do (its `set` attention): the state
once, then up to 16 questions after it in one sequence, each answered at its last token. The state's tokens see every
token; a question's tokens see the state and that question. A request's `"set_size"` (llama-server's) sets how many
questions share a sequence: `1` reads each question alone (its probabilities then differ by up to ~0.25 from those in a
sequence). A sequence is one prefill chunk of at most 4096 tokens (a question that would take it further starts the next
one). A choice's `confidence` is its probability and a score is the median level (d1's API).

### d1's typed answers

d1-2B and d1-Omni-2B also answer these, as llama-server does, calibrated by the tables in their files:

| question | fields | answer |
|---|---|---|
| `choice` with `"multiple": true` | `criteria` | `choices`: the options that apply (0.5 or more), each option's `probabilities` |
| `number` | `range` `[low, high]`, `step` (at most 128 values), `unit` | `number`: the median estimate, `interval`: the 10th and 90th percentiles, `unit` |
| `box` | | `box`: `top`, `bottom`, `left`, `right` as fractions of the picture (`null`: `found` is below 0.5), `found`, `confidence` |
| `boxes` | `max` (1 to 16, default 16) | `boxes` in reading order, `count`, `at_least` (all that were read are there: there may be more), `presence` |

A `box` or `boxes` question needs exactly one picture in the request. The request's options: `score_readout` (`median`,
`mean` or `argmax`: how a score's level is read) and `abstain_below` (a share from 0 to 1: a choice with an "I don't
know" option takes it where the best other option has less than this share of the others' probability).

```bash
curl http://127.0.0.1:8080/v1/systemone -H "Content-Type: application/json" -d '{
  "state": "The kettle arrived in nine days and I paid 45 euros for it.",
  "questions": {
    "days": {"type": "number", "instructions": "How long did the delivery take?", "range": [0, 30], "step": 1,
             "unit": "days"},
    "about": {"type": "choice", "multiple": true, "instructions": "What does the review mention?",
              "criteria": {"delivery": null, "price": null, "colour": null}}}}'
```

## Speech

LFM3-Audio-2B and LFM3-Omni-2B started with their mmproj (`--mmproj
LiquidAI/LFM3-Audio-2B-GGUF/mmproj-LFM3-Audio-2B-Q8_0.gguf`, `.../mmproj-LFM3-Omni-2B-Q8_0.gguf`; the router pairs it
with the model of its directory) take audio as llama-server does ([the models](models/lfm3.md#lfm3-audio-2b-speech)),
and MOSS-Transcribe-Diarize as it is (its files hold its tower: [the model](models/moss.md)):

- `/v1/audio/transcriptions` (and `/audio/transcriptions`): OpenAI's multipart form, `file` (WAV, MP3, FLAC, Ogg
  Vorbis), `language` (a code or a name; without it the model tells), `prompt` (LFM3-Audio: text before the audio
  in the user message; MOSS-Transcribe-Diarize: its hotwords), `response_format` (`json`, `text`; `verbose_json`,
  `diarized_json`: `{"task", "duration", "text", "segments", "usage"}`, the words alone and, where the model writes
  them, the segments `{"id", "start", "end", "speaker", "text"}`), `temperature`, `max_tokens` (default 64 + 8 per
  second of audio, MOSS-Transcribe-Diarize 128 + 16: a clip of minutes can loop), `stream` (`transcript.text.delta`
  events, then `transcript.text.done`; json and text). The request is a chat of the model's ASR prompt (LFM3-Audio's
  card: "Perform ASR in English."; MOSS-Transcribe-Diarize's instruction after the clip). The `openai` package's
  `audio.transcriptions.create` works unchanged.
- Chat messages take `input_audio` parts (`{"data": base64, "format": "wav"}`) and `audio_url` parts of data URIs, as
  images: the encoder runs on the NPU worker between requests, a clip's rows kept for a conversation's next turns.
- `/v1/realtime?intent=transcription`: transcription over a websocket, llama-server's events. LFM3-Omni (no live ASR
  in its training) transcribes each committed buffer alone (the ASR prompt above: `...delta` events, then
  `...completed`); LFM3-Audio (its `asr` template) transcribes live (English). The
  client appends PCM16 audio at 16 kHz (`input_audio_buffer.append`); every 0.96 s of it gives the text it holds
  (`conversation.item.input_audio_transcription.delta`); `input_audio_buffer.commit` pads the audio with silence to
  the next 0.96 s, then completes the item (`...completed` with its transcript), `"final": true` ends the stream.
  The stream's chunks run between other requests (its text sequence comes back through the prompt cache). The text
  restarts on a new line after at most 30 s (as the model was trained).

It speaks as llama-server does (its mmproj's speech generator: [the model](models/lfm3.md#speech-output)), each
generation run on the NPU worker between requests, its samples (24 kHz) streamed every 320 ms of speech:

- `/tts` (llama-server's): `input` (or `prompt`), `lang` (a code: `en`, `de`, `fr`, ...; or a name), `voice` (`female`,
  the default, or `male`), `seed` (-1: random), `n_predict` (frames of 80 ms at most, default 512), `response_format`
  (`wav`, 16-bit; `pcm`: float32 samples), `stream` (a WAV whose sizes are 0xFFFFFFFF, or the samples as they come). A
  JSON body or a form. `speaker_ref` answers 400 (the model has no voice cloning); `top_k` and `top_p` are not used
  (llama.cpp ignores them for LFM3-Audio too). `/props` lists the voices.
- `/v1/audio/speech` (OpenAI's text to speech; Open WebUI's TTS uses it): `input`, `voice` (`female`, `male`),
  `response_format` (`wav`, the default here: a whole file; `pcm`: 16-bit samples, streamed; mp3, opus, aac and flac
  answer 400: no encoders), `speed` 1, `stream_format` (`sse`: `speech.audio.delta` events of base64 chunks, then
  `speech.audio.done`). It speaks American English, at most 512 frames (41 s): `/tts` takes a language and a length.
  The `openai` package's `audio.speech.create` works with `response_format="wav"`.
- `/v1/realtime` (without `intent=transcription`): a realtime conversation, as llama-server's. `session.update` sets
  `instructions` (the system prompt), `tools` (the Responses API's functions), `output_modalities` (left out: the model
  answers in text or switches to speech by itself; `["text"]`; `["audio"]`: speech, then text; `["text", "audio"]`:
  interleaved) and `max_output_tokens`; the voice (`audio.output.voice`) stays `female`, the one the model answers in;
  the instructions and tools are fixed at the first audio or message. A user turn is audio (`input_audio_buffer.append`:
  PCM16 at 16 kHz, `.commit`), text and images (`conversation.item.create` with `input_text` and `input_image` parts of
  data URLs: a camera frame);
  `response.create` (its `response.output_modalities` override the session's) streams `response.output_text.delta`
  and `response.output_audio.delta` (base64 PCM16 at 24 kHz) between the `response.*` start and done events;
  `response.cancel` stops it. A call of a function is a `function_call` item (its arguments as
  `response.function_call_arguments.delta` / `.done`); its result goes back as a `function_call_output` item, and the
  next `response.create` answers it. The conversation stays on the model between turns (the prompt cache: another
  request in between moves it to RAM and back): a turn's audio runs on the model while it arrives, so a response
  starts with the turn's last rows (Omni's first audio 0.36 s after the commit; interleaved with text: 0.48 s), and
  each reply stays as the model said it (its text and frames).
- Chat completions with `modalities: ["text", "audio"]` and `audio: {"voice": "female", "format": "wav"}` (OpenAI's
  chat audio output): a spoken reply (the model's interleaved text and speech; `modalities: ["audio"]`: speech, then
  text; in the `female` voice only, another answers 400) as `message.audio` (`id`, `data`: base64 WAV, or 16-bit PCM for
  `format: "pcm16"`; `transcript`, `expires_at`), streamed as `delta.audio` (the transcript's pieces, base64 16-bit
  chunks; `format: "pcm16"`). An assistant message with an earlier reply's `audio: {"id": ...}`
  goes back to the model as the reply was said (its text and frames), as its transcript once the server forgot it (it
  keeps the last 256).

```bash
curl http://127.0.0.1:8080/v1/audio/transcriptions -F file=@speech.wav -F language=en
curl http://127.0.0.1:8080/tts -H "Content-Type: application/json" -d '{"input": "Hello there."}' -o hello.wav
```

## Images

With an image model's diffusers directory as `-m`, [MOSS-Image](models/moss-image.md) or [Stable Diffusion
1.5](models/sd15.md), the server generates images through OpenAI's images API and AUTOMATIC1111's web API (the parts
of it that generate from text), so that clients of either work. It has no web UI: `/` names the endpoints.

```bash
artlite-server -m OpenMOSS-Team/MOSS-Image-SFT
```

OpenAI's `POST /v1/images/generations` takes `prompt`, `n` (1 to 10), `size` (`WIDTHxHEIGHT`, or `auto`) and, as
extra fields, the pipeline's options below. The images come as base64 PNG in `data[].b64_json` (`response_format`
`url` is refused: the server hosts no files, and so is `stream`). `quality`, `style`, `user` and other fields are
ignored.

```bash
curl http://127.0.0.1:8080/v1/images/generations -H "Content-Type: application/json" \
    -d '{"prompt": "a red fox in the snow", "size": "1024x1024", "seed": 42}' \
    | python3 -c 'import base64, json, sys
open("fox.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
image = client.images.generate(prompt="a red fox in the snow", size="1024x1024", extra_body={"steps": 30})
```

AUTOMATIC1111's `POST /sdapi/v1/txt2img` takes `prompt`, `negative_prompt`, `width`, `height`, `steps`, `cfg_scale`,
`seed`, `batch_size` and `n_iter` (together 100 images at most), `sampler_name` and the pipeline's options below. It
answers `images` (base64 PNG), `parameters` (the request) and `info` (a JSON string, with `all_seeds` and
`infotexts`). What would change the image and Artlite does not have is refused: `enable_hr`, scripts, `tiling`,
`restore_faces`, variation seeds and a `scheduler` other than `Automatic` (the pipeline's own schedule; `normal` and
`default`, which some clients always send, name it too).

```bash
curl http://127.0.0.1:8080/sdapi/v1/txt2img -H "Content-Type: application/json" \
    -d '{"prompt": "a red fox in the snow", "negative_prompt": "blurry", "width": 512, "height": 512, "seed": 42}' \
    | python3 -c 'import base64, json, sys
open("fox.png", "wb").write(base64.b64decode(json.load(sys.stdin)["images"][0]))'
```

The other routes of the API: `GET /sdapi/v1/progress` (the running request's step and estimated time left, without a
preview image), `/sdapi/v1/sd-models`, `/sdapi/v1/samplers`, `/sdapi/v1/schedulers`, and `GET` and `POST
/sdapi/v1/options` (a POST is accepted when `sd_model_checkpoint` names the loaded model). `/v1/models`, `/health`,
`/props` and API keys work as on a chat model's server; its chat routes answer 501. AUTOMATIC1111's clients send a key
as HTTP Basic authentication: on the `/sdapi/` routes it is accepted as the credentials or as the password of
`user:password` (Open WebUI's API auth string, SillyTavern's auth field).

| option (a field of either request) | |
|---|---|
| `negative_prompt`, `steps`, `cfg_scale` | as [artlite-cli](cli.md#images)'s, with the pipeline's defaults (`steps` 1000 at most) |
| `seed` | the first image's noise seed (default: the server's `--seed`, else random, as -1 is) |
| `sampler` (OpenAI), `sampler_name` (txt2img) | Stable Diffusion 1.5: `Euler a`, `Euler`, `DDIM`; MOSS-Image: `Euler` only |
| `shift`, `uncond_skip_layers`, `slg_layers`, `slg_scale`, `slg_start`, `slg_stop`, `cfg_reuse` | MOSS-Image's ([options](models/moss-image.md#options)); the block lists are JSON lists |

- Requests run one at a time, in arrival order, and a response comes once all its images are made: a MOSS-Image
  image of 1024 x 1024 takes minutes ([speed](models/moss-image.md#speed-and-memory-strix-halo)), so give the client a
  long enough timeout. A client that goes away cancels its request at the next step.
- The images of a request are made one after another, image k with `seed + k`, as AUTOMATIC1111 numbers them: each
  can be made again alone. ([artlite-cli](cli.md#images)'s `-b` instead draws one noise for its whole batch.)
- Each PNG holds its generation parameters as text ([artlite-cli](cli.md#images)).
- A size or option that the pipeline does not run is a 400 before the request is queued. Requests answer 503 while
  the model loads.
- An image model's server takes `-m`, `-a`, `--host`, `--port`, the API keys, `--cors-origins`, `-to`, `--no-ui`
  (without effect: it has no web UI), `-s`, `-v`, `--log-file`, `--text-encoder` and `--lora` ([options](#options)),
  and refuses the others.
- LoRAs are the server's (`--lora`), not a request's: an AUTOMATIC1111 `<lora:name:1>` tag in a prompt is read as
  text.
- [Router mode](#image-models) serves image models beside the others.

## Requests

With `-m`, the model loads after the server starts and runs one token (`--warmup`); until then the API answers 503
`Loading model`, which the UI retries, and the log's `ready: the API at http://...` line marks the end. The programs of
the decode steps are built after that, while no request runs (under a second for a small model, 5 s for a 27B model with
a drafter); a request that comes before builds those it needs, and its first tokens are slower.

A model's requests run one at a time, in arrival order (several at a time with `-np`:
[below](#several-requests-at-a-time)); a waiting stream gets pings. A client that goes away, the UI's Stop button and
the shutdown stop a request at its next token or prompt chunk. A model whose chunks take seconds (Inkling 2) stops
inside a chunk, between two of its dispatches, unless that drops more finished tokens (those since the conversation's
last checkpoint) than the chunk holds; the conversation then goes back to that checkpoint. Ctrl+C (or SIGTERM) shuts
the server down that way, once the running request or load has stopped; a second Ctrl+C ends it at once.

A chat's next turn continues from the KV cache: the server keeps the prefix a prompt shares with the cached tokens,
rounded down to where a prefill chunk can start, and runs the rest. Other conversations stay in host RAM, as in
llama-server (`--cache-ram`: 8 GiB by default, or half of the RAM left once the model is loaded where that is less; in
router mode each model's part of that: over `--models-max`): when a request continues one of them (an agent's subagent,
a title request, another chat in the web UI), its cache is copied back to the NPU (~15 GB/s: 30-45 ms for 32K positions
of the 35B-A3B) instead of running its prompt again. The Qwen models' Gated DeltaNet states, LFM3's conv histories,
Inkling 2's conv states, Spark-X's sliding-window rings and Flint's and gpt-oss's (a context past 16384 positions)
cannot go back, so for them the server saves the states (checkpoints, `--ctx-checkpoints`; Qwen3.6-35B-A3B: 80 MB, a few
milliseconds each; LFM3: 2.8 MB; Flint: ~35 MB; gpt-oss: 11.5 MB; Inkling 2: 10.6 MB, with its rings' windows past 8192
positions of `-c` ~110 MB) at the end of each prompt and where its first user message begins: a prompt continues from
the latest one it shares (the client's own rendering of the last answer, another answer to the same prompt), and a new
conversation with the same system prompt and tools from the second. Inkling 2 saves the one of the first user message
inside a prompt's chunk, without splitting the prompt there, and besides the one at the prompt's end another at the last
multiple of 64 positions before it. Its next turn goes on from that one, running the previous turn's last tokens again
in one chunk, where that takes less time than the decode steps from the previous end to the next multiple of 64. The
earlier answers keep their thoughts in the prompt, as llama-server does (`--reasoning-preserve`, on by default, where
the template can: Qwen3.6 / 3.8, Qwen4, Occamy, LFM3, Spark-X, Flint, Inkling 2, MiniCPM5 15B / 2B, and the answers with
tool calls of Gemma 4 and gpt-oss), so a turn extends the last one when the client sends the thoughts back
(`reasoning_content`, as the web UI does). Where they are dropped (Qwen3.5's, MiniCPM-V's and MiniCPM5 1B's templates,
`--no-reasoning-preserve`), and where a prompt opens a thought that the client does not send back (Roo Code, Cline) or
that was empty (the next prompt then renders Qwen's `<think>` closed at once, in other tokens), the next prompt renders
the last answer differently from its start: the server also saves the state where each prompt's last message begins (the
prompt then runs in two parts: ~0.15 s more on the 35B-A3B), and a turn continues from there. When `--cache-ram` runs
short, a saved conversation first loses the checkpoints between its first and last ones, the oldest first, then is cut
back to where its first user message begins, then dropped. A request's `cache_prompt: false` starts from an empty cache.

Where the next prompt renders the last answer otherwise than the cached tokens, the server runs that answer ahead
(`--cache-answer`, on by default): once a chat answer ends and while no request waits, it runs the conversation with the
answer as the client will send it back, up to where the next message begins, so the next prompt is only that message.
This is for a client that does not send the thought back (it returns the content and the tool calls without
`reasoning_content`: many scripts, Roo Code, Cline) and for a template that drops the earlier answers' thoughts. After
an answer of 200-350 tokens sent back without its thought, the next question's prompt takes 0.44-0.49 s instead of
0.68-0.93 s on the 35B-A3B, and 0.44-0.54 s instead of 0.66-0.71 s on Inkling 2 Mini.

- Whether a client sends thoughts back shows in the earlier answers of its requests: one has `reasoning_content`, or an
  answer that had a thought comes back without it. The answers of a running tool loop and those of finished turns are
  told apart: some clients send the thoughts back until the loop ends and drop them with the next question. What a
  request does not show, as at the start of a conversation, is as the last request with the same tools showed it (their
  names tell one client from another); until one has, an answer with a thought does not run ahead.
- A request that arrives stops the run and runs next. The run goes in pieces (half a second, or what a model's
  shortest chunk takes where that is longer: ~0.7 s on the 35B-A3B), and the request waits for the running one
  (Inkling 2 stops inside a chunk, as a cancelled request does).
- Asking for another answer to the same prompt (regenerate) after such a run processes the end of that prompt again
  (its last message, or less).
- Nothing runs ahead for fewer than 32 tokens, a continued message, a conversation with images, audio or video,
  `cache_prompt: false`, or, with `-np`, an answer that ends while another request runs.

### Several requests at a time

With `-np N`, Llama 3.x, Qwen3, Gemma 4, Flint, MiniCPM5, Inkling 2, gpt-oss, LFM3, Spark-X, Qwen3.5-9B, Qwen3.6-27B,
Qwen3.8-27B (their PARO checkpoints too) and MiniCPM-V 4.7 serve up to N requests at a time. The NPU holds N sequences,
each with KV caches of `-c` positions (N times one sequence's cache memory: llama-server divides `-c` among its slots),
and the requests that generate share their decode steps. A step streams the weights once for 4 tokens: with one request
those are its token and drafts of the next ones, with several a token of each, so requests that meet finish sooner than
in a queue:

| tokens per second | one request | 2 at a time | 4 at a time |
|---|---|---|---|
| Llama 3.2 1B Q4_K_M | 82 | 137 | 236 |
| Llama 3.1 8B Q4_K_M | 14.7 | 25.8 | 44.2 |
| Gemma 4 E4B Q4_0, with its drafter | 31.8 | 44.9 | 57.4 |
| Gemma 4 E4B Q4_0, `--spec-type none` | 18.0 | 32.5 | 57.8 |
| Flint | 37.4 | 43.3 | 52.7 |
| MiniCPM5-15B-A2.5B Q4_K_M | 36.3 | 47.0 | 58.8 |
| gpt-oss-20b Q4_K_M | 24.1 | 32.0 | 44.0 |
| MiniCPM5-2B Q4_K_M | 43 | 78 | 127 |
| MiniCPM5-1B Q4_K_M | 106 | 160 | 261 |
| LFM3 1.7B QAD-Q4_0 | 57.0 | 94.4 | 156 |
| Spark-X 1.7B Q4_K_M (`-np 8`) | 48.5 | 72 | 120 |
| Spark-X 4B Q4_K_M (`-np 8`) | 29.3 | 33 | 57 |
| MiniCPM-V 4.7 1B Q4_K_M (`-np 8`) | 98 | 135 | 164 |
| Qwen3.5-9B Q4_K_M (`-np 8`) | 10.7 | 19.4 | 35.0 |
| Qwen3.6-27B Q4_K_M | 3.8 | 6.9 | 12.0 |
| Qwen3.8-27B Q4_K_M, with its MTP layer as the drafter | 8.9 | 13.5 | 18.0 |

(`artlite-server -np 4` on Strix Halo: chat requests with prompts of ~950 tokens, temperature 0, through HTTP; the
tokens of all requests while all of them generate.) Each request gets the same answer it would get alone: a token does
not depend on what shares its step, and a request's `seed` draws only for that request. A model with a drafter gains
less over one request, because its drafts already fill a single request's spare slots (Gemma 4: two tokens per step
alone). Flint and MiniCPM5-15B gain least, because each slot of a step routes to different experts (a step of 4 requests
takes 2.2x and 2.0x as long as a step of one). Flint's DFlash2 drafter drafts only for a request that generates alone
(37.4 tokens per second; 38.2 with `-np 1`) and stands back when requests share the steps: its records hold one request
at a time, and moving them between two requests every step costs more than the drafts gain. Spark-X's steps have 8
slots: with `-np 8` (its maximum), 8 concurrent requests get 189 (1.7B) and 93 (4B) tokens per second in total. Its
DSpark drafter drafts for a request only while its block pays off: a block costs one dispatch, about half a model step,
however many of its guesses find a slot, so the drafter runs for a request alone and stands back when requests share the
steps (a block for each of four requests cost 30% of their tokens per second). The 9B and 27B Qwen models' steps also
have 8 slots (`-np` up to 8: 8 concurrent requests get 54 tokens per second in total on Qwen3.5-9B and 19 on
Qwen3.6-27B), and each sequence keeps separate Gated DeltaNet states (0.1 and 0.3 GB) beside its KV cache. With `-np`
above 1, Qwen3.5-9B, Qwen3.6-27B and MiniCPM-V's language model run a different design than with `-np 1` (8 tokens per
dispatch instead of 4, with every format's kernels on code pages): one request alone gets 12.3 tokens per second instead
of 12.6 on the 9B, and 119 instead of 122 on MiniCPM-V, whose short steps make the host's work between them the larger
part (8 concurrent requests: 166 tokens per second in total). In that mode, Qwen3.8-27B drafts with its MTP layer for
each request ahead of the shared step (like Gemma 4's drafter; `--spec-type none`: 3.3 / 6.4 / 11.7 tokens per second).
Its DFlash2 drafter, whose records follow one sequence, does not load with `-np` above 1 (one request alone: 8.9 tokens
per second instead of 10.7). Deep in a context the gain is smaller, because every sequence reads a separate KV cache in
each step: four sequences at 16K positions give 1.9x the tokens per second of one on Llama 3.2 3B.

- A request takes the sequence it names (`id_slot`, as llama-server's), else an idle one whose prompt cache holds at
  least half of its prompt (a conversation's next turn continues where it is), else the least recently used; more
  requests than sequences wait in arrival order. `/slots` lists the sequences, `/props` counts them (`total_slots`).
- A prompt and the requests that generate take turns on the NPU, of about the same time each: beside a generating
  request, a prompt of 2000 tokens takes 2.2 s instead of 1.25 s on Llama 3.1 8B, and the generating request gets 5
  tokens per second during it instead of 12.5 (a token every 0.2 s at most).
- Draft tokens take the slots the requests leave free, the likeliest drafts first: with two requests two slots, with
  three one, with four none. Gemma 4's drafter and Qwen3.8-27B's MTP layer guess for one request at a time, before
  the step the requests share, as many tokens as the request's share of the free slots (with three requests of
  Gemma 4: for each in its turn); not while another request's prompt runs. Spark-X's DSpark drafter does so where
  its block pays, Flint's DFlash2 drafter for a request that generates alone.
- The prompt cache's RAM (`--cache-ram`) is split evenly between the sequences.
- Embeddings, reranks and the other requests that are no chat run on sequence 0, between the others' steps.
- Another model serves `-np N` one request at a time (a line in the log says so).

## Several models (router mode)

Without `-m`, artlite-server serves the models of a directory, as llama-server's router mode does: the web chat's
model picker lists them, a request's `model` names one, and a model loads when a request asks for it.

```bash
artlite-server                                   # the models of ARTLITE_MODELS_DIR (default ~/.artlite/models)
artlite-server --models-dir DIR --models-max 2   # another directory, two models loaded at a time
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/server-models-dark.png">
  <img alt="The web chat's model picker in router mode: the loaded model on top, the models directory's files by family, size and quantization" src="images/server-models.png" width="640">
</picture>

- **Models.** Each GGUF file of the directory that Artlite runs, named `<account>/<repository>:<quantization>`
  (`lmstudio-community/Llama-3.2-1B-Instruct-GGUF:Q4_0`); its path in the directory, as `-m` takes it, names it too.
  A model split into several files ([Qwen4](models/qwen4.md#model-files)) is one model, listed when all its files are
  there (else a log line names the missing one), and a folder of one quantization is left out of the name:
  `UD-IQ4_XS/` in unsloth's repository gives `unsloth/Qwen4-35B-A3B-GGUF:IQ4_XS`.
  A Hugging Face checkpoint directory ([Models](models/README.md)) is named by its path, `<account>/<repository>`.
  Files Artlite does not run (another architecture, tensor types without kernels, [files it would compute
  wrong](models/README.md#tested-files)) are skipped with a log line that says why. Drafters (`mtp-`, `<name>-mtp-`,
  `dflash-`, the `-DFlash2-GGUF` repositories) and vision encoders are not
  listed as separate models. An image pipeline's diffusers directory is one model ([below](#image-models)). Gemma 4, the qwen35moe models (Qwen3.6 35B-A3B, Occamy 1.0) and a dense Qwen file without an MTP
  layer (Qwen3.6 27B) find their `mtp-` drafters automatically (Qwen3.8 27B uses the DFlash2 repository's drafter, else
  its own MTP layer, as a file of unsloth's `-MTP-GGUF` repositories does; Qwen4 its repository's
  `MTP/dflash-*-Q4_K_M.gguf`, else its MTP block; Flint uses its DFlash2 repository's drafter; a preset's `spec-type`
  and `spec-draft-model` choose another). A model gets the `mmproj` file in its directory (or above its quantization's
  folder) that matches its type and
  width (Qwen3.5 / 3.6 / 3.8, Qwen4: Qwen3-VL's; LFM3-VL-2B: its own; MiniCPM-V 4.7: its own, `mmproj-model-f16.gguf`,
  preferred over the 4x one; Inkling 2: its own, `mmproj-F16.gguf`; LFM3-Audio-2B: its speech encoder, and
  `/v1/models` lists the model's `audio` input).
- **Loading.** A request for a model that is not loaded loads it and waits. `--models-max` models (default 1) are
  loaded at a time: a load first unloads the least recently used model that has no request running, or waits for
  one, so a model is never unloaded under a request. Each model runs in a separate server process, with the
  command line's model options (`-c`, `-rea`, `--temp`, `--kv-k`, ...); unloading ends that process, which gives all
  its memory back (a process that has not ended 30 s later, such as a cancelled load still compiling, is killed). One
  process is kept started ahead, so a load does not wait for Python to start (~1.5 s). Loaded
  models take turns on the NPU: one process's dispatches run while no other's do (a side model beside a chat model:
  below).
- **API.** `GET /v1/models` lists every model with its status: `unloaded` (`failed` and the reason when its last load
  failed), `loading`, `loaded`; `?reload=1` reads the directory again, and a running model whose files changed
  unloads. `POST /models/load` and `/models/unload` take `{"model": ...}` (an unload cancels the model's running
  request); `GET /models/sse` streams the status changes. `/props` describes the router (`role: router`);
  `/props?model=`, `/slots?model=` and the requests go to the model they name (a transcription's form field
  `model`; the realtime websocket's `?model=`), or without a name to the one model loaded; `?autoload=false` does not
  load it.

`--models-preset FILE` sets options per model and adds models from elsewhere, in llama-server's INI format:

```ini
[*]                                        ; every model
ctx-size = 8192

[openbmb/MiniCPM-V-4.7-1B-gguf:Q4_K_M]      ; one model, by its name
mmproj = openbmb/MiniCPM-V-4.7-1B-gguf/mmproj-model-f16-4x.gguf
max-slices = 36
load-on-startup = true
chat-template-file = templates/qwen-chatml.jinja

[my-llama]                                 ; a separate model, from anywhere
model = /path/to/Llama-3.2-3B-Instruct-Q4_K_M.gguf
alias = llama
```

Keys are the options' long names without dashes (`ctx-size`), their short ones (`c`) or their environment variables
(`ARTLITE_ARG_CTX_SIZE`); switches take `true` or `false` (`no-prefill = true`, `warmup = false`), and a relative path
(`chat-template-file`) is the working directory's, as on the command line. An empty `mmproj` turns a vision encoder
off, and `mmproj` and `spec-draft-model` (a drafter's file) are found as `model` is; `alias` adds names
(comma-separated), `load-on-startup` loads the model when the server starts. A model's option comes from the command
line, else its section, else `[*]`.

### Image models

A diffusers directory of [MOSS-Image](models/moss-image.md) or [Stable Diffusion 1.5](models/sd15.md) in the models
directory is one model, named by its path (`OpenMOSS-Team/MOSS-Image-SFT`) and by its directory's name
(`MOSS-Image-SFT`) when no other model has it. Its components (`transformer/`, `text_encoder/`, ...) are not listed,
also when they are links elsewhere, such as a `text_encoder/` that two pipelines share. A pipeline Artlite does not run
is skipped with a log line.

The image models take the [image APIs](#images)' requests:

- `POST /v1/images/generations` goes to its `model`; without one, to the image model loaded, or to the only one.
- `POST /sdapi/v1/txt2img` goes to `override_settings.sd_model_checkpoint`, else to the checkpoint of the last `POST
  /sdapi/v1/options`, else to the only image model. With several and none selected it is a 400.
- `GET /sdapi/v1/sd-models`, `/sdapi/v1/samplers`, `/sdapi/v1/schedulers` and `/sdapi/v1/options` are answered without
  loading a model, and `/sdapi/v1/progress` reports the running image request.

A chat route with an image model's name, or `/v1/images/generations` with another model's, answers 501 without loading
it; a `sd_model_checkpoint` that names no image model is a 400. The web chat's model picker lists the image models too,
but cannot chat with them: once one is loaded, it leaves it out.

An image model is a model like the others: it loads when a request asks for it, and counts towards `--models-max`. It
holds much memory, ~17 GB for MOSS-Image (19 GB at 2048 x 2048: [memory](models/moss-image.md#speed-and-memory-strix-halo))
and ~5 GB for Stable Diffusion 1.5. With `--models-max 1` (the default), a chat request unloads the image model and an
image request the chat model, and each change loads again (MOSS-Image: ~8 s with its files in the page cache, and its
first image of each size builds that size's programs again). `--models-max 2` keeps both, if the RAM holds both.

A preset's section of an image model takes `seed`, `text-encoder` and `lora` (files, found as `model` is), `verbose`,
`alias` and `load-on-startup`. Another option in it makes its load fail; the command line's and `[*]`'s other options
are for the other models only. A section of its own gives the model with LoRAs a name of its own:

```ini
[OpenMOSS-Team/MOSS-Image-SFT]
alias = moss
text-encoder = lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf

[moss-4-steps]
model = OpenMOSS-Team/MOSS-Image-SFT
lora = akhaliq/MOSS-Image-SFT-4-steps/moss_image_sft_4step_v2.0.safetensors
```

The steps and the guidance are each request's: with this step-distilled LoRA a request also sends `"steps": 4` and
`"cfg_scale": 1`.

### A side model beside a chat model

An embedding, rerank or decision model can serve beside a chat model in a separate process: use a preset that loads
both when the server starts, and `--models-max 2`.

```ini
[chat]
model = MaziyarPanahi/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct.Q3_K_M.gguf
ctx-size = 32768
load-on-startup = true

[embed]
model = Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf
embedding = true
ctx-size = 8192
load-on-startup = true
```

```bash
artlite-server --models-preset side.ini --models-max 2
curl http://127.0.0.1:8080/v1/embeddings -H "Content-Type: application/json" -d '{"model": "embed", "input": "a text"}'
```

The two take turns on the NPU dispatch by dispatch. A side request waits for the chat model's running decode step
(~31 ms on Llama 3.2 3B) or for the running piece of its prompt: while another model is loaded, a long prompt runs in
pieces of ~0.05 s (whole layers) and queues none ahead. The chat model's next step waits for the side request, and
reloads its code pages after it (2.4 ms on Llama's Q3_K_M). When both keep the NPU busy (an indexing burst during a
chat), each gets about half of it. Through the server, HTTP included (Llama 3.2 3B Q3_K_M with d3-lite or
Qwen3-Embedding-0.6B):

| side request | alone | during the chat's decode, p50 / p95 | during its 32K prompt, p50 / p95 |
|---|---|---|---|
| d3-lite, a 99-token question | 32-35 ms | 52 / 67 ms | 91 / 115 ms |
| Qwen3-Embedding-0.6B, a 30-token query | 25-27 ms | 43 / 60 ms | 62 / 115 ms |

A longer side request (a 430-token passage, a batch of texts) also runs in pieces, with the chat's dispatches between
them. One side request per chat turn (a decision or a retrieval query per user message) leaves the chat's decode speed
and its 32K TTFT unchanged from running alone; back-to-back side requests halve its decode speed while they
last (and take about twice as long as alone). Each process holds separate weights, caches and prompt cache (Llama 3.2
3B Q3_K_M at 32768 positions takes ~7 GB with its prompt cache in use, the 0.6B ~2.5 GB, d3-lite ~2 GB, and the process
kept started ahead 0.4 GB). In router mode, each process's default prompt cache gets its share of the RAM (the
`--cache-ram` default divided by `--models-max`), and a non-causal decision model's (d3) holds nothing.

## Options

Each option also reads `ARTLITE_ARG_<NAME>`, the long option's name in upper case with dashes as underscores
(`ARTLITE_ARG_CTX_SIZE=65536`); the command line overrides it. `artlite-server --help` lists every variable.

| option | |
|---|---|
| `-m FILE`, `--model` | the GGUF file or Hugging Face checkpoint directory (as [artlite-cli](cli.md)'s `-m`), or an image model's diffusers directory ([Images](#images)); without: router mode |
| `-a NAME`, `--alias` | the model's id in the API (default: the file or directory name) |

Router mode (without `-m`):

| option | |
|---|---|
| `--models-dir DIR` | serve the models of this directory (default: `ARTLITE_MODELS_DIR`, `~/.artlite/models`) |
| `--models-preset FILE` | models' options and more models ([above](#several-models-router-mode)) |
| `--models-max N` | models loaded at a time, 0: any number (default 1) |
| `--models-autoload`, `--no-models-autoload` | a request loads the model it names (default on; a request's `?autoload=false`: not) |

Server:

| option | |
|---|---|
| `--host`, `--port` | the address to listen on (default 127.0.0.1:8080) |
| `--api-key KEYS`, `--api-key-file FILE` | keys clients must send (`Authorization: Bearer` or `X-Api-Key`; on `/sdapi/` routes also Basic, [Images](#images)): comma-separated, or one per line in a file (`#` starts a comment) |
| `--cors-origins LIST` | origins allowed by CORS, comma-separated (default `*`) |
| `--path DIR`, `--no-ui` | serve the web UI from this directory; no web UI |
| `-to S`, `--timeout` | seconds an idle connection is kept open (default 3600) |
| `--sse-ping-interval S` | seconds between pings while a stream waits for the NPU (default 30) |
| `--slots`, `--no-slots` | the `/slots` endpoint (default on) |

Generation:

| option | |
|---|---|
| `-c N`, `--ctx-size` | KV cache positions (default 0: 32768, at most the model's context) |
| `-n N`, `--n-predict` | tokens to generate when a request does not say (default -1: until an end-of-sequence token or a full KV cache) |
| `-np N`, `--parallel` | requests at a time (default 1): [Llama 3.x, Qwen3, Gemma 4, Flint, Inkling 2, gpt-oss, LFM3, Spark-X, the 9B / 27B Qwen models, MiniCPM-V and MiniCPM5](#several-requests-at-a-time) generate for N at once, each with KV caches of `-c` positions; another model serves one at a time |
| `--cache-prompt`, `--no-cache-prompt` | continue from the prefix a prompt shares with the cached tokens (default on) |
| `--cache-answer`, `--no-cache-answer` | while no request waits, run the last chat answer again where the next request will render it otherwise than the cached tokens ([above](#requests); default on) |
| `-cram N`, `--cache-ram` | MiB of host RAM for the prompt cache: the conversations it saves and the checkpoints (default 8192, at most half of the RAM still available once the model is loaded, in router mode that over `--models-max`; -1: no limit, 0: none saved) |
| `-ctxcp N`, `--ctx-checkpoints` | checkpoints per conversation at most (Qwen3.5 / 3.6 / 3.8, Occamy, MiniCPM-V, LFM3, Inkling 2, Spark-X, Flint and gpt-oss past 16384 positions; default 32) |
| `--lookup`, `--no-lookup` | draft tokens from the prompt in the generation's steps ([artlite-cli](cli.md#text)'s; default on) |
| `--spec-type auto\|none\|draft-mtp\|draft-dflash\|draft-dspark`, `-md FILE`, `--spec-draft-model`, `--model-draft` | the model's drafter, as [artlite-cli](cli.md)'s (default `auto`: the one found by its file name) |
| `--spec-draft-n-max N` | draft tokens per step at most, as [artlite-cli](cli.md)'s; a request's `speculative.n_max` lowers it for its generation |
| `--moe-slots N` | an MoE model's experts per layer in the weights on the NPU, as [artlite-cli](cli.md#text)'s (default: all of them where the free memory holds them, else the most it holds) |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--repeat-last-n`, `--presence-penalty`, `--frequency-penalty` | sampling defaults (default: the model's), as [artlite-cli](cli.md)'s |
| `-s SEED`, `--seed` | sampling seed, or an image model's noise seed (default -1: random per request) |
| `-rea on\|off\|auto`, `--reasoning` | let a model with a thinking mode think first (auto: when it has one; default off); a request's `chat_template_kwargs.enable_thinking` and the UI's toggle override it |
| `--reasoning-format auto\|deepseek\|none` | thoughts in `reasoning_content` (auto, deepseek) or in `content` (none: but beside a constrained answer, [Structured output](#structured-output)) (default auto); a request's `reasoning_format` overrides it |
| `--reasoning-preserve`, `--no-reasoning-preserve` | earlier answers keep their thoughts in the prompt where the template can (the templates' `preserve_thinking`; default on); a request's `chat_template_kwargs.preserve_reasoning` (or `preserve_thinking`) overrides it |
| `--reasoning-effort LEVEL` | the chat template's `reasoning_effort` (Qwen3.8: `xhigh`, `medium`, `low`; Spark-X: `high`, `low`; default `default`: the template's own); a request's `reasoning_effort` overrides it |
| `--reasoning-budget N` | a thought's tokens at most, then its end is written for the model (-1: any, 0: at once; default -1); a request's `reasoning_budget_tokens` or `thinking_budget_tokens` overrides it ([API](#api)) |
| `--reasoning-budget-message MESSAGE` | text written before the thought's forced end (default none) |
| `--prefill-assistant`, `--no-prefill-assistant` | a conversation that ends with an assistant's message continues it (default on) |
| `--chat-template-kwargs JSON` | chat template variables, under each request's own: `enable_thinking`, `preserve_reasoning`, and any other the template reads (`reasoning_effort`, Llama 3.1's `tools_in_user_message`, ...) |
| `--chat-template JINJA_TEMPLATE`, `--chat-template-file FILE` | a Jinja chat template, or a file holding one, in place of the model file's (`tokenizer.chat_template`), [below](#chat-template) |
| `--prompt-hints on\|off` | with a `tool_choice` that takes tools away (`none`, `allowed_tools`) tell the model so, at the end of the last message ([API](#api); default on); a request's `prompt_hints` overrides it |
| `--chat-input-special`, `--no-chat-input-special` | the text of a control token (`<\|im_end\|>`) in a message, a tool's result or a tool is the token (default on, llama-server's), or stays text ([below](#chat-template)); no protection against prompt injection |
| `--jinja` | accepted and ignored: chat templates always render with Jinja (llama-server's switch to them) |
| `--grammar GRAMMAR`, `--grammar-file FILE` | a GBNF grammar (Lark after `%llguidance`) that the answers follow when a request sets no constraint itself and has no tools ([Structured output](#structured-output)) |
| `-j SCHEMA`, `--json-schema`; `-jf FILE`, `--json-schema-file` | a JSON schema the same (`{}`: any JSON object); beside a request's tools, the answer that is no call |

NPU:

| option | |
|---|---|
| `--no-prefill` | run prompts as decode steps |
| `--kv-k single\|hilo` | the KV cache's K precision (Llama, Qwen3, Gemma 4, LFM3, Flint, MiniCPM5, Inkling 2, gpt-oss, MOSS), as [artlite-cli](cli.md)'s |
| `--warmup`, `--no-warmup` | run one token after loading, then build the decode steps' programs ahead (default on) |

Embeddings and rerank ([above](#embeddings-and-rerank)):

| option | |
|---|---|
| `--embedding`, `--embeddings` | the embedding routes |
| `--pooling none\|mean\|cls\|last\|rank` | the embeddings' pooling (default: the model file's) |
| `--rerank`, `--reranking` | the rerank routes and `/classify`: `--embedding` with pooling `rank` (a file with a classifier head) |
| `--embd-normalize N` | the embeddings' normalization: -1 none, 0 the largest magnitude to 32760, 2 Euclidean, any other p the p-norm (default 2; a request's `embd_normalize` overrides it) |

Images:

| option | |
|---|---|
| `--mmproj FILE` | the vision or speech encoder's file (Qwen3.5 / 3.6 / 3.8: `mmproj-<model>-BF16.gguf`; Qwen4: `mmproj-BF16.gguf`; MiniCPM-V 4.7: `mmproj-model-f16.gguf`; LFM3-VL-2B: `mmproj-LFM3-VL-2B-BF16.gguf`; Inkling 2 Mini: `mmproj-F16.gguf`; d3: `mmproj-vllm-d3-lite-Q8_0.gguf`; d1-2B: `mmproj-d1-2B-Q8_0.gguf`; LFM3-Audio-2B: `mmproj-LFM3-Audio-2B-Q8_0.gguf`): images in chat messages ([models](models/qwen35.md#images-qwen35--36--38-qwen4)), pictures in decision requests ([Decisions](#decisions)), audio ([Speech](#speech)) |
| `--media-allow-private-urls` | an `image_url` may lead to this machine or its network (default: public addresses only) |
| `--image-min-tokens N`, `--image-max-tokens N` | an image's tokens of 32 x 32 pixels at least / at most (Qwen3-VL's and LFM3-VL's mmproj; default the mmproj's limits where it has them, d3's 64 / 1600, else 8 / 4096 for Qwen3-VL, 64 / 4096 for LFM3-VL, where llama.cpp stops at 2116 by default; d1-2B and d1-Omni-2B first downscale a picture above 1638400 pixels, their mmproj's `image_input_max_pixels`); Inkling 2's mmproj: tokens of 40 x 40 pixels at most, default 4096 (a larger image resized) |
| `--max-slices N` | an image's slices at most (MiniCPM-V; default: the mmproj's, 9; the model card uses 36) |

Image generation ([above](#images)):

| option | |
|---|---|
| `--text-encoder FILE` | a Qwen3.5-9B GGUF file as MOSS-Image's text encoder (default: its `text_encoder/`), as [artlite-cli](cli.md#images)'s |
| `--lora FILE[:SCALE],...`, `--lora-scaled` | LoRA files merged into MOSS-Image's DiT at the load ([LoRAs](models/moss-image.md#loras)) |

Logging:

| option | |
|---|---|
| `-v`, `--verbose` | debug messages and every HTTP request |
| `--log-file FILE` | also write the log to this file |
