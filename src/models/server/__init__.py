"""artlite-server: an OpenAI-compatible HTTP server and web chat for GGUF models on the NPU, as llama.cpp's
``llama-server`` (its options and the subset of its API that applies), for trying models more conveniently than
``artlite-cli``: one model, or the models of a directory (router mode: ``router``). It also serves image pipelines
(MOSS-Image, Stable Diffusion 1.5) through OpenAI's images API and AUTOMATIC1111's:

    artlite-server -m ggml-org/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_0.gguf    # then http://127.0.0.1:8080
    artlite-server -m OpenMOSS-Team/MOSS-Image-SFT                             # an image model: the API alone
    artlite-server                                                            # the models directory's models

Modules: ``cli_options`` (the command line's option table), ``main`` (one model's server: its engine, uvicorn, the
shutdown), ``process`` (uvicorn's server and socket, the log), ``api`` (the FastAPI app) over ``context`` (what the
routes share: ``ApiContext``), ``prompt`` (a chat request's prompt), ``ahead`` (an answer run ahead of the next
request), ``streaming`` (a job's events as a response, the
server-sent events of each API), ``app_base`` (the app's errors, API keys, the cancelling response), ``errors``, and the
route groups ``routes_status``, ``routes_chat``, ``routes_audio``, ``routes_agents``, ``routes_completion``,
``routes_utility``, ``routes_readouts`` (embeddings, rerank, classify), ``routes_decisions`` (``/v1/systemone``: the
decision model's answers are ``decisions``), ``speech`` (speech output), ``realtime`` and ``conversation`` (the
realtime websocket); ``agents`` (Anthropic's Messages and OpenAI's Responses APIs: their requests as chat completions,
their responses and streams, the stored responses), ``engine`` (the NPU worker) with ``generation`` (one job's run),
``jobs`` (its work and events, timings) and ``textflow`` (stop strings, the reasoning split), ``cache`` (the prompt
cache), ``tools`` (tool calls: a template's syntax, the parsers of generated calls, the mask of their names), ``ui``
(llama.cpp's prebuilt web UI, pinned by build and sha256; MIT license, copyright The ggml authors); an image model:
``image_api`` (its app) over ``image_engine`` (its NPU worker); router mode:
``router`` (a model server process per model, loads and unloads, the proxy), ``child`` (a model server under the
router), ``catalog`` (the directory's models, their ids, presets).

What follows is one GGUF model's server (router mode runs one per loaded model; an image model's server: ``image_api``
and ``image_engine``).

Threads: uvicorn's event loop serves HTTP; one worker thread (``engine.Engine``) owns the model and makes every NPU
call. It opens and loads the model after the server starts - until then the API answers 503 ``Loading model``, which
the UI retries - and runs the requests one at a time in arrival order (the NPU runs one sequence; ``-np`` is 1): a
waiting request gets SSE pings. A request's events cross to the event loop through ``loop.call_soon_threadsafe``;
each dispatch releases the GIL, so the loop keeps serving while a step or a prompt chunk runs. Tokenizing a prompt
runs in a thread of the event loop's pool.

The prompt cache (``cache``): the KV caches keep the tokens of the last request (its prompt and the generated tokens
that ran), host RAM the conversations before it (``--cache-ram``: their KV records and states) and, for the recurrent
models, checkpoints of their states (``--ctx-checkpoints``: the Qwen hybrids' Gated DeltaNet states, LFM3's conv
histories), which cannot go back. A request continues from what keeps the most of its prompt - the device's
conversation (to the prefill's cache group where a chunk can start, ``NpuModel.rewind``; a recurrent model: its end or
a checkpoint), a conversation copied back from RAM - and runs the rest: a
chat's next turn runs only its new messages, an agent's subagents and side requests do not cost its main conversation
its cache. The earlier answers keep their thoughts (``--reasoning-preserve``: the templates' ``preserve_thinking``,
Qwen3.6's, Gemma 4's and LFM3's), so a turn extends the last one; where the next prompt renders an answer otherwise (its
client does not send the thought back, its template drops it), the server runs the answer in that form while no request
waits (``ahead``, ``--cache-answer``). ``cache_prompt: false`` starts from an empty cache.

Cancelling: a client that goes away, the UI's Stop (``DELETE /v1/stream?conv_id=``, matched by the chat request's
``X-Conversation-Id``) and the shutdown stop the request at its next token or prompt chunk, or, of a model whose chunks
take seconds (Inkling 2), between two dispatches inside the chunk where that drops no more finished tokens than the chunk
holds (``generation.Generation._halt``); a dispatch is never interrupted (one stays under the driver's 2 s). The client
is looked at while its request waits for the worker (``app_base.attended``): readouts and decisions stop between two
chunks (``jobs.Call.check``), speech at its next frame. A thought
ends early at its budget (llama-server's reasoning budget) or on ``/v1/chat/completions/control``'s ``reasoning_end``
(the UI's), its end forced as a forced call's opener is.

The API (llama-server's shapes): ``/v1/chat/completions`` (streamed or not, ``reasoning_content``, tool calls,
``timings``, ``prompt_progress``, ``usage``; ``/v1/chat/completions/input_tokens``), ``/v1/completions``,
``/completion``, ``/v1/models``, ``/props``, ``/health``, ``/slots``, ``/tokenize``, ``/detokenize``,
``/apply-template``. Sampling is the model's (penalties,
temperature, top-k, top-p, min-p); the sampler fields the NPU path does not have (DRY, XTC, typical-p, mirostat, ...)
are accepted and ignored, logged when not neutral. Tool calls: ``tools`` (the template's syntax and the parsers of
the generated calls); the engine parses them after the thoughts, and their names are masked to the functions' as the
tokens are sampled. Agent clients: ``/v1/messages`` and ``/v1/messages/count_tokens`` (Anthropic's: Claude Code),
``/v1/responses`` and ``/v1/responses/input_tokens`` (OpenAI's: Codex), on the same jobs; embeddings, reranking and
classification (``--embedding``, ``--rerank``), ``/v1/systemone``, speech and realtime sessions where the model has
them.
Not provided: infill, ``/metrics``, LoRA, resumable streams.
"""
