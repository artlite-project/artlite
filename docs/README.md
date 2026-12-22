# Artlite documentation

| | |
|---|---|
| [Installation](install.md) | hardware, driver, build, models directory, troubleshooting |
| [artlite-cli](cli.md) | text, images and transcriptions from the command line |
| [artlite-server](server.md) | the OpenAI- and Anthropic-compatible server and web chat; a backend for coding agents |
| [artlite-bench](bench.md) | prompt and generation speeds, as llama-bench |
| [artlite-probe](probe.md) | the NPU's clock, dispatch round trip and DRAM rates, next to Strix Halo's |
| [artlite-cache](install.md#build-cache) | the build cache's toolchain directories, sizes and cleaning |
| [Models](models/README.md) | tested files and how each model runs on the NPU: [Llama 3](models/llama3.md), [Gemma 4](models/gemma4.md), [Qwen3.5 / 3.6 / 3.8](models/qwen35.md), [Qwen4](models/qwen4.md), [LFM3 (also images, speech)](models/lfm3.md), [MOSS-Transcribe-Diarize (speech)](models/moss.md), [MOSS-Image](models/moss-image.md), [Stable Diffusion 1.5](models/sd15.md) |
| [Benchmark methodology](methodology.md) | how the charts are measured: test system, files, other runtimes |
| [Where the NPU fits](npu-vs-igpu.md) | bandwidth and power against the iGPU, workloads |
| [Design](design.md) | runtime layers, C++ and Python API, kernel compilation, error handling, driver behaviour |
| [Universal programs](paging.md) | code pages: cores that load their own code, compared with classic designs |
| [Development](development.md) | tests, operators, NPU pitfalls, kernel tools, checking a change, environment variables, skills, references |
| [Code map](code-map.md) | where the code lives, module by module; how the models run on the NPU |

The figures are generated: `charts.py` draws the performance charts from `data/` into `images/charts/`,
`design_diagrams.py` the README's and [Design](design.md)'s into `images/design/`, `paging_diagrams.py` those of
[Universal programs](paging.md).
