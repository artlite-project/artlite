"""Qwen3.5 / 3.6 / 3.8 and Qwen4 on the NPU (GGUF architectures ``qwen35``, ``qwen35moe``: Gated DeltaNet and
full-attention layers): ``qwen`` (the model; images through ``models.qwen3vl`` and ``models.minicpmv``; its tokenizer
``models.tokenizer``); on the decode overlay (``artlite.decode``) the weight image (``image``), the decode design
(``decode``, its GDN core ``gdn``, ``gdn_math``; the attention core ``artlite.decode.attn256``), its host side
(``overlay``, ``steps``, ``words``, the GDN layers' transfers ``gdn_steps``, their lazy commit ``cursor``, the conv
states ``conv_state``, a PARO checkpoint's ``paro_steps``), the MTP drafter (``draft``, its bookkeeping ``drafting``)
and the prefill (``prefill``, Qwen4's ``prefill_hc``, its operators ``gdn_prefill``, ``draft_prefill``; the attention
``artlite.prefill.attn256``)."""
