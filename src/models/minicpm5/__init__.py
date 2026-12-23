"""MiniCPM5: the MoE model (GGUF architecture ``minicpm5_moe``: MiniCPM5-15B-A2.5B; ``minicpm5``, its overlay, image and
prefill beside it), the dense 1B and 2B (architecture ``llama``, on ``models.llama``'s overlay and prefill: ``dense``)
and the host side they share (``chat``: GPT-2 BPE, pre-tokenizer ``minicpm5``; ChatML turns, tool calls as XML:
``server.tools``)."""
