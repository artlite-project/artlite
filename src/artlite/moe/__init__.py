"""Mixture-of-experts layers, model-independent (the routing on the decode overlay's cores is ``decode.route``): in the
prefill ``prefill`` (an MoE block of a chunk: ``gemm``, the router and the shared expert; ``plan``, the host's routing
and the experts' chunks; ``expert_gemm`` and ``gather``, the work-list operators; ``ctl``, their control streams); on
the decode overlay the steps' transfers (``steps``), the expert pool (``pool``) and its steps' waits for the host
(``mailbox``)."""
