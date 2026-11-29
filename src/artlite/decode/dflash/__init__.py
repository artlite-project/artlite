"""The block drafters on a separate decode design (``core``: DFlash2's conv core or DSpine's residual core, the attention core;
``overlay``: the drafter's dispatches beside its model's overlay, ``DFlashOverlay`` and ``DSpineOverlay``; ``image``: their weights;
``host``: DFlash2's selector, DSpine's lattice); their prompt rows in the model's chunk prefill: ``prefill.dflash``."""
