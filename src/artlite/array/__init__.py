"""The compiler of the array designs: from a design's text (``model``) and its kernels' object to what the NPU runs.

``build.build`` drives the stages: ``lower`` (FIFOs to buffers, locks and DMA programs), ``route`` (streams to stream
switches), ``cores`` + ``link`` (the cores' control code as one C++ file, a program per distinct core), ``alloc``
(addresses), ``config`` and ``sequence`` (the array's configuration and the runtime sequences as operations: ``ops``),
``pdi`` and ``elf`` (the files). Designs are written with ``artlite.iron``."""
