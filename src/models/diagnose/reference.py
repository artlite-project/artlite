"""Strix Halo's numbers from the same diagnosis: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, 8 x
16 GB LPDDR5 8000 MT/s, Linux 7.3.5-gentoo-dist-bin, amdxdna_accel_driver 0.19.0, firmware 1.1.2.65,
platform profile performance, the fabric clock held at its top, plugged in (artlite-probe --diagnose)."""

from . import Json

HALO: Json = {
    "dma": {
        "2 MB": {
            "DDR read, 1 channel (GB/s)": 13.9,
            "DDR read, 1 shim: 2 channels": 27.1,
            "DDR read, 8 shims: 16 channels": 56.7,
            "DDR read, 8 shims: 1 channel each": 56.5,
            "DDR write, 16 channels": 57.5,
            "DDR read 8 + write 8 channels": 75.9,
            "gather 256 B rows 64 KB apart, 16 channels": 15.7,
            "gather 512 B rows 64 KB apart": 30.9,
            "gather 1 KB rows 64 KB apart": 56.7,
            "gather 256 B rows 64 KB + 256 B apart": 56.8,
            "write 128 B rows 64 KB + 128 B apart, 16 channels": 57.1,
            "write 132 B rows 64 KB + 132 B apart": 41.3,
            "DDR read, 16 channels, regions at other 2 MB-page offsets": 56.8,
            "DDR write, 16 channels, regions at other 2 MB-page offsets": 57.5,
            "DDR read 8 + write 8, regions at other 2 MB-page offsets": 76.0,
            "write 576 B rows 64 KB + 576 B apart (whole lines)": 57.6,
            "write 132 B rows, regions at other 2 MB-page offsets": 41.3,
            "read 2 KB rows 9280 B apart (Q4_K weight slices)": 57.0
        },
        "4 KB": {
            "DDR read, 1 channel (GB/s)": 13.8,
            "DDR read, 1 shim: 2 channels": 26.8,
            "DDR read, 8 shims: 16 channels": 56.8,
            "DDR read, 8 shims: 1 channel each": 56.5,
            "DDR write, 16 channels": 57.2,
            "DDR read 8 + write 8 channels": 75.9,
            "gather 256 B rows 64 KB apart, 16 channels": 15.6,
            "gather 512 B rows 64 KB apart": 31.0,
            "gather 1 KB rows 64 KB apart": 56.9,
            "gather 256 B rows 64 KB + 256 B apart": 29.3,
            "write 128 B rows 64 KB + 128 B apart, 16 channels": 12.3,
            "write 132 B rows 64 KB + 132 B apart": 12.4,
            "DDR read, 16 channels, regions at other 2 MB-page offsets": 56.8,
            "DDR write, 16 channels, regions at other 2 MB-page offsets": 57.5,
            "DDR read 8 + write 8, regions at other 2 MB-page offsets": 76.1,
            "write 576 B rows 64 KB + 576 B apart (whole lines)": 34.0,
            "write 132 B rows, regions at other 2 MB-page offsets": 13.0,
            "read 2 KB rows 9280 B apart (Q4_K weight slices)": 57.0
        }
    },
    "control": {
        "noop (ns per op)": 42.4,
        "noop (ns per byte)": 10.6,
        "write32 (ns per op)": 62.8,
        "write32 (ns per byte)": 2.6,
        "blockwrite 1 KB (ns per op)": 1121,
        "blockwrite 1 KB (ns per byte)": 1.1,
        "64 B DMA task + wait (ns per op)": 2151,
        "64 B DMA tasks of 8 columns + one wait (ns per op)": 603,
        "NOP dispatch, blocking (us)": 48.5,
        "NOP dispatches, 1 queued (per s)": 55634,
        "NOP dispatches, 3 queued (per s)": 55641,
        "array clock (MHz)": 1810,
        "dispatch round trip (us)": 58.0,
        "array clock, 32 cores of MMULs (MHz)": 1804,
        "array clock, 32 cores of MMULs, a busy CPU (MHz)": 1807
    },
    "pp1024": {
        "V0: 2 MB pages, whole lines": 10153,
        "V1: 4 KB pages, whole lines": 10090,
        "V2: 2 MB pages, partial lines": 10095,
        "V3: 4 KB pages, partial lines": 10080,
        "V4: V0 with a busy CPU": 10194,
        "V5: V0 at the calibrated paces": 10103
    },
    "kinds": {
        "whole program": 92.9,
        "GemmQOperator Q4_K 2048x2304": 5.1,
        "GemmQOperator Q4_K 2048x8192": 35.2,
        "GemmQOperator Q4_K 4096x2304": 9.5,
        "GemmQdOperator Q6_K 2048x2304": 14.0,
        "GroupAttnOperator": 5.5,
        "PrefillNormOperator": 9.3,
        "PrepOperator": 3.1,
        "gemm qkv Q4_K 2048x3584": 8.1,
        "gemm qkv Q6_K 2048x3584": 2.2
    },
    "design_switch_us": 39.3,
    "pace_ms": {
        "0": 35.2,
        "1": 40.0,
        "2": 43.4,
        "3": 47.1,
        "4": 53.1,
        "5": 61.4,
        "6": 71.5,
        "7": 87.9
    },
    "xrt_validate": {
        "exit": 0,
        "gemm_tops": "51.3",
        "latency_us": "55.0",
        "throughput_ops": "95230.0",
        "power_mode": "default"
    }
}
