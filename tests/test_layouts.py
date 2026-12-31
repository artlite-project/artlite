"""The word layouts of the decode overlay, its models' cores and the vision core (host only): importing them runs their
checks (``operators.words``: bounds, overlaps, flag bits), their kernel constants compose per design, and the kernel
templates find every constant they name."""

import glob
import os
import re

import pytest
from jinja2 import meta

from artlite.decode import attn as decode_attn
from artlite.decode import attn256, protocol
from artlite.decode.dflash import core as dflash_core
from artlite.operators import templating
from artlite.operators.words import LayoutError
from artlite.vision import core as vision_core
from models.lfm import conv as lfm_conv
from models.qwen35 import gdn, words

# the layout names a template may use: the words, flags and values of the layouts (their prefixes)
_NAMES = re.compile(r"(M|F|S|B|K|C|A|G|V|MG|E|O|ST|DW|DW1|REC|ROLE)_[A-Z0-9_]+")
# what the renderers pass besides the layouts' constants (sizes and addresses of the design, not words)
_EXPLICIT = {"C_LEN", "C_BYTES", "B_G4", "B_G8", "B_TWO", "V_NORM", "REC_K", "REC_V", "A_HI", "A_OBJ", "L_DONE",
             "L_HDONE", "L_HRDY", "H_AB", "H_DN", "H_PRM"}


def _templates() -> dict[str, dict[str, int]]:
    """Template file -> the constants its renderers pass from the layouts."""
    root = os.path.dirname(os.path.dirname(templating.__file__))
    # (the decode design's template and the parts it includes)
    design = protocol.consts(rpost=True) | protocol.consts(ink=True) | protocol.consts(hc=True) | protocol.consts(bias=True)
    out = {f"artlite/decode/{os.path.basename(path)}": design
           for path in glob.glob(os.path.join(root, "decode", "design*.cc.jinja"))}
    out |= {
        "artlite/decode/attn.cc.jinja": decode_attn.consts(ink=True),
        "artlite/decode/gemv.cc.jinja": {},
        "models/lfm/conv.cc.jinja": lfm_conv.STATE.consts() | decode_attn.consts(),
        "artlite/vision/core.cc.jinja": vision_core.consts(),
    }
    out |= {f"artlite/decode/{t}": attn256.consts() for t in ("attn256.cc.jinja", "attn256.main.cc.jinja",
                                                              "attn256.main_one.cc.jinja", "attn256.one.cc.jinja")}
    out |= {f"artlite/decode/dflash/{t}": dflash_core.consts() for t in ("core.att.cc.jinja", "core.conv.cc.jinja",
                                                                                   "core.res.cc.jinja")}
    for path in glob.glob(os.path.join(os.path.dirname(root), "models", "qwen35", "gdn*.jinja")):
        out[f"models/qwen35/{os.path.basename(path)}"] = gdn.consts()
    return out


@pytest.mark.parametrize("name", sorted(_templates()))
def test_template_names_are_declared(name: str) -> None:
    have = _templates()[name]
    used = {v for v in meta.find_undeclared_variables(templating.JINJA_ENV.parse(templating.source(name)))
            if _NAMES.fullmatch(v)}
    assert not used - set(have) - _EXPLICIT, f"{name}: {sorted(used - set(have) - _EXPLICIT)} are declared nowhere"


def test_decode_design_words() -> None:
    c = protocol.consts()
    # (the X metadata's header and the kinds' words: the values the kernels and the host agree on)
    assert [protocol.M_FLAGS, protocol.M_SKIP, protocol.M_SLOT, protocol.M_MODEL] == [0, 20, 23, 24]
    assert c["M_TOK_NG"] == 48 and c["M_RBASE"] == 50 and c["S_SG"] == 48 and c["C_KIND"] == 4
    # (a design takes each flag bit once, whichever model's kinds it composes)
    for kinds in ((words.GDN_IN, words.FLAGS, attn256.ATT, attn256.FLAGS), (dflash_core.CONV, dflash_core.ATT, attn256.FLAGS)):
        protocol.XMETA.consts(protocol.PHASE, protocol.TOKEN, protocol.MOE, *kinds)
    protocol.XMETA.consts(protocol.PHASE, protocol.TOKEN, protocol.MOE, decode_attn.ATT, decode_attn.TOKEN_ATT,
                          lfm_conv.CONV, lfm_conv.CONV_TOKEN)
    protocol.XMETA.consts(protocol.PHASE, protocol.TOKEN, protocol.MOE, decode_attn.ATT, decode_attn.TOKEN_ATT,
                          protocol.RPOST)  # (a PARO Gemma's)


def test_two_attention_flags_never_meet() -> None:
    """The attention cores of the shared design (``decode.attn``) and the head_dim-256 one (``decode.attn256``) name a
    different bit F_ATT."""
    assert decode_attn.F_ATT != attn256.F_ATT
    with pytest.raises(LayoutError, match="F_ATT is"):
        protocol.XMETA.consts(decode_attn.ATT, attn256.FLAGS)


def test_state_words_of_exclusive_features() -> None:
    protocol.STATE.together(protocol.POST_STATE, protocol.TOK_STATE)
    with pytest.raises(LayoutError, match="never meet"):
        protocol.STATE.together(protocol.POST_STATE, protocol.MOE_STATE)
    with pytest.raises(LayoutError, match="never meet"):
        protocol.STATE.together(protocol.TOK_STATE, attn256.GATES)  # (the gates take the token objects' words)
    protocol.STATE.together(protocol.POST_STATE, attn256.GATES)


def test_vision_command_regions() -> None:
    k = vision_core
    assert k.C_CALLS == k.C_MASKS + k.MASK_BYTES // 4 and k.C_PATS == k.C_CALLS + k.CALL * k.NCALL
    assert k.C_PHASE + 24 == k.C_CALLS + k.CONV_WORDS <= k.CMD_WORDS
    assert k.C_KMASK[0] + 64 <= k.C_WALKS and k.C_KMASK[1] + 64 <= k.CMD_WORDS
