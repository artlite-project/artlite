// Kernel helpers shared by the operators' templates (namespace al), a header per subject.
//
// Included by operators.h, so every kernel gets them through the precompiled header, and a fused
// ELF (one translation unit for all its operators) has one copy. Everything is inline: a helper
// costs nothing unless a kernel calls it.
#pragma once

#include "attn.h"
#include "fp32.h"
#include "intmac.h"
#include "mem.h"
#include "panels.h"
#include "shuffles.h"
