# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fail-closed structural XLA-HLO FP8 compute verifier for quantization CI.

Distinguishes genuine native FP8 matrix/convolution compute ops (`f8e4m3fn`,
`f8e5m2`) in compiled XLA HLO text (`compiled.as_text()`) from:
  - textual-only FP8 mentions (parameters/casts/constants),
  - elementwise / dequant-only fusions,
  - "fake FP8" fusions whose callee converts FP8 -> BF16 before running a BF16 dot,
  - opaque / unresolved / cyclic fusions and unrecognized FP8 custom-calls
    (strictly fail-closed: NEVER counted as native FP8 compute).

Relies strictly on structural HLO SSA operand types and ROOT-reachable dataflow,
not compiler-version-specific fusion or instruction naming conventions.
"""
from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

_FP8_DTYPES = frozenset({
    "f8e4m3fn",
    "f8e5m2",
    "f8e4m3fnuz",
    "f8e5m2fnuz",
})
_ALL_DTYPE_TOKENS = _FP8_DTYPES | frozenset({
    "bf16",
    "f16",
    "f32",
    "f64",
    "s8",
    "u8",
    "s16",
    "u16",
    "s32",
    "u32",
    "s64",
    "u64",
    "pred",
})
_DTYPE_PATTERN = ("(?:" +
                  "|".join(sorted(_ALL_DTYPE_TOKENS, key=len, reverse=True)) +
                  ")")
_FP8_MENTION_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_FP8_DTYPES, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
_NON_COMPUTE_CUSTOM_CALL_TARGETS = frozenset({
    "sharding",
    "spmdauto",
    "autosharding",
    "spmdfulltoshardshape",
    "spmdshardtofullshape",
    "padtostatic",
    "slicetodynamic",
    "hostoffload",
    "layout",
    "annotate",
    "optimizationbarrier",
    "mark",
    "pin",
    "copy",
    "bitcast",
    "reshape",
    "slice",
    "pad",
})
# Only explicitly allowlisted compute custom-call targets may be counted as
# verified FP8 compute; any other FP8 custom-call (including Pallas
# `tpu_custom_call`) fails closed as opaque unless explicitly allowlisted via
# `extra_compute_custom_calls`.
_COMPUTE_CUSTOM_CALL_TARGETS = frozenset({
    "raggeddot",
})

_COMP_NAME_RE = re.compile(
    r"^(?:ENTRY\s+)?(%?[A-Za-z_][A-Za-z0-9_.\-$]*)\s*\(")
_SHORT_COMP_HEADER_RE = re.compile(
    r"^(?:ENTRY\s+)?(%?[A-Za-z_][A-Za-z0-9_.\-$]*)\s*\{$")
_OP_RE = re.compile(r"^(?:ROOT\s+)?(%?[A-Za-z0-9_.\-$]+)\s*=\s*(.+?)\s+\b"
                    r"(dot|ragged-dot|convolution|fusion|custom-call)\(")
_DEF_TYPE_RE = re.compile(
    rf"^(?:ROOT\s+)?(%?[A-Za-z0-9_.\-$]+)\s*=\s*({_DTYPE_PATTERN})\[",
    flags=re.IGNORECASE,
)
_INST_LHS_RE = re.compile(r"^(?:ROOT\s+)?(%?[A-Za-z0-9_.\-$]+)\s*=")
_INLINE_DTYPE_RE = re.compile(rf"\b({_DTYPE_PATTERN})\[", flags=re.IGNORECASE)


def _strip_hlo_comment(line: str) -> str:
    idx = line.find("//")
    return line if idx == -1 else line[:idx]


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int]:
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1:i], i
    return text[open_idx + 1:], len(text) - 1


def _parse_comp_header(line: str) -> tuple[str, str] | None:
    """Parse HLO computation header supporting both full `(params) -> ret {`
    and short `ENTRY main.3 {` forms."""
    if not line.endswith("{"):
        return None
    m_short = _SHORT_COMP_HEADER_RE.match(line)
    if m_short:
        return m_short.group(1).lstrip("%"), ""
    m = _COMP_NAME_RE.match(line)
    if not m:
        return None
    cname = m.group(1).lstrip("%")
    open_idx = m.end() - 1
    params_str, close_idx = _extract_balanced_parens(line, open_idx)
    if "->" not in line[close_idx + 1:]:
        return None
    return cname, params_str


def _logical_hlo_lines(hlo_text: str) -> list[str]:
    """Join multi-line HLO instructions inside computation bodies cleanly."""
    logical: list[str] = []
    in_comp = False
    buf = ""
    depth = 0

    def _flush():
        nonlocal buf, depth
        if buf.strip():
            logical.append(buf.strip())
        buf = ""
        depth = 0

    for raw in hlo_text.splitlines():
        line = _strip_hlo_comment(raw).strip()
        if not line:
            continue
        if not in_comp:
            if _parse_comp_header(line) is not None:
                in_comp = True
                logical.append(line)
            else:
                logical.append(line)
            continue
        if line == "}" and depth == 0:
            _flush()
            in_comp = False
            logical.append("}")
            continue
        # Start a new instruction when depth == 0, previous line is not a comma
        # continuation, and this line begins a new LHS assignment.
        if (buf and depth == 0 and not buf.rstrip().endswith(",")
                and _INST_LHS_RE.match(line)):
            _flush()
        buf = f"{buf} {line}".strip() if buf else line
        for ch in line:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
    _flush()
    return logical


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_operand_dtypes(operand_str: str,
                            ssa_types: dict[str, str]) -> list[str]:
    dtypes: list[str] = []
    for part in _split_top_level_commas(operand_str):
        m_inline = _INLINE_DTYPE_RE.search(part)
        if m_inline:
            dtypes.append(m_inline.group(1).lower())
            continue
        m_sym = re.search(r"%([A-Za-z0-9_.\-$]+)", part)
        if m_sym:
            sym = m_sym.group(1)
            dt = ssa_types.get(f"%{sym}") or ssa_types.get(sym)
            if dt:
                dtypes.append(dt)
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-$]*",
                        part) and part in ssa_types:
            dtypes.append(ssa_types[part])
    return dtypes


def _rhs_operand_open_paren(rhs: str) -> int:
    """Find the opening '(' of the instruction's operand list, skipping any
    leading tuple return type and tiled layout annotations such as
    `bf16[64,64]{1,0:T(8,128)} dot(%a, %b)` or
    `(f32[8,8]{1,0:T(8,128)}, bf16[8,8]) tuple(%a, %b)`."""
    n = len(rhs)
    i = 0
    while i < n and rhs[i].isspace():
        i += 1
    if i >= n:
        return -1

    # Skip the return type (tuple or shaped array + optional `{layout}`).
    if rhs[i] == "(":
        _, close_idx = _extract_balanced_parens(rhs, i)
        i = close_idx + 1
    else:
        # Walk past dtype, `[dims]`, and `{minor_to_major:T(8,128)...}` until
        # whitespace separates the return type from the opcode.
        brace_depth = 0
        bracket_depth = 0
        while i < n:
            ch = rhs[i]
            if ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
            elif ch == "{":
                brace_depth += 1
            elif ch == "}" and brace_depth > 0:
                brace_depth -= 1
            elif ch.isspace() and brace_depth == 0 and bracket_depth == 0:
                break
            i += 1
    return rhs.find("(", i)


def _connected_body_lines(body: list[str]) -> list[str]:
    """Return body instructions backwards-reachable from ROOT (or all if no ROOT)."""
    lhs_to_idx: dict[str, int] = {}
    root_idx: int | None = None
    deps: list[set[str]] = []
    for idx, bline in enumerate(body):
        m_lhs = _INST_LHS_RE.match(bline)
        if m_lhs:
            lhs_to_idx[m_lhs.group(1).lstrip("%")] = idx
        if bline.startswith("ROOT "):
            root_idx = idx
        eq_pos = bline.find("=")
        op_refs: set[str] = set()
        if eq_pos != -1:
            rhs = bline[eq_pos + 1:]
            p_idx = _rhs_operand_open_paren(rhs)
            if p_idx != -1:
                op_str, _ = _extract_balanced_parens(rhs, p_idx)
                for m_sym in re.finditer(r"%([A-Za-z0-9_.\-$]+)", op_str):
                    op_refs.add(m_sym.group(1))
                for part in _split_top_level_commas(op_str):
                    tok = part.strip().split()[-1] if part.strip() else ""
                    tok_clean = tok.lstrip("%")
                    if (tok_clean
                            and tok_clean.lower() not in _ALL_DTYPE_TOKENS
                            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-$]*",
                                             tok_clean)):
                        op_refs.add(tok_clean)
        deps.append(op_refs)
    if root_idx is None:
        return body
    reachable: set[int] = set()
    stack = [root_idx]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for ref in deps[cur]:
            dep_idx = lhs_to_idx.get(ref)
            if dep_idx is not None and dep_idx not in reachable:
                stack.append(dep_idx)
    return [body[i] for i in sorted(reachable)]


def _index_params(params_str: str, ssa_map: dict[str, str]) -> None:
    """Index simple parameter dtypes (ignoring nested tuple types cleanly)."""
    for part in _split_top_level_commas(params_str):
        m = re.match(
            rf"^(%?[A-Za-z0-9_.\-$]+)\s*:\s*({_DTYPE_PATTERN})\[",
            part.strip(),
            flags=re.IGNORECASE,
        )
        if m:
            pn, pdt = m.group(1), m.group(2).lower()
            ssa_map[pn] = ssa_map[pn.lstrip(
                "%")] = ssa_map[f"%{pn.lstrip('%')}"] = pdt


def _classify_custom_call_target(
    trailing: str,
    compute_targets: frozenset[str] = _COMPUTE_CUSTOM_CALL_TARGETS,
) -> str:
    """Classify custom-call target as 'noncompute', 'compute', or 'opaque'."""
    m_t = re.search(r'custom_call_target\s*=\s*"([^"]+)"', trailing)
    if not m_t:
        return "opaque"
    raw = m_t.group(1).lower()
    norm = re.sub(r"[^a-z0-9]", "", raw)
    if norm in _NON_COMPUTE_CUSTOM_CALL_TARGETS:
        return "noncompute"
    if raw in compute_targets or norm in compute_targets:
        return "compute"
    return "opaque"


@dataclass(frozen=True)
class HloFp8VerificationReport:
    fp8_dots: int
    fp8_convolutions: int
    fp8_fusions: int
    fp8_custom_calls: int
    w8a8_ops: int
    w8a16_ops: int
    bf16_compute_ops: int
    f32_compute_ops: int
    dequant_to_bf16_fusions_excluded: int
    noncompute_fp8_fusions_excluded: int
    opaque_fp8_fusions_excluded: int
    raw_fp8_mentions: int
    dequant_samples: list[dict[str, Any]] = field(default_factory=list)
    opaque_samples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def verified_fp8_compute_ops(self) -> int:
        return (self.fp8_dots + self.fp8_convolutions + self.fp8_fusions +
                self.fp8_custom_calls)

    def assert_native_fp8(
        self,
        min_fp8_ops: int = 1,
        allow_dequant_fusions: bool = False,
        allow_opaque_fusions: bool = False,
    ) -> None:
        """Assert that the HLO contains at least `min_fp8_ops` verified native
        FP8 compute ops and no disallowed dequant/opaque fusions.

        Note: Outside fusions, an unfused `convert(f8->bf16)` followed by
        `dot(bf16, bf16)` is counted in `bf16_compute_ops` rather than
        `dequant_to_bf16_fusions_excluded`; callers expecting N FP8 matmuls
        should pass `min_fp8_ops=N` so a mixed native + dequant module fails.
        """
        if not allow_opaque_fusions and self.opaque_fp8_fusions_excluded > 0:
            raise AssertionError(
                f"Fail-closed: {self.opaque_fp8_fusions_excluded} opaque/unresolved "
                f"FP8 fusion(s) or custom-call(s) encountered: {self.opaque_samples[:2]}"
            )
        if not allow_dequant_fusions and self.dequant_to_bf16_fusions_excluded > 0:
            raise AssertionError(
                f"Detected {self.dequant_to_bf16_fusions_excluded} fake-FP8 "
                f"dequant-to-BF16 dot fusion(s): {self.dequant_samples[:2]}")
        if self.verified_fp8_compute_ops < min_fp8_ops:
            raise AssertionError(
                f"Expected >= {min_fp8_ops} native FP8 compute op(s), found "
                f"{self.verified_fp8_compute_ops} (raw_mentions={self.raw_fp8_mentions}, "
                f"dequant_excluded={self.dequant_to_bf16_fusions_excluded}, "
                f"opaque_excluded={self.opaque_fp8_fusions_excluded})")


def _has_fp8(dtypes: list[str]) -> bool:
    return any(dt in _FP8_DTYPES for dt in dtypes)


def verify_compiled_hlo_fp8(
    hlo_text: str,
    extra_compute_custom_calls: Collection[str] = (),
) -> HloFp8VerificationReport:
    """Parse compiled XLA HLO text and classify native FP8 vs fake dequant-to-BF16 ops."""
    raw_mentions = len(_FP8_MENTION_RE.findall(hlo_text))
    allowed_compute_targets = _COMPUTE_CUSTOM_CALL_TARGETS | frozenset(
        t.lower() for t in extra_compute_custom_calls)
    lines = _logical_hlo_lines(hlo_text)

    comp_bodies: dict[str, list[str]] = {}
    comp_params: dict[str, str] = {}
    current_comp: str | None = None
    for line in lines:
        hdr = _parse_comp_header(line)
        if hdr is not None:
            current_comp, params_str = hdr
            comp_bodies[current_comp] = []
            comp_params[current_comp] = params_str
            continue
        if line == "}":
            current_comp = None
            continue
        if current_comp is not None:
            comp_bodies[current_comp].append(line)

    def _classify_fusion_callee(
        comp_name: str,
        visited: frozenset[str] = frozenset(),
    ) -> tuple[str, list[list[str]]]:
        key = comp_name.lstrip("%")
        if key in visited or key not in comp_bodies:
            return "opaque", []
        body = comp_bodies[key]
        next_visited = visited | {key}
        local_ssa: dict[str, str] = {}
        _index_params(comp_params.get(key, ""), local_ssa)
        for bline in body:
            m_d = _DEF_TYPE_RE.match(bline)
            if m_d:
                vn, vdt = m_d.group(1), m_d.group(2).lower()
                local_ssa[vn] = local_ssa[vn.lstrip(
                    "%")] = local_ssa[f"%{vn.lstrip('%')}"] = vdt

        connected_lines = _connected_body_lines(body)
        saw_fp8_compute = False
        saw_non_fp8_compute = False
        saw_opaque = False
        leaves: list[list[str]] = []
        for bline in connected_lines:
            m_o = _OP_RE.match(bline)
            if not m_o:
                continue
            bop = m_o.group(3).lower()
            b_operands, b_close = _extract_balanced_parens(
                bline,
                m_o.end() - 1)
            b_trailing = bline[b_close + 1:]
            if bop == "custom-call":
                cc_kind = _classify_custom_call_target(
                    b_trailing, allowed_compute_targets)
                if cc_kind == "noncompute":
                    continue
                if cc_kind == "opaque":
                    if _has_fp8(_extract_operand_dtypes(b_operands,
                                                        local_ssa)):
                        saw_opaque = True
                    continue
            if bop == "fusion":
                m_inner = re.search(
                    r"calls\s*=\s*(%?[A-Za-z_][A-Za-z0-9_.\-$]*)", b_trailing)
                if not m_inner:
                    saw_opaque = True
                    continue
                child_kind, child_leaves = _classify_fusion_callee(
                    m_inner.group(1), next_visited)
                if child_kind == "noncompute_only":
                    continue
                if child_kind == "opaque":
                    saw_opaque = True
                    continue
                leaves.extend(child_leaves)
                if child_kind == "fp8_compute":
                    saw_fp8_compute = True
                else:
                    saw_non_fp8_compute = True
                continue
            bdtypes = _extract_operand_dtypes(b_operands, local_ssa)
            leaves.append(bdtypes)
            if _has_fp8(bdtypes):
                saw_fp8_compute = True
            else:
                saw_non_fp8_compute = True

        # Strictly fail-closed: any opaque inner op overrides native FP8 credit;
        # a fusion containing a dequant-to-BF16 dot (alone or alongside an FP8
        # dot) is flagged as dequant_to_bf16_dot rather than silently hidden.
        if saw_opaque:
            return "opaque", leaves
        if saw_non_fp8_compute:
            return "dequant_to_bf16_dot", leaves
        if saw_fp8_compute:
            return "fp8_compute", leaves
        return "noncompute_only", []

    fp8_dots = fp8_convolutions = fp8_fusions = fp8_custom_calls = 0
    w8a8_ops = w8a16_ops = bf16_ops = f32_ops = 0
    dequant_excl = noncompute_excl = opaque_excl = 0
    dequant_samples: list[dict[str, Any]] = []
    opaque_samples: list[dict[str, Any]] = []

    fusion_callee_names: set[str] = set()
    for body in comp_bodies.values():
        for bline in body:
            if "fusion(" in bline:
                m_fc = re.search(r"calls\s*=\s*(%?[A-Za-z_][A-Za-z0-9_.\-$]*)",
                                 bline)
                if m_fc:
                    fusion_callee_names.add(m_fc.group(1).lstrip("%"))

    for cname, body in comp_bodies.items():
        if cname in fusion_callee_names:
            continue
        ssa_types: dict[str, str] = {}
        _index_params(comp_params.get(cname, ""), ssa_types)
        # Index all SSA definition types first, then scan only ROOT-reachable
        # instructions so dead FP8 dots in ENTRY/non-fusion bodies are ignored.
        for bline in body:
            m_def = _DEF_TYPE_RE.match(bline)
            if m_def:
                vn, vdt = m_def.group(1), m_def.group(2).lower()
                ssa_types[vn] = ssa_types[vn.lstrip(
                    "%")] = ssa_types[f"%{vn.lstrip('%')}"] = vdt

        for line in _connected_body_lines(body):
            m_op = _OP_RE.match(line)
            if not m_op:
                continue
            opcode = m_op.group(3).lower()
            operand_str, close_idx = _extract_balanced_parens(
                line,
                m_op.end() - 1)
            trailing = line[close_idx + 1:]
            operand_dtypes = _extract_operand_dtypes(operand_str, ssa_types)

            if opcode == "custom-call":
                cc_kind = _classify_custom_call_target(
                    trailing, allowed_compute_targets)
                if cc_kind == "noncompute":
                    continue
                if cc_kind == "opaque":
                    if _has_fp8(operand_dtypes):
                        opaque_excl += 1
                        opaque_samples.append({
                            "callee": "<unrecognized_custom_call>",
                            "line": line[:200]
                        })
                    continue

            if opcode == "fusion":
                m_calls = re.search(
                    r"calls\s*=\s*(%?[A-Za-z_][A-Za-z0-9_.\-$]*)", trailing)
                if not m_calls:
                    if _has_fp8(operand_dtypes):
                        opaque_excl += 1
                        opaque_samples.append({
                            "callee": "<missing_calls>",
                            "line": line[:200]
                        })
                    continue
                callee = m_calls.group(1)
                kind, leaves = _classify_fusion_callee(callee)
                if kind == "noncompute_only":
                    if _has_fp8(operand_dtypes):
                        noncompute_excl += 1
                    continue
                if kind == "opaque":
                    if _has_fp8(operand_dtypes):
                        opaque_excl += 1
                        opaque_samples.append({
                            "callee": callee,
                            "line": line[:200]
                        })
                    continue
                if kind == "dequant_to_bf16_dot":
                    if _has_fp8(operand_dtypes):
                        dequant_excl += 1
                        dequant_samples.append({
                            "callee": callee,
                            "line": line[:200]
                        })
                    continue
                fp8_fusions += 1
                for leaf_dts in leaves:
                    fp8_cnt = sum(1 for d in leaf_dts if d in _FP8_DTYPES)
                    if fp8_cnt >= 2:
                        w8a8_ops += 1
                    elif fp8_cnt == 1 and any(d in {"bf16", "f16", "f32"}
                                              for d in leaf_dts):
                        w8a16_ops += 1
                continue

            if _has_fp8(operand_dtypes):
                if opcode in ("dot", "ragged-dot"):
                    fp8_dots += 1
                elif opcode == "convolution":
                    fp8_convolutions += 1
                else:
                    fp8_custom_calls += 1
                fp8_cnt = sum(1 for d in operand_dtypes if d in _FP8_DTYPES)
                if fp8_cnt >= 2:
                    w8a8_ops += 1
                elif fp8_cnt == 1 and any(d in {"bf16", "f16", "f32"}
                                          for d in operand_dtypes):
                    w8a16_ops += 1
            elif "bf16" in operand_dtypes:
                bf16_ops += 1
            elif "f32" in operand_dtypes:
                f32_ops += 1

    return HloFp8VerificationReport(
        fp8_dots=fp8_dots,
        fp8_convolutions=fp8_convolutions,
        fp8_fusions=fp8_fusions,
        fp8_custom_calls=fp8_custom_calls,
        w8a8_ops=w8a8_ops,
        w8a16_ops=w8a16_ops,
        bf16_compute_ops=bf16_ops,
        f32_compute_ops=f32_ops,
        dequant_to_bf16_fusions_excluded=dequant_excl,
        noncompute_fp8_fusions_excluded=noncompute_excl,
        opaque_fp8_fusions_excluded=opaque_excl,
        raw_fp8_mentions=raw_mentions,
        dequant_samples=dequant_samples,
        opaque_samples=opaque_samples,
    )
