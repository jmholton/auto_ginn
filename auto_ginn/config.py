"""
config.py — Pure-Python parser and loader for `compute_settings.sourceme`
(and crystal/run `.sourceme` files).

Follows the `bespoke_amber_restraints` `sourceme` convention without requiring a shell:
  - Accepts `set key = value` (tcsh), `export KEY=value` (sh/bash), and `key = value`
  - Accepts parenthesized lists `set cell = ( 45.9 40.7 30.1 90 90 90 )`
  - Ignores `#` comments and conditional shell blocks (`if ... endif`)
  - Falls back cleanly to standard PATH discovery and OS temporary directories when
    no `compute_settings.sourceme` file is present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shlex
import shutil
import tempfile
from typing import Any


DEFAULT_CONFIG_FILENAME = "compute_settings.sourceme"

_SET_RE = re.compile(r"^set\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_EXPORT_RE = re.compile(r"^export\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_KV_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def _strip_inline_comment(raw: str) -> str:
    """Strip unquoted trailing `# ...` comments."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return raw[:idx].strip()
    return raw.strip()


def _parse_value(val_str: str, expand_env: bool = True) -> Any:
    s = _strip_inline_comment(val_str)
    if not s:
        return ""
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        tokens = shlex.split(inner)
        return [_coerce_scalar(tok, expand_env=expand_env) for tok in tokens]
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        unq = s[1:-1]
        return os.path.expandvars(unq) if expand_env else unq
    return _coerce_scalar(s, expand_env=expand_env)


def _coerce_scalar(tok: str, expand_env: bool = True) -> Any:
    if expand_env:
        tok = os.path.expandvars(tok)
    low = tok.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    try:
        if "." not in tok and "e" not in low:
            return int(tok)
        return float(tok)
    except ValueError:
        return tok


def parse_sourceme_text(text: str, expand_env: bool = True) -> dict[str, Any]:
    """
    Parse a `.sourceme` configuration string into a Python dict without invoking any shell.
    Supports `set k = v`, `export K=v`, and `k = v` lines; skips shell `if/endif` blocks.
    """
    result: dict[str, Any] = {}
    in_if_depth = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^if\b", line):
            if line.endswith("then"):
                in_if_depth += 1
            continue
        if line in ("endif", "fi"):
            in_if_depth = max(0, in_if_depth - 1)
            continue
        if in_if_depth > 0:
            continue

        m = _SET_RE.match(line) or _EXPORT_RE.match(line) or _KV_RE.match(line)
        if not m:
            continue
        key, val_raw = m.group(1), m.group(2)
        result[key] = _parse_value(val_raw, expand_env=expand_env)

    return result


def parse_sourceme_file(path: str | os.PathLike[str], expand_env: bool = True) -> dict[str, Any]:
    """Read and parse a `.sourceme` file from disk."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return parse_sourceme_text(fh.read(), expand_env=expand_env)


@dataclass
class ComputeSettings:
    """
    Site-agnostic compute & program settings for `auto_ginn`.
    All external tools default to standard PATH names so no infrastructure paths are embedded.
    """

    phenix_refine: str = "phenix.refine"
    phenix_python: str = "phenix.python"
    surfnturf_cmd: str = "surfnturf"
    geometry_scorer: str = ""
    wev2_script: str = ""
    scratch_dir: str = ""
    max_workers: int = 4
    omp_threads: int = 1
    srun_cpu: str = ""
    sbatch_cmd: str = ""
    batch_partition: str = ""
    batch_extra_args: str = ""
    source_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None, cwd: str | os.PathLike[str] | None = None) -> "ComputeSettings":
        """
        Load settings from:
          1. Explicit `path` if provided, else
          2. `$AUTO_GINN_CONFIG` if set and existing, else
          3. `./compute_settings.sourceme` in `cwd` (or `os.getcwd()`) if present, else
          4. Built-in portable defaults.
        """
        cfg_path: Path | None = None
        if path is not None:
            cfg_path = Path(path)
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Compute settings file not found: {cfg_path}")
        else:
            env_p = os.environ.get("AUTO_GINN_CONFIG", "").strip()
            if env_p and Path(env_p).is_file():
                cfg_path = Path(env_p)
            else:
                base_dir = Path(cwd) if cwd is not None else Path.cwd()
                cand = base_dir / DEFAULT_CONFIG_FILENAME
                if cand.is_file():
                    cfg_path = cand

        inst = cls()
        if cfg_path is None:
            return inst

        parsed = parse_sourceme_file(cfg_path)
        inst.source_path = str(cfg_path.resolve())
        known = {
            "phenix_refine",
            "phenix_python",
            "surfnturf_cmd",
            "geometry_scorer",
            "wev2_script",
            "scratch_dir",
            "max_workers",
            "omp_threads",
            "srun_cpu",
            "sbatch_cmd",
            "batch_partition",
            "batch_extra_args",
        }
        for k, v in parsed.items():
            kl = k.lower()
            if kl in known:
                if kl in ("max_workers", "omp_threads"):
                    setattr(inst, kl, max(1, int(v)))
                else:
                    setattr(inst, kl, str(v).strip())
            else:
                inst.extra[k] = v
        return inst

    def resolve_scratch_root(self) -> str:
        """Return configured scratch directory or the OS default temporary directory."""
        if self.scratch_dir and os.path.isdir(self.scratch_dir) and os.access(self.scratch_dir, os.W_OK):
            return self.scratch_dir
        return tempfile.gettempdir()

    def build_command(self, cmd_tokens: list[str], use_srun: bool = False) -> list[str]:
        """Optionally prepend `srun_cpu` dispatch tokens onto a command vector."""
        if use_srun and self.srun_cpu:
            return shlex.split(self.srun_cpu) + list(cmd_tokens)
        return list(cmd_tokens)

    def build_env(self, scratch_subdir: str | None = None) -> dict[str, str]:
        """Construct clean subprocess environment with thread caps and local scratch dir."""
        env = os.environ.copy()
        t_str = str(max(1, int(self.omp_threads)))
        env["OMP_NUM_THREADS"] = t_str
        env["MKL_NUM_THREADS"] = t_str
        env["OPENBLAS_NUM_THREADS"] = t_str
        if scratch_subdir:
            env["CCP4_SCR"] = scratch_subdir
            env["TMPDIR"] = scratch_subdir
        return env

    def check_programs(self) -> dict[str, str | None]:
        """Report resolved paths (or None) for configured executables."""
        out: dict[str, str | None] = {}
        for label, val in (
            ("phenix_refine", self.phenix_refine),
            ("phenix_python", self.phenix_python),
            ("surfnturf_cmd", self.surfnturf_cmd),
            ("geometry_scorer", self.geometry_scorer),
        ):
            if not val:
                out[label] = None
                continue
            tok0 = shlex.split(val)[0]
            out[label] = tok0 if os.path.isfile(tok0) else shutil.which(tok0)
        return out
