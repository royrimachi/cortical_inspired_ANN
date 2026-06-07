"""Portable path tokens for grid manifests (clone-safe, resolved at train time)."""

from __future__ import annotations

from pathlib import Path

NN_MODEL_TAG = "@nn_model/"
PREP_TAG = "@cortical_v2_prep/"
BDE_TAG = "@brain_data_extraction/"

_LEGACY_REMAPS: tuple[tuple[str, str], ...] = (
    ("/home/tfg/TFG/PartI/nn_model", NN_MODEL_TAG.rstrip("/")),
    ("/home/andreu-cuina/cortical_inspired_ANN/nn_model", NN_MODEL_TAG.rstrip("/")),
    ("/home/tfg/TFG/PartI/cortical_v2_prep", PREP_TAG.rstrip("/")),
    ("/home/andreu-cuina/cortical_inspired_ANN/cortical_v2_prep", PREP_TAG.rstrip("/")),
    ("/home/tfg/TFG/PartI/brain_data_extraction", BDE_TAG.rstrip("/")),
    ("/home/andreu-cuina/cortical_inspired_ANN/brain_data_extraction", BDE_TAG.rstrip("/")),
)


def nn_model_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    return Path(__file__).resolve().parents[2]


def prep_root(nn_root: Path | None = None) -> Path:
    root = nn_model_root(nn_root)
    return (root.parent / "cortical_v2_prep").resolve()


def bde_root(nn_root: Path | None = None) -> Path:
    root = nn_model_root(nn_root)
    return (root.parent / "brain_data_extraction").resolve()


def _try_relative(path: Path, base: Path, tag: str) -> str | None:
    """Prefer logical path (symlinks not followed) so manifest tokens stay stable."""
    base_r = base.resolve(strict=False)
    for candidate in (path, path.resolve(strict=False)):
        try:
            rel = candidate.relative_to(base_r)
        except ValueError:
            try:
                rel = candidate.relative_to(base)
            except ValueError:
                continue
        return tag + rel.as_posix()
    return None


def to_manifest_path(raw: str | Path, *, nn_root: Path | None = None) -> str:
    """Encode an absolute path as a portable @-tagged string for JSON manifests."""
    root = nn_model_root(nn_root)
    p = Path(str(raw)).expanduser()
    if not p.is_absolute():
        s = p.as_posix()
        if s.startswith(("@", ".")):
            return s
        return f"{NN_MODEL_TAG}{s.lstrip('/')}"

    for base, tag in (
        (root, NN_MODEL_TAG),
        (prep_root(root), PREP_TAG),
        (bde_root(root), BDE_TAG),
    ):
        rel = _try_relative(p, base, tag)
        if rel is not None:
            return rel

    s = str(p.resolve(strict=False))
    for old, tag in _LEGACY_REMAPS:
        if s.startswith(old + "/") or s == old:
            rest = s[len(old) :].lstrip("/")
            prefix = tag if tag.endswith("/") else tag + "/"
            return f"{prefix}{rest}" if rest else tag
    return s


def resolve_manifest_path(raw: str | Path, *, nn_root: Path | None = None) -> Path:
    """Resolve manifest path tokens and legacy absolutes to a local absolute Path."""
    root = nn_model_root(nn_root)
    s = str(raw).strip()
    if not s:
        raise ValueError("empty manifest path")

    if s.startswith(NN_MODEL_TAG):
        return (root / s[len(NN_MODEL_TAG) :]).expanduser().resolve(strict=False)
    if s.startswith(PREP_TAG):
        return (prep_root(root) / s[len(PREP_TAG) :]).expanduser().resolve(strict=False)
    if s.startswith(BDE_TAG):
        return (bde_root(root) / s[len(BDE_TAG) :]).expanduser().resolve(strict=False)

    p = Path(s).expanduser()
    if p.is_absolute():
        resolved = p.resolve(strict=False)
        for old, tag in _LEGACY_REMAPS:
            if str(resolved).startswith(old):
                token = to_manifest_path(resolved, nn_root=root)
                return resolve_manifest_path(token, nn_root=root)
        return resolved

    if s.startswith("./") or s.startswith("../"):
        return (root / s).expanduser().resolve(strict=False)
    return (root / s).expanduser().resolve(strict=False)


def portable_manifest_row(row: dict, *, nn_root: Path | None = None) -> dict:
    """Return a copy of a manifest row with path fields encoded portably."""
    out = dict(row)
    for key in ("output_dir", "cache_path", "artifacts_dir", "tau_config"):
        if key in out and out[key] is not None:
            out[key] = to_manifest_path(out[key], nn_root=nn_root)
    return out
