#!/usr/bin/env python3
"""Export LaTeX table macros for docs/H512_bio_art_results_synthesis.tex."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nn_model.run_layout import (  # noqa: E402
    FASHION_P14_RUN_IDS,
    FASHION_RUN_IDS,
    is_fashion_run_id,
    resolve_run_dir,
)

OUT = ROOT / "docs" / "generated" / "results_synthesis" / "tables.tex"

# Canonical fair pairs (MNIST p28)
FAIR_P28 = {
    "gru": {
        "bio": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "art": "art_gru_H512_p28_B11951",
    },
    "rnn": {
        "bio": "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "art": "art_rnn_H512_p28_B10927",
    },
}

FAIR_P14 = {
    "gru": {
        "bio": "gru_bio_H512_p14_fixedk_pure_builtin_baseline",
        "art": "art_gru_H512_p14_B8871",
    },
    "rnn": {
        "bio": "rnn_bio_full_H512_p14_fixedk_pure_builtin_baseline",
        "art": "art_rnn_H512_p14_B7847",
    },
}

RANDOM_CONN = {
    "gru": {
        "brain": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "random": "gru_bio_H512_p28_random_conn_builtin_baseline",
        "random_const_tau": "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau",
        "art": "art_gru_H512_p28_B11951",
    },
    "rnn": {
        "brain": "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "random": "rnn_bio_full_H512_p28_random_conn_builtin_baseline",
        "random_const_tau": "rnn_bio_full_H512_p28_random_conn_builtin_baseline_const_tau",
        "art": "art_rnn_H512_p28_B10927",
    },
}

TRAINAUG = {
    "gru": {
        "bio_base": "gru_bio_H512_p28_fixedk_pure_builtin_baseline",
        "art_base": "art_gru_H512_p28_B11951",
        "bio_noise": "gru_bio_H512_p28_trainaug_noise020",
        "art_noise": "art_gru_H512_p28_trainaug_noise020_B11951",
        "bio_drop": "gru_bio_H512_p28_trainaug_drop020",
        "art_drop": "art_gru_H512_p28_trainaug_drop020_B11951",
    },
    "rnn": {
        "bio_base": "rnn_bio_full_H512_p28_fixedk_pure_builtin_baseline",
        "art_base": "art_rnn_H512_p28_B10927",
        "bio_noise": "rnn_bio_full_H512_p28_trainaug_noise020",
        "art_noise": "art_rnn_H512_p28_trainaug_noise020_B10927",
        "bio_drop": "rnn_bio_full_H512_p28_trainaug_drop020",
        "art_drop": "art_rnn_H512_p28_trainaug_drop020_B10927",
    },
}

FASHION_P28 = {
    "gru": {
        "bio": "gru_bio_H512_p28_fashion_fixedk_pure_builtin_baseline",
        "art": "art_gru_H512_p28_fashion_B11951",
    },
    "rnn": {
        "bio": "rnn_bio_full_H512_p28_fashion_fixedk_pure_builtin_baseline",
        "art": "art_rnn_H512_p28_fashion_B10927",
    },
}

FASHION_P14 = {
    "gru": {
        "bio": "gru_bio_H512_p14_fashion_fixedk_pure_builtin_baseline",
        "art": "art_gru_H512_p14_fashion_B8871",
    },
    "rnn": {
        "bio": "rnn_bio_full_H512_p14_fashion_fixedk_pure_builtin_baseline",
        "art": "art_rnn_H512_p14_fashion_B7847",
    },
}


@dataclass
class RunSnapshot:
    run_id: str
    status: str  # complete | pending | untrusted
    val_acc: float | None
    test_acc: float | None
    epoch: int | None
    note: str = ""


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
    )


def _fmt_acc(x: float | None) -> str:
    if x is None:
        return "---"
    return f"{x:.4f}"


def _fmt_acc_winner(x: float | None, *, winner: bool) -> str:
    """Format accuracy; highlight row winner in green for thesis tables."""
    acc = _fmt_acc(x)
    if winner:
        return f"\\cellcolor{{green!25}}{acc}"
    return acc


def _fmt_delta(x: float | None) -> str:
    if x is None:
        return "---"
    return f"{x:+.4f}"


def _winner(bio: float | None, art: float | None) -> str:
    if bio is None or art is None:
        return "pending"
    return "standard" if art > bio else "bio"


def _load_meta(run_id: str) -> RunSnapshot:
    d = resolve_run_dir(run_id, root=ROOT)
    if d is None or not (d / "best_meta.json").is_file():
        return RunSnapshot(run_id, "pending", None, None, None)

    raw = json.loads((d / "best_meta.json").read_text(encoding="utf-8"))
    val = raw.get("val_acc", raw.get("best_val_acc"))
    ep = raw.get("epoch", raw.get("best_epoch"))
    val_f = float(val) if val is not None else None
    ep_i = int(ep) if ep is not None else None

    note = ""
    status = "complete"
    cfg_path = d / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cache = str(cfg.get("cache_path", ""))
        if is_fashion_run_id(run_id) and "pfashion_mnist_cache" not in cache:
            status = "untrusted"
            note = "wrong cache in config"
        tau_u = cfg.get("tau_uniform_ms")
        if run_id == RANDOM_CONN["gru"]["random"] and tau_u is not None:
            status = "untrusted"
            note = "tau\\_uniform set"
        if run_id == RANDOM_CONN["gru"]["random"]:
            # Identical checkpoint to const_tau sibling invalidates ablation trust
            const_dir = d.parent / "gru_bio_H512_p28_random_conn_builtin_baseline_const_tau"
            if (const_dir / "best_model.pt").is_file() and (d / "best_model.pt").is_file():
                import hashlib

                h1 = hashlib.md5((d / "best_model.pt").read_bytes()).hexdigest()
                h2 = hashlib.md5((const_dir / "best_model.pt").read_bytes()).hexdigest()
                if h1 == h2:
                    status = "untrusted"
                    note = "identical ckpt to const_tau; retrain"

    return RunSnapshot(run_id, status, val_f, None, ep_i, note)


def _epoch0_val(run_id: str) -> float | None:
    d = resolve_run_dir(run_id, root=ROOT)
    if d is None:
        return None
    metrics = d / "metrics.csv"
    if not metrics.is_file():
        return None
    import csv

    with metrics.open(encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            if row.get("epoch") == "0" and row.get("val_acc"):
                return float(row["val_acc"])
    return None


def _table_cmd(name: str, colspec: str, header: str, body: list[str]) -> list[str]:
    return [
        f"\\newcommand{{\\{name}}}{{",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "",
    ]


def _family_label(fam: str) -> str:
    return "Bio GRU" if fam == "gru" else "Bio RNN"


def _fair_rows(pairs: dict[str, dict[str, str]], label: str) -> list[str]:
    lines: list[str] = []
    for fam in ("gru", "rnn"):
        bio = _load_meta(pairs[fam]["bio"])
        art = _load_meta(pairs[fam]["art"])
        d = None
        if bio.val_acc is not None and art.val_acc is not None:
            d = bio.val_acc - art.val_acc
        lines.append(
            f"    {_family_label(fam)} & {label} & {_fmt_acc(bio.val_acc)} & {_fmt_acc(art.val_acc)} & "
            f"{_fmt_delta(d)} \\\\"
        )
    return lines


def _random_conn_rows() -> list[str]:
    lines: list[str] = []
    keys = ("brain", "random", "random_const_tau")
    for fam in ("gru", "rnn"):
        snaps = {k: _load_meta(RANDOM_CONN[fam][k]) for k in keys}
        vals = [snaps[k].val_acc for k in keys]
        best = max((v for v in vals if v is not None), default=None)
        cells = [_family_label(fam)]
        for k in keys:
            v = snaps[k].val_acc
            win = v is not None and best is not None and abs(v - best) < 1e-9
            cells.append(_fmt_acc_winner(v, winner=win))
        lines.append("    " + " & ".join(cells) + " \\\\")
    return lines


def _fashion_rows(p: int, pairs: dict[str, dict[str, str]]) -> list[str]:
    lines: list[str] = []
    for fam in ("gru", "rnn"):
        bio = _load_meta(pairs[fam]["bio"])
        art = _load_meta(pairs[fam]["art"])
        p_tex = f"$p={p}$"
        w = _winner(bio.val_acc, art.val_acc)
        bio_win = w == "bio"
        art_win = w == "standard"
        lines.append(
            f"    {_family_label(fam)} & {p_tex} & bio & {_fmt_acc_winner(bio.val_acc, winner=bio_win)} \\\\"
        )
        lines.append(
            f"    {_family_label(fam)} & {p_tex} & standard & {_fmt_acc_winner(art.val_acc, winner=art_win)} \\\\"
        )
    return lines


def _trainaug_pair_rows() -> list[str]:
    lines: list[str] = []
    for fam, ids in TRAINAUG.items():
        for cond, bio_key, art_key in (
            ("baseline", "bio_base", "art_base"),
            ("noise", "bio_noise", "art_noise"),
            ("drop", "bio_drop", "art_drop"),
        ):
            bio = _load_meta(ids[bio_key])
            art = _load_meta(ids[art_key])
            d = None
            if bio.val_acc is not None and art.val_acc is not None:
                d = art.val_acc - bio.val_acc
            lines.append(
                f"    {fam.upper()} & {cond} & {_fmt_acc(bio.val_acc)} & {_fmt_acc(art.val_acc)} & "
                f"{_fmt_delta(d)} \\\\"
            )
    return lines


def _condition_matrix() -> list[str]:
    """Who wins under each condition (GRU / RNN columns)."""

    def col(bio_id: str, art_id: str) -> str:
        bio = _load_meta(bio_id)
        art = _load_meta(art_id)
        return _winner(bio.val_acc, art.val_acc)

    gru_rnd = _load_meta(RANDOM_CONN["gru"]["random"])
    gru_brn = _load_meta(RANDOM_CONN["gru"]["brain"])
    rnn_rnd = _load_meta(RANDOM_CONN["rnn"]["random"])
    rnn_brn = _load_meta(RANDOM_CONN["rnn"]["brain"])

    def brain_vs_random(rnd: RunSnapshot, brn: RunSnapshot) -> str:
        if rnd.status == "untrusted":
            return "untrusted"
        if rnd.val_acc is None or brn.val_acc is None:
            return "pending"
        return "brain" if brn.val_acc > rnd.val_acc else "random"

    lines: list[str] = []
    for cond_name, fam_keys in (
        ("Clean MNIST $p{=}28$", FAIR_P28),
        ("MNIST $p{=}14$", FAIR_P14),
        ("Fashion $p{=}28$ val", FASHION_P28),
        ("Fashion $p{=}14$ val", FASHION_P14),
    ):
        g = col(fam_keys["gru"]["bio"], fam_keys["gru"]["art"])
        r = col(fam_keys["rnn"]["bio"], fam_keys["rnn"]["art"])
        lines.append(f"    {cond_name} & {g} & {r} \\\\")

    g_br = brain_vs_random(gru_rnd, gru_brn)
    r_br = brain_vs_random(rnn_rnd, rnn_brn)
    lines.append(f"    Brain vs random conn ($p{{=}}28$) & {g_br} & {r_br} \\\\")

    for cond_suffix, bio_k, art_k in (
        ("Trainaug noise", "bio_noise", "art_noise"),
        ("Trainaug drop (clean val)", "bio_drop", "art_drop"),
    ):
        g = col(TRAINAUG["gru"][bio_k], TRAINAUG["gru"][art_k])
        r = col(TRAINAUG["rnn"][bio_k], TRAINAUG["rnn"][art_k])
        lines.append(f"    {cond_suffix} & {g} & {r} \\\\")

    return lines


def _trainability_rows() -> list[str]:
    lines: list[str] = []
    for fam, rid in (
        ("Bio GRU", FAIR_P28["gru"]["bio"]),
        ("Bio RNN", FAIR_P28["rnn"]["bio"]),
    ):
        e0 = _epoch0_val(rid)
        snap = _load_meta(rid)
        lines.append(
            f"    {fam} & {_fmt_acc(e0)} & {_fmt_acc(snap.val_acc)} \\\\"
        )
    return lines


def _short_family_label(run_id: str, phase: str) -> str:
    if run_id.startswith("art_gru"):
        return "Standard GRU"
    if run_id.startswith("art_rnn"):
        return "Standard RNN"
    if run_id.startswith("gru_bio"):
        return "Bio GRU"
    if "rnn_bio_full" in run_id:
        return "Bio RNN"
    if run_id.startswith("rnn_bio"):
        return "Bio RNN (PC-only)"
    return phase


def _full_suite_rows() -> list[str]:
    manifest = json.loads(
        (ROOT / "grids" / "thesis_suite" / "thesis_manifest.json").read_text(encoding="utf-8")
    )
    rows: list[tuple[str, int, str, str, float | None, int | None]] = []
    for row in manifest.get("runs", []):
        rid = str(row["run_id"])
        snap = _load_meta(rid)
        if snap.status != "complete":
            continue
        grp = str(row.get("group", "?"))
        p = int(row.get("p", 28))
        phase = "bio" if str(row.get("phase")) == "BIO" else "standard"
        fam = _short_family_label(rid, phase)
        rows.append((grp, p, phase, fam, snap.val_acc, snap.epoch))
    rows.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    lines: list[str] = []
    for grp, p, phase, fam, val, ep in rows:
        grp_tex = grp.replace("_", r"\_")
        lines.append(
            f"    {grp_tex} & {p} & {phase} & {fam} & {_fmt_acc(val)} & {ep if ep is not None else '---'} \\\\"
        )
    return lines


def _longtable_cmd(
    name: str,
    colspec: str,
    header: str,
    body: list[str],
    *,
    caption: str | None = None,
    label: str | None = None,
) -> list[str]:
    cap_line = ""
    if caption and label:
        cap_line = f"\\caption{{{caption}}}\\label{{{label}}} \\\\"
    elif caption:
        cap_line = f"\\caption{{{caption}}} \\\\"
    return [
        f"\\newcommand{{\\{name}}}{{",
        f"\\begin{{longtable}}{{{colspec}}}",
        cap_line,
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        "\\endhead",
        "\\midrule",
        "\\multicolumn{6}{r}{{\\footnotesize continued on next page}} \\\\",
        "\\midrule",
        "\\endfoot",
        "\\bottomrule",
        "\\endlastfoot",
        *body,
        "\\end{longtable}",
        "}",
        "",
    ]


def _pending_fashion_banner() -> str:
    pending: list[str] = []
    for rid in sorted(FASHION_P14_RUN_IDS | FASHION_RUN_IDS):
        s = _load_meta(rid)
        if s.status == "pending":
            pending.append(_tex_escape(rid))
    gru_rc = _load_meta(RANDOM_CONN["gru"]["random"])
    extras: list[str] = []
    if gru_rc.status == "untrusted":
        extras.append(
            "GRU random-conn heterogeneous run is marked untrusted (retrain before citing)."
        )
    if pending:
        extras.append(
            "Pending/incomplete runs at snapshot time: " + ", ".join(pending[:6])
            + ("; \\ldots" if len(pending) > 6 else "")
            + "."
        )
    if not extras:
        return "\\newcommand{\\SynthesisPendingNote}{}"
    body = " ".join(extras)
    return (
        "\\newcommand{\\SynthesisPendingNote}{"
        f"\\noindent\\fbox{{\\parbox{{0.97\\linewidth}}{{\\small {body}}}}}"
        "}"
    )


def main() -> int:
    snapshot = date.today().isoformat()
    parts = [
        "% Auto-generated by scripts/export_results_synthesis_tables.py",
        f"% Snapshot: {snapshot}",
        "",
        *_table_cmd(
            "SynthesisTrainability",
            "lcc",
            "Family & Epoch-0 val & Best val",
            _trainability_rows(),
        ),
        *_table_cmd(
            "SynthesisFairPktTwentyEight",
            "llccc",
            "Family & Regime & Bio val & Standard val & $\\Delta$ (bio$-$std)",
            _fair_rows(FAIR_P28, "$p{=}28$"),
        ),
        *_table_cmd(
            "SynthesisFairPktFourteen",
            "llccc",
            "Family & Regime & Bio val & Standard val & $\\Delta$ (bio$-$std)",
            _fair_rows(FAIR_P14, "$p{=}14$"),
        ),
        *_table_cmd(
            "SynthesisRandomConn",
            "lccc",
            "Family & Brain (O1) & Random matched & Random (const $\\tau$)",
            _random_conn_rows(),
        ),
        *_table_cmd(
            "SynthesisFashion",
            "lllc",
            "Family & $p$ & Kind & Val acc",
            _fashion_rows(28, FASHION_P28) + _fashion_rows(14, FASHION_P14),
        ),
        *_table_cmd(
            "SynthesisTrainaug",
            "llccc",
            "Family & Condition & Bio val & Standard val & Standard$-$Bio",
            _trainaug_pair_rows(),
        ),
        *_table_cmd(
            "SynthesisConditionMatrix",
            "lcc",
            "Condition & GRU & RNN-full",
            _condition_matrix(),
        ),
        *_longtable_cmd(
            "SynthesisFullSuite",
            "@{}llllrr@{}",
            "Group & $p$ & Side & Family & Best val & Epoch",
            _full_suite_rows(),
            caption="Complete thesis suite results (validation accuracy).",
            label="tab:full-suite",
        ),
        _pending_fashion_banner(),
        "",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
