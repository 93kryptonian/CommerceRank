"""Build temporal evaluation folds -> data/features/splits/<fold>/ and reports/splits_report.{json,md}."""

from __future__ import annotations

import json
import shutil
import time

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import (
    assert_no_future,
    load_split_config,
    make_folds,
    materialize_fold,
    register_fold_views,
    resolve_reference_date,
)
from commercerank.utils.logging import get_logger

log = get_logger()


def to_markdown(ref, cfg, rows) -> str:
    lines = [
        "# Temporal Evaluation Folds",
        "",
        f"Reference date (last transaction): **{ref}** · target window: **{cfg.target_window_days} days** (Wed–Tue)",
        "",
        "History = `t_dat <= cutoff` (features, candidates, fitting). Target = next 7 days (labels only).",
        "",
        "| Fold | Role | Cutoff | Target window | Customers | Label pairs | Articles/cust (mean) "
        "| Cold-start | Active (<4w) | Repurchase pairs | Unseen-article pairs |",
        "|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for f, s in rows:
        seg = s["segments"]
        lines.append(
            f"| `{f.name}` | {f.role} | {f.cutoff} | {f.target_start} → {f.target_end} | {s['target_customers']:,} "
            f"| {s['label_pairs']:,} | {s['mean_articles_per_customer']:.2f} "
            f"| {seg.get('cold_start', {}).get('share', 0):.1%} | {seg.get('active', {}).get('share', 0):.1%} "
            f"| {s['share_label_pairs_repurchase']:.1%} | {s['share_label_pairs_unseen_article']:.1%} |"
        )
    lines += [
        "",
        "- **Repurchase pairs**: label (customer, article) already bought by that customer before the cutoff.",
        "- **Unseen-article pairs**: label article had zero sales before the cutoff — unreachable for any candidate "
        "source that only uses past interactions (a hard ceiling on recall).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    s = get_settings()
    cfg = load_split_config()
    con = connect()
    register_processed_views(con, s)
    ref = resolve_reference_date(con, cfg)
    folds = make_folds(ref, cfg)

    out_dir = s.paths.features_dir / "splits"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    rows = []
    for f in folds:
        t0 = time.time()
        register_fold_views(con, f)
        assert_no_future(con, "hist_interactions", f.cutoff)
        assert_no_future(con, "hist_transactions", f.cutoff)
        stats = materialize_fold(con, f, cfg.segments, out_dir, s.parquet.compression)
        rows.append((f, stats))
        log.info(
            "fold built",
            fold=f.name,
            cutoff=str(f.cutoff),
            customers=stats["target_customers"],
            pairs=stats["label_pairs"],
            secs=round(time.time() - t0, 1),
        )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reference_date": str(ref),
        "config": cfg.model_dump(),
        "folds": [{**f.to_dict(), "stats": st} for f, st in rows],
    }
    (s.paths.reports_dir / "splits_report.json").write_text(json.dumps(report, indent=2, default=str))
    (s.paths.reports_dir / "splits_report.md").write_text(to_markdown(ref, cfg, rows))
    log.info("splits written", dir=str(out_dir), folds=len(rows))


if __name__ == "__main__":
    main()
