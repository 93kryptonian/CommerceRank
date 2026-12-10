from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pytest

from commercerank.retrieval.content import (
    ATTRS,
    ContentConfig,
    ItemFeatures,
    neighbours,
    recommend_content,
    text_embeddings,
)

CUTOFF = date(2020, 9, 8)


def features(n: int = 9, text: np.ndarray | None = None) -> ItemFeatures:
    """Items 0-3 and 8 in department 1, items 4-7 in department 2."""
    z = np.zeros(n, dtype=np.int32)
    codes = {f: z.copy() for f in ATTRS}
    codes["w_product"] = np.array([0, 0, 1, 2, 3, 3, 4, 5, 9], dtype=np.int32)[:n]
    codes["w_type"] = np.array([10, 10, 10, 11, 20, 20, 21, 21, 12], dtype=np.int32)[:n]
    codes["w_colour"] = np.array([1, 2, 1, 1, 1, 2, 1, 1, 5], dtype=np.int32)[:n]
    dept = np.array([1, 1, 1, 1, 2, 2, 2, 2, 1], dtype=np.int32)[:n]
    return ItemFeatures(codes=codes, department=dept, text=text)


def only(**w: float) -> ContentConfig:
    base = {k: 0.0 for k in ContentConfig().to_dict() if k.startswith("w_")}
    return ContentConfig(**{**base, **w})


def test_neighbours_hand_computed_and_block_by_department():
    cfg = only(w_product=3, w_type=2, w_colour=1, top_k=5)
    q, c, s = neighbours(features(), cfg, np.array([0]), np.arange(9))
    assert list(c) == [1, 2, 3]  # 4-7 are other departments; item 8 shares nothing (sim 0) and is dropped
    assert list(q) == [0, 0, 0]
    assert s == pytest.approx([5 / 6, 3 / 6, 1 / 6])  # product+type / type+colour / colour only
    assert 0 not in c  # an article is never its own neighbour


def test_ties_break_by_article_and_top_k_truncates():
    cfg = only(w_product=3, w_type=2, w_colour=1, top_k=2)
    _, c, s = neighbours(features(), cfg, np.array([4]), np.arange(9))
    assert list(c) == [5, 6] and s[0] > s[1]  # 6 and 7 tie at 1/6; the lower article id wins
    _, c_all, _ = neighbours(features(), only(w_product=3, w_type=2, w_colour=1, top_k=5), np.array([4]), np.arange(9))
    assert list(c_all) == [5, 6, 7]


def test_candidates_restrict_the_result_and_empty_blocks_are_skipped():
    cfg = only(w_product=3, w_type=2, w_colour=1, top_k=5)
    _, c, _ = neighbours(features(), cfg, np.array([0, 4]), np.array([1, 3]))  # department 2 has no candidate
    assert list(c) == [1, 3]


def test_matches_a_brute_force_implementation():
    rng = np.random.default_rng(0)
    n = 60
    codes = {f: rng.integers(0, 3, n).astype(np.int32) for f in ATTRS}
    feat = ItemFeatures(codes=codes, department=rng.integers(0, 3, n).astype(np.int32), text=None)
    cfg = only(w_product=3, w_type=2, w_group=1, w_colour=1, top_k=4)
    w = cfg.weights()
    total = sum(w.values())
    q, c, s = neighbours(feat, cfg, np.arange(n), np.arange(n))
    for i in range(n):
        scored = [
            (sum(wt * (codes[f][i] == codes[f][j]) for f, wt in w.items()) / total, j)
            for j in range(n)
            if j != i and feat.department[j] == feat.department[i]
        ]
        expected = sorted([(-sc, j) for sc, j in scored if sc > 0])[:4]
        got = [(-sim, cj) for qi, cj, sim in zip(q, c, s, strict=True) if qi == i]
        assert [j for _, j in got] == [j for _, j in expected], i
        assert [sim for sim, _ in got] == pytest.approx([sim for sim, _ in expected], abs=1e-6)


def test_text_similarity_and_validation():
    text = np.array([[1, 0], [1, 0], [0, 1], [0.6, 0.8]] + [[0, 1]] * 5, dtype=np.float32)
    cfg = only(w_text=1.0, top_k=5)
    _, c, s = neighbours(features(text=text), cfg, np.array([0]), np.arange(9))
    assert list(c) == [1, 3] and s == pytest.approx([1.0, 0.6])  # item 2 is orthogonal -> dropped
    with pytest.raises(ValueError):
        neighbours(features(text=None), only(w_text=1.0), np.array([0]), np.arange(9))
    with pytest.raises(ValueError):
        neighbours(features(), only(), np.array([0]), np.arange(9))


def test_text_embeddings_group_similar_descriptions_and_are_deterministic():
    docs = (
        ["blue denim jeans slim fit trousers"] * 3
        + ["cotton summer dress floral print"] * 3
        + ["black leather boots winter shoes"] * 3
    )
    docs = [d + f" item{i}" for i, d in enumerate(docs)]
    z = text_embeddings(docs, dim=3, seed=0, min_df=1)
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)
    assert (z[0] @ z[1]) > (z[0] @ z[4]) and (z[3] @ z[4]) > (z[3] @ z[7])
    assert np.array_equal(z, text_embeddings(docs, dim=3, seed=0, min_df=1))


# --------------------------------------------------------------------------- recommendations
def make_con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("CREATE TABLE hist_interactions(t_dat DATE, customer_idx INT, article_idx INT, quantity INT)")
    rows = [
        ("2020-09-07", 0, 0, 2),  # age 1: profile
        ("2020-07-30", 0, 4, 1),  # age 40: profile
        ("2020-05-31", 0, 1, 1),  # age 100: outside the profile window, but "already bought"
        ("2020-02-01", 1, 2, 1),  # customer 1 has no purchase inside the profile window
    ]
    # customer 9 keeps articles 0,1,2,4,5,6,7 active in the last 28 days; article 3 is not active
    rows += [("2020-09-03", 9, a, 1) for a in (0, 1, 2, 4, 5, 6, 7)] + [("2020-07-01", 9, 3, 1)]
    c.executemany("INSERT INTO hist_interactions VALUES (?, ?, ?, ?)", rows)
    c.execute("CREATE TABLE fold_targets(customer_idx INT)")
    c.executemany("INSERT INTO fold_targets VALUES (?)", [(0,), (1,)])
    return c


CFG = only(w_product=3, w_type=2, w_colour=1, top_k=3, profile_days=90, profile_items=5, half_life_days=30.0)


def recs(con, filter_liked: bool) -> dict[int, list[int]]:
    recommend_content(con, CUTOFF, CFG, features(), n=10, filter_liked=filter_liked)
    out: dict[int, list[int]] = {}
    for cu, a in con.execute(
        "SELECT customer_idx, article_idx FROM content_recs ORDER BY customer_idx, rank"
    ).fetchall():
        out.setdefault(cu, []).append(a)
    return out


def test_recommendations_hand_computed():
    # weights: article 0 -> 2 * 2^(-1/30) = 1.955, article 4 -> 2^(-40/30) = 0.397
    # scores: 1: 1.955*5/6, 2: 1.955*3/6, 5: 0.397*5/6, 6 and 7: 0.397/6; article 3 is not active; 1 is already bought
    got = recs(make_con(), filter_liked=True)
    assert got == {0: [2, 5, 6, 7]}  # customer 1 has no profile -> no recommendations
    assert recs(make_con(), filter_liked=False)[0] == [1, 2, 5, 6, 7]


def test_neighbour_cache_gives_identical_results_and_slices_to_a_smaller_k():
    con, cache = make_con(), {}
    info = recommend_content(
        con,
        CUTOFF,
        only(w_product=3, w_type=2, w_colour=1, top_k=3, profile_items=5),
        features(),
        neighbour_cache=cache,
    )
    first = con.execute("SELECT * FROM content_recs ORDER BY 1, 3").fetchall()
    recommend_content(
        con,
        CUTOFF,
        only(w_product=3, w_type=2, w_colour=1, top_k=3, profile_items=5),
        features(),
        neighbour_cache=cache,
    )
    assert first == con.execute("SELECT * FROM content_recs ORDER BY 1, 3").fetchall()
    recommend_content(
        con,
        CUTOFF,
        only(w_product=3, w_type=2, w_colour=1, top_k=1, profile_items=5),
        features(),
        neighbour_cache=cache,
    )
    top1 = con.execute(
        "SELECT customer_idx, article_idx FROM content_recs WHERE customer_idx = 0 ORDER BY rank"
    ).fetchall()
    # article 0's single best neighbour (1) is already bought and filtered, so only article 4's best neighbour remains
    assert top1 == [(0, 5)]
    assert info["users_with_recs"] == 1


def test_recommendations_are_point_in_time():
    con = make_con()
    base = recs(con, True)
    con2 = make_con()
    # a purchase after the cutoff must not change anything (hist_interactions is already cutoff-filtered upstream,
    # so this checks that the SQL itself does not look beyond the cutoff date)
    con2.execute("INSERT INTO hist_interactions VALUES (DATE '2020-09-20', 0, 7, 50)")
    assert recs(con2, True) == base
