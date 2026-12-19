"""Track A: O(1) Language-Cohesive Bucket Merge tests for `AnalyticOrganRouter`."""

from __future__ import annotations

import pickle
import unittest

import numpy as np

from dtra.core.analytic_organ_core import AnalyticOrganRouter, l2_normalize_np


def _unit(d: int, idx: int) -> np.ndarray:
    v = np.zeros(d, dtype=np.float32)
    v[idx] = 1.0
    return v


def _ro(v: np.ndarray) -> np.ndarray:
    c = v.astype(np.float32).copy()
    c.setflags(write=False)
    return c


def _build_split_organ_router(merge: bool) -> tuple:
    """Two Organs; dup-language roots c0 (Organ A) and c3 (Organ B).

    Organ level is active (region_capacity=2, 3 regions). A query leaning towards Organ A by a
    margin > 0.08 closes the coarse gate on Organ B, so c3 is unreachable without the bucket merge.
    """
    d = 64
    r = AnalyticOrganRouter(d_topo=d, region_capacity=2, lang_bucket_merge=merge)
    e0, e1, e2 = _unit(d, 0), _unit(d, 1), _unit(d, 2)
    r.organ_keys = [_ro(e0), _ro(e1)]
    r.region_keys = [_ro(e0), _ro(l2_normalize_np(e0 + 0.3 * e2, axis=0)), _ro(e1)]
    r.organ_regions = [[0, 1], [2]]
    r.region_to_organ = [0, 0, 1]
    r.region_cells = [[0, 1], [2], [3]]
    keys = [e0, l2_normalize_np(e0 + 0.5 * e2, axis=0), l2_normalize_np(e0 + 0.3 * e2, axis=0), e1]
    for cid, k in enumerate(keys):
        r.cell_keys.append(_ro(k))
        r.cell_anchors.append(_ro(k))
        r.cell_self_sims.append(1.0)
        r.cell_val_queries.append(k[None, :].astype(np.float32))
        r.cell_parent_task.append(cid)
        r.sparse_myelin[cid] = {}
        r.predecessor_of[cid] = None
    r.cell_to_region = [0, 0, 1, 2]

    rng = np.random.default_rng(0)
    lang_dup = rng.standard_normal(128).astype(np.float32)
    lang_other = [rng.standard_normal(128).astype(np.float32) for _ in range(2)]
    langs = [lang_dup, lang_other[0], lang_other[1], lang_dup]
    r.rebuild_lang_buckets(langs)
    q = l2_normalize_np(0.8 * e0 + 0.6 * e1, axis=0)
    return r, q, lang_dup, langs


class LangBucketRouterTest(unittest.TestCase):
    def test_bucket_key_deterministic_and_noise_robust(self) -> None:
        v = np.random.default_rng(1).standard_normal(128).astype(np.float32)
        k1 = AnalyticOrganRouter.lang_bucket_key(v)
        k2 = AnalyticOrganRouter.lang_bucket_key(v * 3.7)  # scale-invariant
        k3 = AnalyticOrganRouter.lang_bucket_key(v + 1e-7)
        self.assertEqual(k1, k2)
        self.assertEqual(k1, k3)
        other = np.random.default_rng(2).standard_normal(128).astype(np.float32)
        self.assertNotEqual(k1, AnalyticOrganRouter.lang_bucket_key(other))

    def test_only_root_cells_are_indexed(self) -> None:
        r = AnalyticOrganRouter()
        v = np.ones(128, dtype=np.float32)
        self.assertIsNotNone(r.register_lang_bucket(0, v, predecessor_cell=None))
        self.assertIsNone(r.register_lang_bucket(1, v, predecessor_cell=0))
        self.assertEqual(r.query_lang_bucket(v), [0])

    def test_split_organ_dup_root_missing_without_merge(self) -> None:
        r, q, lang_dup, _ = _build_split_organ_router(merge=False)
        ids, _, comps = r.route_top_m_candidates(q, query_lang=lang_dup)
        self.assertNotIn(3, ids.tolist())
        self.assertEqual(r.last_lang_bucket_added, 0)

        r_m, q_m, lang_m, _ = _build_split_organ_router(merge=True)
        ids_m, _, comps_m = r_m.route_top_m_candidates(q_m, query_lang=lang_m)
        self.assertIn(3, ids_m.tolist())
        self.assertIn(0, ids_m.tolist())
        self.assertEqual(r_m.last_lang_bucket_added, 1)
        self.assertLessEqual(comps_m - comps, 3)  # O(1) extra inner products

    def test_merge_disabled_is_bit_identical(self) -> None:
        r, q, lang_dup, _ = _build_split_organ_router(merge=False)
        a_ids, a_sc, a_c = r.route_top_m_candidates(q)
        b_ids, b_sc, b_c = r.route_top_m_candidates(q, query_lang=lang_dup)
        np.testing.assert_array_equal(a_ids, b_ids)
        np.testing.assert_array_equal(a_sc, b_sc)
        self.assertEqual(a_c, b_c)

    def test_bucket_root_survives_leaf_top_m_cut(self) -> None:
        r, q, lang_dup, _ = _build_split_organ_router(merge=True)
        r.leaf_top_m = 1
        ids, _, _ = r.route_top_m_candidates(q, query_lang=lang_dup)
        self.assertIn(0, ids.tolist())
        self.assertIn(3, ids.tolist())
        ids_ref, _, _ = r.route_top_m_candidates(q, refractory_cells={3}, query_lang=lang_dup)
        # refractory bucket roots are not force-kept beyond the Top-M cut
        self.assertEqual(ids_ref.tolist(), [0])

    def test_retroactive_rebuild_on_prepatch_pickle(self) -> None:
        r, q, lang_dup, langs = _build_split_organ_router(merge=False)
        expected = {k: list(v) for k, v in r.lang_buckets.items()}
        for attr in ("lang_buckets", "lang_bucket_merge", "lang_bucket_gap",
                     "last_lang_bucket_added", "last_lang_bucket_ids"):
            delattr(r, attr)
        old = pickle.loads(pickle.dumps(r))
        # Pre-patch object still routes exactly as before (merge defaults to off)
        ids_old, _, _ = old.route_top_m_candidates(q, query_lang=lang_dup)
        self.assertNotIn(3, ids_old.tolist())
        old.rebuild_lang_buckets(langs)
        self.assertEqual(old.lang_buckets, expected)
        old.lang_bucket_merge = True
        ids_new, _, _ = old.route_top_m_candidates(q, query_lang=lang_dup)
        self.assertIn(3, ids_new.tolist())


if __name__ == "__main__":
    unittest.main()
