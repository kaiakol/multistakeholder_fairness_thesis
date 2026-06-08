"""
Standalone post-processing reranking script implementing an extended version
of the CIPFRS algorithm for multistakeholder fairness in recommender systems.

Reference
Shafiloo et al. (2025), "CIPFRS: Consumer-Item-Provider Fairness-Aware
Recommender System". This implementation extends the original by adding
upstream (actor) and system (streaming platform) stakeholder penalties
in addition to the original consumer and provider penalties.

Architecture
This script is decoupled from run_recbole.py. It:
  1. Loads a RecBole checkpoint produced by run_recbole.py
  2. Generates per-user candidate item lists using the base model's scores
  3. Runs CIPFRS fairness reranking balancing four stakeholder groups:
       - Consumer  : users, gender fairness/age fairness (ΔNDCG between gender/age groups)
       - Provider  : production companies/authors
       - Upstream  : actors/genres
       - System    : streaming platforms/publishers
  4. Evaluates all standard and fairness metrics on the reranked output
  5. Saves results to a JSON file for later analysis

Usage
  # Single run (baseline):
  python reranker.py --model BPR

  # Single run with fairness weights:
  python reranker.py --model BPR --alpha_cons 0.09 --alpha_prov 0.09

  # Run all predefined alpha configurations for a model:
  python reranker.py --model BPR --run_all_configs
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple
import numpy as np

# Recbole references needed from Numpy and SciPy
if "float_" not in np.__dict__:
    np.float_ = np.float64
if "complex_" not in np.__dict__:
    np.complex_ = np.complex128
if "unicode_" not in np.__dict__:
    np.unicode_ = np.str_

_NUMPY_LEGACY_ALIASES = {
    "float": "float64",
    "complex": "complex128",
    "int": "int_",
    "bool": "bool_",
    "object": "object_",
    "str": "str_",
    "long": "int_",
    "unicode": "str_",
}
for alias_name, target_name in _NUMPY_LEGACY_ALIASES.items():
    if alias_name not in np.__dict__ and target_name in np.__dict__:
        setattr(np, alias_name, getattr(np, target_name))

try:
    from scipy.sparse import dok_matrix
    if not hasattr(dok_matrix, "_update") and hasattr(dok_matrix, "update"):
        dok_matrix._update = dok_matrix.update
except Exception:
    pass

import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.utils import get_model
from recbole.evaluator.metrics import (
    _compute_group_mean_exposure,
    _compute_group_gini,
    _compute_gini_index,
    _compute_shannon_entropy,
    _compute_tail_percentage,
)

#Command-line arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extended CIPFRS reranker",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", type=str, default="ml100k_imdb",
        choices=["ml100k_imdb", "book-crossing"],
        help="Dataset to run on (ml100k_imdb or book-crossing)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        choices=["Random", "Pop", "BPR", "LightGCN", "EASE", "MultiVAE"],
        help="Base recommendation model to rerank (required unless --run_all_models)",
    )
    parser.add_argument(
        "--run_all_models", action="store_true",
        help="Run all 6 models sequentially: Pop, Random, BPR, LightGCN, EASE, MultiVAE",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to RecBole YAML config file",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to .pth checkpoint saved by RecBole.",
    )
    parser.add_argument(
        "--candidate_size", type=int, default=500,
        help="Candidate pool size per user (must be > k)",
    )
    parser.add_argument(
        "--k", type=int, default=10,
        help="Final recommendation list length",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed controlling user processing order",
    )
    parser.add_argument(
        "--alpha_cons", type=float, default=0.0,
        help="Consumer fairness weight (gender NDCG gap)",
    )
    parser.add_argument(
        "--alpha_prov", type=float, default=0.0,
        help="Provider fairness weight",
    )
    parser.add_argument(
        "--alpha_up", type=float, default=0.0,
        help="Upstream fairness weight",
    )
    parser.add_argument(
        "--alpha_sys", type=float, default=0.0,
        help="System fairness weight",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory to write results JSON files (auto-detected from --dataset if omitted)",
    )
    parser.add_argument(
        "--run_all_configs", action="store_true",
        help="Ignore alpha flags and run all predefined configurations",
    )
    return parser.parse_args()


#Load RecBole model and dataset from checkpoint
def _dataset_subdir(dataset_name: str) -> str:
    return "book_crossing" if dataset_name == "book-crossing" else dataset_name


def resolve_checkpoint(model_name: str, checkpoint_arg: str | None, dataset_name: str) -> str:
    if checkpoint_arg is not None:
        p = Path(checkpoint_arg)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_arg}")
        return str(p)

    subdir = _dataset_subdir(dataset_name)
    saved_dir = Path(__file__).parent / "saved" / subdir
    candidates = list(saved_dir.glob(f"{model_name}-*.pth"))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint for '{model_name}' found in {saved_dir}. "
            "Run run_recbole.py first to train and save a model."
        )
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    print(f" Auto-detected checkpoint: {latest}")
    return str(latest)


def load_recbole(
    model_name: str,
    config_path: str,
    checkpoint_arg: str | None,
    k: int,
    dataset_name: str = "ml100k_imdb",
):
    config = Config(
        model=model_name,
        dataset=dataset_name,
        config_file_list=[config_path],
        config_dict={
            "metrics": ["Recall"],
            "topk": [k],
            "tail_ratio": 0.8,   #must match run_recbole.py
        },
    )
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    checkpoint_path = resolve_checkpoint(model_name, checkpoint_arg, dataset_name)
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=config["device"],
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=config["device"])

    model = get_model(config["model"])(config, train_data.dataset).to(config["device"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    if hasattr(model, "max_cnt") and model.max_cnt is None and hasattr(model, "item_cnt"):
        model.max_cnt = model.item_cnt.float().max()
        if model.max_cnt.item() == 0:
            model.max_cnt = torch.tensor(1.0, device=config["device"])

    print(f" Loaded '{model_name}' from '{checkpoint_path}'")
    return config, dataset, train_data, valid_data, test_data, model


#Build per-user interaction sets for training and test splits
def build_interaction_sets(
    dataset,
    train_data,
    test_data,
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]]]:
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field

    def _build(dataloader) -> Dict[int, Set[int]]:
        feat = dataloader._dataset.inter_feat
        uids = feat[uid_field].numpy().astype(int)
        iids = feat[iid_field].numpy().astype(int)
        result: Dict[int, Set[int]] = {}
        for uid, iid in zip(uids, iids):
            result.setdefault(int(uid), set()).add(int(iid))
        return result

    return _build(train_data), _build(test_data)


# Generate per-user candidate lists using the base model's scores
def _score_all_items_for_user(
    model,
    config,
    dataset,
    user_id: int,
) -> np.ndarray:
    
    num_items = dataset.num(config["ITEM_ID_FIELD"])
    device = config["device"]
    user_t = torch.tensor([int(user_id)], dtype=torch.long, device=device)

    # Attempt 1: full_sort_predict
    with torch.no_grad():
        try:
            interaction = Interaction({config["USER_ID_FIELD"]: user_t})
            scores = model.full_sort_predict(interaction)
            scores = scores.view(-1).cpu().numpy().astype(np.float32)
            if len(scores) == num_items:
                return scores
        except Exception:
            pass 

    #Attempt 2: batch predict over all items 
    all_items = torch.arange(num_items, dtype=torch.long, device=device)
    user_all = user_t.expand(num_items)
    batch_inter = Interaction({
        config["USER_ID_FIELD"]: user_all,
        config["ITEM_ID_FIELD"]: all_items,
    })
    with torch.no_grad():
        scores = model.predict(batch_inter).cpu().numpy().astype(np.float32)
    return scores


def generate_candidates(
    model,
    config,
    dataset,
    test_user_ids: List[int],
    train_interactions: Dict[int, Set[int]],
    valid_interactions: Dict[int, Set[int]],
    candidate_size: int,
) -> Dict[int, Dict[int, float]]:
    num_items = dataset.num(config["ITEM_ID_FIELD"])
    candidates: Dict[int, Dict[int, float]] = {}

    for idx, uid in enumerate(test_user_ids):
        if (idx + 1) % 100 == 0 or (idx + 1) == len(test_user_ids):
            print(f"  Scoring user {idx + 1}/{len(test_user_ids)} ...", end="\r")

        scores = _score_all_items_for_user(model, config, dataset, uid)

        # Mask out item 0 (RecBole padding), training and validation interactions
        mask = np.ones(num_items, dtype=bool)
        mask[0] = False
        for iid in train_interactions.get(int(uid), set()):
            if 0 <= iid < num_items:
                mask[iid] = False
        for iid in valid_interactions.get(int(uid), set()):
            if 0 <= iid < num_items:
                mask[iid] = False

        scores_masked = scores.copy()
        scores_masked[~mask] = -np.inf

        # Top-candidate_size by score
        top_idx = np.argpartition(scores_masked, -candidate_size)[-candidate_size:]
        top_idx = top_idx[np.argsort(scores_masked[top_idx])[::-1]]
        candidates[int(uid)] = {int(iid): float(scores[iid]) for iid in top_idx}

    return candidates

#Load metadata required for reranking and metric computation
def load_metadata(config, dataset, train_data) -> dict:
    item_feat = dataset.get_item_feature()
    num_items = dataset.num(config["ITEM_ID_FIELD"])

    def _extract_seq(feat, field: str, n: int) -> np.ndarray:
        if field not in feat:
            return np.zeros((n, 1), dtype=np.int64)
        tensor = feat[field]
        arr = tensor.cpu().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor)
        arr = np.asarray(arr, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        result = np.zeros((n, arr.shape[1]), dtype=np.int64)
        valid = min(n, arr.shape[0])
        result[:valid] = arr[:valid]
        return result

    dataset_name = config["dataset"] if "dataset" in config else ""
    is_book_crossing = (dataset_name == "book-crossing")

    if is_book_crossing:
        # Provider = author, Upstream = category, System = publisher
        def _extract_token(feat, field: str, n: int) -> np.ndarray:
            if field not in feat:
                return np.zeros((n, 1), dtype=np.int64)
            arr = feat[field]
            arr = arr.cpu().numpy() if hasattr(arr, "cpu") else np.asarray(arr)
            arr = np.asarray(arr, dtype=np.int64).reshape(-1, 1)
            result = np.zeros((n, 1), dtype=np.int64)
            valid = min(n, arr.shape[0])
            result[:valid] = arr[:valid]
            return result

        item_provider_ids = _extract_token(item_feat, "author", num_items)
        item_actor_ids    = _extract_token(item_feat, "category", num_items)
        item_system_ids   = _extract_token(item_feat, "publisher", num_items)
    else:
        item_provider_ids = _extract_seq(item_feat, "production_id_list", num_items)[:, :1]
        item_actor_ids    = _extract_seq(item_feat, "actor_id_list",    num_items)[:, :1]
        item_system_ids   = _extract_seq(item_feat, "system_id_list",  num_items)[:, :1]

    #Distinct entity counts (nonzero) + 1 for UNKNOWN (entity 0)
    #The +1 ensures items with no valid entity are fairly represented in the max-entropy ceiling: log2(num_entities).
    def _count_entities(arr: np.ndarray) -> int:
        return max(int(np.unique(arr[arr > 0]).size) + 1, 2)

    num_providers = _count_entities(item_provider_ids)
    num_actors    = _count_entities(item_actor_ids)
    num_systems   = _count_entities(item_system_ids)

    #Upstream contributor lookup
    item_contributors: Dict[int, List[int]] = {}
    for iid in range(num_items):
        actors = [int(x) for x in item_actor_ids[iid] if x != 0]
        item_contributors[iid] = actors

    #Item relevance: fraction of training users who rated each item
    item_relevance = np.zeros(num_items, dtype=np.float64)
    item_counter = train_data._dataset.item_counter #{item_id: count}
    num_train_users = train_data._dataset.num(config["USER_ID_FIELD"])
    for iid, count in item_counter.items():
        if 0 <= int(iid) < num_items:
            item_relevance[int(iid)] = count / num_train_users

    #Consumer group array — gender (ml100k) or age_group (book-crossing)
    num_users = dataset.num(config["USER_ID_FIELD"])
    user_consumer_group = np.zeros(num_users, dtype=np.int64)
    user_feat = dataset.get_user_feature()
    uid_field = config["USER_ID_FIELD"]
    group_field = "age_group" if is_book_crossing else "gender"
    if group_field in user_feat:
        uid_vals   = user_feat[uid_field].cpu().numpy().astype(np.int64)
        group_vals = user_feat[group_field].cpu().numpy().astype(np.int64)
        valid = min(uid_vals.shape[0], group_vals.shape[0])
        for uid, gid in zip(uid_vals[:valid], group_vals[:valid]):
            if 0 <= int(uid) < num_users:
                user_consumer_group[int(uid)] = int(gid)

    return {
        "item_production_ids":  item_provider_ids,
        "item_actor_ids":       item_actor_ids,
        "item_system_ids":      item_system_ids,
        "item_contributors":    item_contributors,
        "item_relevance":       item_relevance,
        "user_consumer_group":  user_consumer_group,
        "num_providers":        num_providers,
        "num_actors":           num_actors,
        "num_systems":          num_systems,
    }


#Determine advantaged gender group based on base model performance (NDCG@k) before reranking
def _ndcg_per_user(
    item_matrix: np.ndarray,
    test_interactions: Dict[int, Set[int]],
    user_ids: List[int],
) -> np.ndarray:
    k = item_matrix.shape[1]
    ndcg_scores = np.zeros(len(user_ids), dtype=np.float64)
    ranks = np.arange(1, k + 1, dtype=np.float64)
    discount = 1.0 / np.log2(ranks + 1)

    for i, uid in enumerate(user_ids):
        relevant = test_interactions.get(int(uid), set())
        if not relevant:
            continue
        hits = np.array([1.0 if int(iid) in relevant else 0.0
                         for iid in item_matrix[i]])
        dcg = float(np.dot(hits, discount))
        ideal_len = min(len(relevant), k)
        idcg = float(np.sum(discount[:ideal_len]))
        ndcg_scores[i] = dcg / idcg if idcg > 0 else 0.0

    return ndcg_scores


def determine_advantaged_group(
    candidates: Dict[int, Dict[int, float]],
    test_interactions: Dict[int, Set[int]],
    user_consumer_group: np.ndarray,
    k: int,
) -> Tuple[int, Dict[int, float]]:
    test_user_ids = list(candidates.keys())
    n = len(test_user_ids)

    # Build raw top-k matrix (no fairness adjustment)
    raw_matrix = np.zeros((n, k), dtype=np.int64)
    for i, uid in enumerate(test_user_ids):
        cand = candidates[uid]
        top = sorted(cand.keys(), key=lambda x: cand[x], reverse=True)[:k]
        raw_matrix[i] = top

    ndcg_scores = _ndcg_per_user(raw_matrix, test_interactions, test_user_ids)

    groups = np.array(
        [int(user_consumer_group[uid]) if int(uid) < len(user_consumer_group) else 0
         for uid in test_user_ids],
        dtype=np.int64,
    )
    unique_groups = np.unique(groups[groups > 0])

    group_ndcg_map: Dict[int, float] = {}
    for gid in unique_groups:
        mask = groups == gid
        if np.any(mask):
            group_ndcg_map[int(gid)] = float(np.mean(ndcg_scores[mask]))

    if not group_ndcg_map:
        print("Warning: no consumer group information found, consumer penalty disabled.")
        return 0, {}

    advantaged_group_id = max(group_ndcg_map, key=group_ndcg_map.get)
    print(f"Pre-reranking consumer group NDCG@{k}: "
          + ", ".join(f"group {g}={v:.4f}" for g, v in group_ndcg_map.items()))
    print(f"Advantaged group ID: {advantaged_group_id}")
    return advantaged_group_id, group_ndcg_map


# Entropy-based penalty function for provider, upstream, and system fairness (CIPFRS extension)
_ENTROPY_CACHE: dict = {}

def entropy_penalty(
    entity_id: int,
    counts: Counter,
    total: int,
    num_entities: int,
) -> float:
    if num_entities <= 1:
        return 0.0

    max_entropy = math.log2(num_entities)
    new_total = total + 1

    if total == 0:
        return 1.0

    cache_key = id(counts)
    cached = _ENTROPY_CACHE.get(cache_key)
    if cached is None or cached[0] != total:
        if counts:
            items_sorted = sorted(counts.items())
            keys = np.array([k for k, _ in items_sorted], dtype=np.int64)
            vals = np.array([v for _, v in items_sorted], dtype=np.float64)
        else:
            keys = np.empty(0, dtype=np.int64)
            vals = np.empty(0, dtype=np.float64)
        _ENTROPY_CACHE[cache_key] = (total, keys, vals)
        cached = _ENTROPY_CACHE[cache_key]

    _, keys, vals = cached
    hyp_vals = vals.copy()
    idx = np.searchsorted(keys, entity_id)
    if idx < len(keys) and keys[idx] == entity_id:
        hyp_vals[idx] += 1.0
    else:
        hyp_vals = np.append(hyp_vals, 1.0)

    p = hyp_vals / new_total
    entropy = -np.dot(p, np.log2(p))

    return (max_entropy - entropy) / max_entropy


def cipfrs_rerank(
    candidates: Dict[int, Dict[int, float]],
    user_consumer_group: np.ndarray,
    item_relevance: np.ndarray,
    item_provider_ids: np.ndarray,
    item_actor_ids: np.ndarray,
    item_system_ids: np.ndarray,
    item_contributors: Dict[int, List[int]],
    advantaged_group_id: int,
    num_providers: int,
    num_actors: int,
    num_systems: int,
    k: int,
    alpha_cons: float,
    alpha_prov: float,
    alpha_up: float,
    alpha_sys: float,
    seed: int,
) -> Tuple[List[int], np.ndarray]:
    provider_counts:    Counter = Counter()
    system_counts:      Counter = Counter()
    contributor_counts: Counter = Counter()
    _ENTROPY_CACHE.clear()
    total_recs: int = 0   # grows by k after each user is processed

    #Random user ordering
    user_ids_arr = np.array(list(candidates.keys()), dtype=np.int64)
    np.random.seed(seed)
    np.random.shuffle(user_ids_arr)
    ordered_user_ids: List[int] = user_ids_arr.tolist()
    n_users = len(ordered_user_ids)

    item_matrix = np.zeros((n_users, k), dtype=np.int64)

    def _rank_normalize(raw_values: Dict[int, float]) -> Dict[int, float]:
        """
        Map raw penalty values to uniform [0, 1] rank scores.
        Higher raw value -> higher rank score (more penalty applied).
        Ties are broken by item_id (stable ordering).
        """
        if len(raw_values) <= 1:
            return {iid: 0.0 for iid in raw_values}
        sorted_iids = sorted(raw_values.keys(),
                             key=lambda iid: (-raw_values[iid], iid))
        n = len(sorted_iids)
        return {iid: 1.0 - (rank / (n - 1))
                for rank, iid in enumerate(sorted_iids)}

    print(
        f"\n cipfrs_rerank alphas: "
        f"cons={alpha_cons}  prov={alpha_prov}  up={alpha_up}  sys={alpha_sys}"
    )

    for row_idx, uid in enumerate(ordered_user_ids):
        uid_int = int(uid)
        cand = candidates[uid_int]
        gender = int(user_consumer_group[uid_int]) if uid_int < len(user_consumer_group) else 0

        # Rank-based normalization: rank 0 = best, rank n-1 = worst
        sorted_iids = sorted(cand.keys(), key=lambda x: cand[x], reverse=True)
        n_cands = len(sorted_iids)
        rank_lookup = {iid: rank for rank, iid in enumerate(sorted_iids)}

        # Pass 1: compute raw penalty values for all candidates
        raw_cf: Dict[int, float] = {}
        raw_pf: Dict[int, float] = {}
        raw_uf: Dict[int, float] = {}
        raw_sf: Dict[int, float] = {}

        for item_id in cand.keys():
            iid = int(item_id)

            # Consumer fairness raw value
            if advantaged_group_id == 0 or gender == 0:
                cf = 0.0
            else:
                is_relevant = float(item_relevance[iid])
                consumer_sign = 1.0 if gender == advantaged_group_id else -1.0
                cf = consumer_sign * is_relevant

            # Provider raw entropy penalty
            prov_row = item_provider_ids[iid] if iid < len(item_provider_ids) \
                       else np.zeros(1, dtype=np.int64)
            nz_provs = [int(x) for x in prov_row if x != 0]
            primary_prov = nz_provs[0] if nz_provs else 0
            pf = entropy_penalty(primary_prov, provider_counts,
                                 total_recs, num_providers)

            # Upstream raw entropy penalty
            actors = item_contributors.get(iid, [])
            primary_actor = actors[0] if actors else 0
            uf = entropy_penalty(primary_actor, contributor_counts,
                                 total_recs, num_actors)

            # System raw entropy penalty
            sys_row = item_system_ids[iid] if iid < len(item_system_ids) \
                       else np.zeros(1, dtype=np.int64)
            nz_systems = [int(x) for x in sys_row if x != 0]
            primary_sys = nz_systems[0] if nz_systems else 0
            sf = entropy_penalty(primary_sys, system_counts, total_recs, num_systems)

            raw_cf[iid] = cf
            raw_pf[iid] = pf
            raw_uf[iid] = uf
            raw_sf[iid] = sf

        # Pass 2: rank-normalize each penalty independently
        norm_cf = _rank_normalize(raw_cf)
        norm_pf = _rank_normalize(raw_pf)
        norm_uf = _rank_normalize(raw_uf)
        norm_sf = _rank_normalize(raw_sf)

        # Pass 3: build final scores
        adjusted: Dict[int, float] = {}
        for item_id in cand.keys():
            iid = int(item_id)
            rank = rank_lookup[iid]
            normalised_score = 1.0 - (rank / (n_cands - 1)) if n_cands > 1 else 1.0
            final_score = (
                normalised_score
                - alpha_cons * norm_cf[iid]
                - alpha_prov * norm_pf[iid]
                - alpha_up   * norm_uf[iid]
                - alpha_sys  * norm_sf[iid]
            )
            adjusted[iid] = final_score

        #Select top-k after fairness adjustment
        top_items = sorted(adjusted.keys(),
                           key=lambda x: adjusted[x],
                           reverse=True)[:k]
        item_matrix[row_idx] = top_items

        #Update counters after selection
        for iid in top_items:
            iid = int(iid)

            # Provider counter
            p_row = item_provider_ids[iid] if iid < len(item_provider_ids) \
                    else np.zeros(1, dtype=np.int64)
            nz_p = [int(x) for x in p_row if x != 0]
            provider_counts[nz_p[0] if nz_p else 0] += 1

            # Upstream counter
            actors_for_item = item_contributors.get(iid, [])
            contributor_counts[int(actors_for_item[0]) if actors_for_item else 0] += 1

            # System counter
            sys_row = item_system_ids[iid] if iid < len(item_system_ids) \
                      else np.zeros(1, dtype=np.int64)
            nz_sys = [int(x) for x in sys_row if x != 0]
            system_counts[nz_sys[0] if nz_sys else 0] += 1

        total_recs += k

        if (row_idx + 1) % 100 == 0 or (row_idx + 1) == n_users:
            print(f"  Reranking user {row_idx + 1}/{n_users} ...", end="\r")

    return ordered_user_ids, item_matrix


#Metric computations for fairness and accuracy
def _compute_group_item_coverage(
    item_matrix: np.ndarray,
    item_group_ids: np.ndarray,
) -> float:

    group_ids = np.unique(item_group_ids[item_group_ids > 0])
    if group_ids.size == 0:
        return 0.0
    rec_items = np.unique(item_matrix)
    scores = []
    for gid in group_ids:
        mask = (item_group_ids == gid).any(axis=1)
        cat_size = int(mask.sum())
        if cat_size == 0:
            continue
        covered = int(np.isin(rec_items, np.flatnonzero(mask)).sum())
        scores.append(covered / cat_size)
    return 0.0 if not scores else float(np.mean(scores))

def compute_recall(
    item_matrix: np.ndarray,
    test_interactions: Dict[int, Set[int]],
    user_ids: List[int],
) -> float:

    vals = []
    for i, uid in enumerate(user_ids):
        rel = test_interactions.get(int(uid), set())
        if not rel:
            continue
        hits = sum(1 for iid in item_matrix[i] if int(iid) in rel)
        vals.append(hits / len(rel))
    return float(np.mean(vals)) if vals else 0.0


def compute_precision(
    item_matrix: np.ndarray,
    test_interactions: Dict[int, Set[int]],
    user_ids: List[int],
) -> float:

    k = item_matrix.shape[1]
    vals = []
    for i, uid in enumerate(user_ids):
        rel = test_interactions.get(int(uid), set())
        hits = sum(1 for iid in item_matrix[i] if int(iid) in rel)
        vals.append(hits / k)
    return float(np.mean(vals)) if vals else 0.0


def compute_ndcg(
    item_matrix: np.ndarray,
    test_interactions: Dict[int, Set[int]],
    user_ids: List[int],
) -> float:
    return float(np.mean(_ndcg_per_user(item_matrix, test_interactions, user_ids)))


#Consumer fairness metrics
def compute_group_ndcg(
    item_matrix: np.ndarray,
    test_interactions: Dict[int, Set[int]],
    user_ids: List[int],
    user_group: np.ndarray,
) -> float:
    ndcg = _ndcg_per_user(item_matrix, test_interactions, user_ids)
    groups = np.array(
        [int(user_group[uid]) if int(uid) < len(user_group) else 0
         for uid in user_ids],
        dtype=np.int64,
    )
    unique_g = np.unique(groups[groups > 0])
    if unique_g.size < 2:
        return 0.0
    group_means = [float(np.mean(ndcg[groups == gid]))
                   for gid in unique_g if np.any(groups == gid)]
    return 0.0 if len(group_means) < 2 else float(max(group_means) - min(group_means))


def compute_group_recall(
    item_matrix: np.ndarray,
    test_interactions: Dict[int, Set[int]],
    user_ids: List[int],
    user_group: np.ndarray,
) -> float:
    recalls = []
    for i, uid in enumerate(user_ids):
        rel = test_interactions.get(int(uid), set())
        n_rel = len(rel)
        if n_rel == 0:
            recalls.append(0.0)
            continue
        hits = sum(1 for iid in item_matrix[i] if int(iid) in rel)
        recalls.append(hits / n_rel)
    recalls = np.array(recalls, dtype=np.float64)
    groups = np.array(
        [int(user_group[uid]) if int(uid) < len(user_group) else 0
         for uid in user_ids],
        dtype=np.int64,
    )
    unique_g = np.unique(groups[groups > 0])
    if unique_g.size < 2:
        return 0.0
    group_means = [float(np.mean(recalls[groups == gid]))
                   for gid in unique_g if np.any(groups == gid)]
    return 0.0 if len(group_means) < 2 else float(max(group_means) - min(group_means))


#Aggregate metric computation
def compute_all_metrics(
    item_matrix: np.ndarray,
    ordered_user_ids: List[int],
    test_interactions: Dict[int, Set[int]],
    metadata: dict,
    num_items: int,
    train_item_counter: dict,
    tail_ratio: float = 0.8,
    dataset_name: str = "ml100k_imdb",
) -> dict:
    ipm = metadata["item_production_ids"]
    iam = metadata["item_actor_ids"]
    icm = metadata["item_system_ids"]
    is_book_crossing = (dataset_name == "book-crossing")

    m: dict = {}

    #Standard accuracy
    m["recall@10"]    = compute_recall(item_matrix, test_interactions, ordered_user_ids)
    m["precision@10"] = compute_precision(item_matrix, test_interactions, ordered_user_ids)
    m["ndcg@10"]      = compute_ndcg(item_matrix, test_interactions, ordered_user_ids)

    #Consumer fairness — ageNDCG/ageRecall for book-crossing, genderNDCG/genderRecall for ml100k
    user_consumer_group = metadata["user_consumer_group"]
    if is_book_crossing:
        m["agendcg@10"]   = compute_group_ndcg(
            item_matrix, test_interactions, ordered_user_ids, user_consumer_group)
        m["agerecall@10"] = compute_group_recall(
            item_matrix, test_interactions, ordered_user_ids, user_consumer_group)
    else:
        m["genderndcg@10"]   = compute_group_ndcg(
            item_matrix, test_interactions, ordered_user_ids, user_consumer_group)
        m["genderrecall@10"] = compute_group_recall(
            item_matrix, test_interactions, ordered_user_ids, user_consumer_group)

    #Provider metrics
    m["provideritemcoverage@10"] = _compute_group_item_coverage(item_matrix, ipm)
    m["providermeanexposure@10"] = _compute_group_mean_exposure(item_matrix, ipm)

    #Upstream metrics
    m["upstreamitemcoverage@10"] = _compute_group_item_coverage(item_matrix, iam)
    m["upstreammeanexposure@10"] = _compute_group_mean_exposure(item_matrix, iam)

    #System metrics
    m["systemitemcoverage@10"] = _compute_group_item_coverage(item_matrix, icm)
    m["systemmeanexposure@10"] = _compute_group_mean_exposure(item_matrix, icm)
    m["systemginiindex@10"]    = _compute_group_gini(item_matrix, icm)

    #Diversity / long-tail
    m["giniindex@10"]      = _compute_gini_index(item_matrix, num_items)
    m["shannonentropy@10"] = _compute_shannon_entropy(item_matrix)
    m["tailpercentage@10"] = _compute_tail_percentage(
        item_matrix, train_item_counter, tail_ratio)

    return m

#Result saving and display
def save_results(
    metrics: dict,
    model_name: str,
    alpha_cons: float,
    alpha_prov: float,
    alpha_up: float,
    alpha_sys: float,
    seed: int,
    k: int,
    candidate_size: int,
    advantaged_group_id: int,
    group_ndcg_map: Dict[int, float],
    output_dir: str,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    fname = (
        f"{model_name}"
        f"_{alpha_cons}"
        f"_{alpha_prov}"
        f"_{alpha_up}"
        f"_{alpha_sys}"
        f".json"
    )
    path = os.path.join(output_dir, fname)

    payload = {
        "model": model_name,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "alpha": {
            "consumer": alpha_cons,
            "provider": alpha_prov,
            "upstream": alpha_up,
            "system":   alpha_sys,
        },
        "seed": seed,
        "k": k,
        "candidate_size": candidate_size,
        "advantaged_group_id": advantaged_group_id,
        "group_ndcg_preranking": {str(k_): v for k_, v in group_ndcg_map.items()},
        "metrics": metrics,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def print_metrics_table(
    metrics: dict,
    model_name: str,
    alpha_cons: float,
    alpha_prov: float,
    alpha_up: float,
    alpha_sys: float,
) -> None:

    print(f"  Model : {model_name}")
    print(f"  Alpha : cons={alpha_cons}  prov={alpha_prov}  "
          f"up={alpha_up}  sys={alpha_sys}")
    print(f"  {'Metric':<38}  {'Value':>10}")
    for key in sorted(metrics):
        print(f"  {key:<38}  {metrics[key]:>10.4f}")


#Predefined configurations to run when --run_all_configs is specified
CONFIGS = [
    #("baseline",      0.0,  0.0,  0.0,  0.0),
    
    # ("consumer_0.1",  0.1,  0.0,  0.0,  0.0),
    # ("provider_0.1",  0.0,  0.1,  0.0,  0.0),
    # ("upstream_0.1",  0.0,  0.0,  0.1,  0.0),
    # ("system_0.1",    0.0,  0.0,  0.0,  0.1),
    # ("balanced_0.1",  0.1,  0.1,  0.1,  0.1),
    
    ("consumer_0.25",  0.25,  0.0,  0.0,  0.0),
    ("provider_0.25",  0.0,  0.25,  0.0,  0.0),
    ("upstream_0.25",  0.0,  0.0,  0.25,  0.0),
    ("system_0.25",    0.0,  0.0,  0.0,  0.25),
    ("balanced_0.25",  0.25,  0.25,  0.25,  0.25),
    
    ("consumer_0.5",  0.5,  0.0,  0.0,  0.0),
    ("provider_0.5",  0.0,  0.5,  0.0,  0.0),
    ("upstream_0.5",  0.0,  0.0,  0.5,  0.0),
    ("system_0.5",    0.0,  0.0,  0.0,  0.5),
    ("balanced_0.5",  0.5,  0.5,  0.5,  0.5),
    
    ("consumer_0.75",  0.75,  0.0,  0.0,  0.0),
    ("provider_0.75",  0.0,  0.75,  0.0,  0.0),
    ("upstream_0.75",  0.0,  0.0,  0.75,  0.0),
    ("system_0.75",    0.0,  0.0,  0.0,  0.75),
    ("balanced_0.75",  0.75,  0.75,  0.75,  0.75),
    
    # ("consumer_1.0",  1.0,  0.0,  0.0,  0.0),
    # ("provider_1.0",  0.0,  1.0,  0.0,  0.0),
    # ("upstream_1.0",  0.0,  0.0,  1.0,  0.0),
    # ("system_1.0",    0.0,  0.0,  0.0,  1.0),
    # ("balanced_1.0",  1.0,  1.0,  1.0,  1.0),
    
    # ("consumer_1.5",  1.5,  0.0,  0.0,  0.0),
    # ("provider_1.5",  0.0,  1.5,  0.0,  0.0),
    # ("upstream_1.5",  0.0,  0.0,  1.5,  0.0),
    # ("system_1.5",    0.0,  0.0,  0.0,  1.5),
    # ("balanced_1.5",  1.5,  1.5,  1.5,  1.5),
    
    ("consumer_2.0",  2.0,  0.0,  0.0,  0.0),
    ("provider_2.0",  0.0,  2.0,  0.0,  0.0),
    ("upstream_2.0",  0.0,  0.0,  2.0,  0.0),
    ("system_2.0",    0.0,  0.0,  0.0,  2.0),
    ("balanced_2.0",  2.0,  2.0,  2.0,  2.0),
    
    # ("consumer_3.0",  3.0,  0.0,  0.0,  0.0),
    # ("provider_3.0",  0.0,  3.0,  0.0,  0.0),
    # ("upstream_3.0",  0.0,  0.0,  3.0,  0.0),
    # ("system_3.0",    0.0,  0.0,  0.0,  3.0),
    # ("balanced_3.0",  3.0,  3.0,  3.0,  3.0),
    
    # ("consumer_4.0",  4.0,  0.0,  0.0,  0.0),
    # ("provider_4.0",  0.0,  4.0,  0.0,  0.0),
    # ("upstream_4.0",  0.0,  0.0,  4.0,  0.0),
    # ("system_4.0",    0.0,  0.0,  0.0,  4.0),
    # ("balanced_4.0",  4.0,  4.0,  4.0,  4.0),
    
    # ("consumer_5.0",  5.0,  0.0,  0.0,  0.0),
    # ("provider_5.0",  0.0,  5.0,  0.0,  0.0),
    # ("upstream_5.0",  0.0,  0.0,  5.0,  0.0),
    # ("system_5.0",    0.0,  0.0,  0.0,  5.0),
    # ("balanced_5.0",  5.0,  5.0,  5.0,  5.0),
    
    # ("prov_up_4.0",      0.0, 4.0, 4.0, 0.0),
    # ("cons_prov_4.0",    4.0, 4.0, 0.0, 0.0),
    # ("prov_up_sys_4.0",  0.0, 4.0, 4.0, 4.0),
    # ("cons_up_4.0",      4.0, 0.0, 4.0, 0.0),
    # ("cons_prov_up_4.0", 4.0, 4.0, 4.0, 0.0),
    
    # ("prov_up_1.0",      0.0, 1.0, 1.0, 0.0),
    # ("cons_prov_1.0",    1.0, 1.0, 0.0, 0.0),
    # ("prov_up_sys_1.0",  0.0, 1.0, 1.0, 1.0),
    # ("cons_up_1.0",      1.0, 0.0, 1.0, 0.0),
    # ("cons_prov_up_1.0", 1.0, 1.0, 1.0, 0.0),
]


def _run_rerank_and_eval(
    *,
    model_name: str,
    candidates: Dict[int, Dict[int, float]],
    test_interactions: Dict[int, Set[int]],
    metadata: dict,
    num_items: int,
    train_item_counter: dict,
    tail_ratio: float,
    advantaged_group_id: int,
    group_ndcg_map: Dict[int, float],
    alpha_cons: float,
    alpha_prov: float,
    alpha_up: float,
    alpha_sys: float,
    k: int,
    seed: int,
    candidate_size: int,
    output_dir: str,
    dataset_name: str = "ml100k_imdb",
) -> dict:

    print(f"\n α_cons={alpha_cons}  α_prov={alpha_prov}  "
          f"α_up={alpha_up}  α_sys={alpha_sys}")

    ordered_user_ids, item_matrix = cipfrs_rerank(
        candidates=candidates,
        user_consumer_group=metadata["user_consumer_group"],
        item_relevance=metadata["item_relevance"],
        item_provider_ids=metadata["item_production_ids"],
        item_actor_ids=metadata["item_actor_ids"],
        item_system_ids=metadata["item_system_ids"],
        item_contributors=metadata["item_contributors"],
        advantaged_group_id=advantaged_group_id,
        num_providers=metadata["num_providers"],
        num_actors=metadata["num_actors"],
        num_systems=metadata["num_systems"],
        k=k,
        alpha_cons=alpha_cons,
        alpha_prov=alpha_prov,
        alpha_up=alpha_up,
        alpha_sys=alpha_sys,
        seed=seed,
    )

    metrics = compute_all_metrics(
        item_matrix=item_matrix,
        ordered_user_ids=ordered_user_ids,
        test_interactions=test_interactions,
        metadata=metadata,
        num_items=num_items,
        train_item_counter=train_item_counter,
        tail_ratio=tail_ratio,
        dataset_name=dataset_name,
    )

    print_metrics_table(metrics, model_name, alpha_cons, alpha_prov,
                        alpha_up, alpha_sys)

    saved = save_results(
        metrics=metrics,
        model_name=model_name,
        alpha_cons=alpha_cons,
        alpha_prov=alpha_prov,
        alpha_up=alpha_up,
        alpha_sys=alpha_sys,
        seed=seed,
        k=k,
        candidate_size=candidate_size,
        advantaged_group_id=advantaged_group_id,
        group_ndcg_map=group_ndcg_map,
        output_dir=output_dir,
    )
    print(f"Saved to {saved}")
    return metrics


ALL_MODELS = ["Pop", "Random", "BPR", "EASE", "MultiVAE", "LightGCN"]


def _run_one_model(model_name: str, args) -> None:
    print(f"Model: {model_name}")

    dataset_name = args.dataset
    subdir = _dataset_subdir(dataset_name)

    config_path = args.config or f"../dataset/output/recbole/{subdir}.yaml"
    output_dir = args.output_dir or f"./reranker_results/{subdir}/"

    config, dataset, train_data, valid_data, test_data, model = load_recbole(
        model_name=model_name,
        config_path=config_path,
        checkpoint_arg=args.checkpoint,
        k=args.k,
        dataset_name=dataset_name,
    )

    train_interactions, test_interactions = build_interaction_sets(
        dataset, train_data, test_data
    )
    _, valid_interactions = build_interaction_sets(dataset, train_data, valid_data)
    test_user_ids = list(test_interactions.keys())
    print(f"Test users: {len(test_user_ids)}")

    print("Generating candidate scores ...")
    candidates = generate_candidates(
        model=model,
        config=config,
        dataset=dataset,
        test_user_ids=test_user_ids,
        train_interactions=train_interactions,
        valid_interactions=valid_interactions,
        candidate_size=args.candidate_size,
    )

    print("Loading metadata ...")
    metadata = load_metadata(config, dataset, train_data)

    advantaged_group_id, group_ndcg_map = determine_advantaged_group(
        candidates=candidates,
        test_interactions=test_interactions,
        user_consumer_group=metadata["user_consumer_group"],
        k=args.k,
    )

    num_items = dataset.num(config["ITEM_ID_FIELD"])
    train_item_counter = dict(train_data._dataset.item_counter)
    try:
        tail_ratio = float(config["tail_ratio"])
        if tail_ratio <= 0:
            tail_ratio = 0.8
    except (KeyError, TypeError):
        tail_ratio = 0.8

    shared_kwargs = dict(
        model_name=model_name,
        candidates=candidates,
        test_interactions=test_interactions,
        metadata=metadata,
        num_items=num_items,
        train_item_counter=train_item_counter,
        tail_ratio=tail_ratio,
        advantaged_group_id=advantaged_group_id,
        group_ndcg_map=group_ndcg_map,
        k=args.k,
        seed=args.seed,
        candidate_size=args.candidate_size,
        output_dir=output_dir,
        dataset_name=dataset_name,
    )

    if args.run_all_configs:
        print(f"\n Running {len(CONFIGS)} configurations for '{model_name}' ...")
        for cfg_name, a_cons, a_prov, a_up, a_sys in CONFIGS:
            print(f"\n Config: {cfg_name}")
            _run_rerank_and_eval(
                alpha_cons=a_cons,
                alpha_prov=a_prov,
                alpha_up=a_up,
                alpha_sys=a_sys,
                **shared_kwargs,
            )
        print(f"\n All {len(CONFIGS)} configurations complete for '{model_name}'.")
    else:
        _run_rerank_and_eval(
            alpha_cons=args.alpha_cons,
            alpha_prov=args.alpha_prov,
            alpha_up=args.alpha_up,
            alpha_sys=args.alpha_sys,
            **shared_kwargs,
        )


def main() -> None:
    args = parse_args()

    if args.candidate_size <= args.k:
        sys.exit(
            f"Error: candidate_size ({args.candidate_size}) must be "
            f"strictly greater than k ({args.k})."
        )

    if not args.run_all_models and args.model is None:
        sys.exit("Error: --model is required unless --run_all_models is set.")

    models = ALL_MODELS if args.run_all_models else [args.model]
    for model_name in models:
        _run_one_model(model_name, args)

    if args.run_all_models:
        print(f"\n All {len(models)} models complete.")

if __name__ == "__main__":
    main()
