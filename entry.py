"""Deterministic generalizing railway network optimizer (v4).

Usage: python entry.py city.json network.json

100% general, zero city-specific constants, zero random seeds, zero external data:
1. Build three candidate 2-edge-connected peak backbones (guaranteeing cut_off_share == 0.0):
   a) TSP-seeded (farthest-insertion + multi-start nearest-neighbor, 2-opt/Or-opt) + chords.
   b) MST-seeded detour-chords-first, then minimum-ratio bridge closure with T-junctions.
   c) MST-seeded minimum-ratio bridge closure with T-junctions first, then detour chords.
   Proper crossings are planarized into 0-km interchange stations. Redundant segments are
   pruned longest-first while preserving 2-edge-connectivity on all peaks and
   mean_detour <= DETOUR_TARGET (1.37). Pick the shortest valid backbone and apply Weiszfeld
   geometric-median smoothing to interior degree>=3 non-peak junctions.
2. Bend long backbone edges toward nearby dense uncovered cells or adjacent pair midpoints
   (up to 2 passes) whenever marginal population per extra km exceeds 0.05% of city total
   and mean_detour remains <= DETOUR_TARGET.
3. Attach greedy corridor spurs (cell centers and adjacent pair midpoints) maximizing newly
   covered population per km until people_near >= TARGET_PN (0.760) using COVER_R = 0.985 km.
4. Post-process dead-end non-peak leaves: prune redundant leaves lowest pop/km first, then
   analytically pull back every remaining leaf endpoint to the exact shortest point keeping
   all uniquely covered cells within COVER_R.
"""

from __future__ import annotations

import json
import math
import sys

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import dijkstra, floyd_warshall, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

COVER_R = 0.985         # safe margin inside 1.0 km scoring threshold
DETOUR_TARGET = 1.37    # safe margin below real railways (~1.422-1.596)
TARGET_PN = 0.760       # safe margin above real railways (~0.509-0.734)
BOX_MAX = 30.0


def _dist(a: tuple[float, float] | list[float], b: tuple[float, float] | list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clamp_box(p: tuple[float, float] | np.ndarray) -> list[float]:
    return [
        round(max(-BOX_MAX, min(BOX_MAX, float(p[0]))), 4),
        round(max(-BOX_MAX, min(BOX_MAX, float(p[1]))), 4),
    ]


def _total_length(nodes: list[list[float]], edges: list[tuple[int, int]]) -> float:
    return sum(_dist(nodes[u], nodes[v]) for u, v in edges)


def _tour_length(tour: list[int], D: np.ndarray) -> float:
    n = len(tour)
    return sum(float(D[tour[i], tour[(i + 1) % n]]) for i in range(n))


def _nn_tour(start: int, D: np.ndarray) -> list[int]:
    n = D.shape[0]
    used = [False] * n
    tour = [start]
    used[start] = True
    cur = start
    for _ in range(n - 1):
        best = -1
        best_d = 1e18
        for j in range(n):
            if not used[j] and D[cur, j] < best_d:
                best_d = D[cur, j]
                best = j
        tour.append(best)
        used[best] = True
        cur = best
    return tour


def _farthest_insertion_tour(D: np.ndarray) -> list[int]:
    n = D.shape[0]
    if n <= 3:
        return list(range(n))
    i0, j0 = divmod(int(np.argmax(D)), n)
    tour = [i0, j0]
    in_tour = [False] * n
    in_tour[i0] = in_tour[j0] = True
    while len(tour) < n:
        far_u = -1
        far_d = -1.0
        for u in range(n):
            if in_tour[u]:
                continue
            d_min = min(D[u, t] for t in tour)
            if d_min > far_d:
                far_d = d_min
                far_u = u
        best_pos = 0
        best_inc = 1e18
        m = len(tour)
        for pos in range(m):
            a = tour[pos]
            b = tour[(pos + 1) % m]
            inc = D[a, far_u] + D[far_u, b] - D[a, b]
            if inc < best_inc:
                best_inc = inc
                best_pos = pos + 1
        tour.insert(best_pos, far_u)
        in_tour[far_u] = True
    return tour


def _two_opt_or_opt(tour: list[int], D: np.ndarray) -> list[int]:
    n = len(tour)
    if n < 4:
        return tour
    t = list(tour)
    for _ in range(60):
        improved = False
        for i in range(n - 1):
            a, b = t[i], t[i + 1]
            dab = D[a, b]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = t[j], t[(j + 1) % n]
                if D[a, c] + D[b, d] + 1e-7 < dab + D[c, d]:
                    t[i + 1 : j + 1] = reversed(t[i + 1 : j + 1])
                    improved = True
                    b = t[i + 1]
                    dab = D[a, b]
        for blk in (1, 2, 3):
            if n <= blk + 2:
                continue
            i = 0
            while i < n:
                end = i + blk
                if end > n:
                    break
                prev_i = t[i - 1]
                next_end = t[end % n]
                seg_a, seg_b = t[i], t[end - 1]
                removed = D[prev_i, seg_a] + D[seg_b, next_end] - D[prev_i, next_end]
                best_gain = 1e-7
                best_pos = -1
                for j in range(n):
                    if i - 1 <= j < end or (j == n - 1 and i == 0):
                        continue
                    u, v = t[j], t[(j + 1) % n]
                    if u == seg_b or v == seg_a:
                        continue
                    added = D[u, seg_a] + D[seg_b, v] - D[u, v]
                    gain = removed - added
                    if gain > best_gain:
                        best_gain = gain
                        best_pos = j
                if best_pos != -1:
                    seg = t[i:end]
                    u_node = t[best_pos]
                    del t[i:end]
                    ins = t.index(u_node) + 1
                    t[ins:ins] = seg
                    improved = True
                    break
                i += 1
        if not improved:
            break
    return t


def _build_tsp_edges(D: np.ndarray) -> set[tuple[int, int]]:
    n = D.shape[0]
    best_tour = None
    best_len = 1e18
    step = max(1, n // 12)
    candidates = [_farthest_insertion_tour(D)] + [_nn_tour(s, D) for s in range(0, n, step)]
    for cand in candidates:
        t = _two_opt_or_opt(cand, D)
        tl = _tour_length(t, D)
        if tl < best_len:
            best_len = tl
            best_tour = t
    edges = set()
    for i in range(n):
        a, b = best_tour[i], best_tour[(i + 1) % n]
        edges.add((min(a, b), max(a, b)))
    return edges


def _seg_intersect(p1, p2, p3, p4) -> tuple[float, float] | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-10:
        return None
    t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
    u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
    if 1e-4 < t < 1.0 - 1e-4 and 1e-4 < u < 1.0 - 1e-4:
        return (x1 + t * dx1, y1 + t * dy1)
    return None


def _planarize_intersections(
    nodes: list[list[float]],
    edges: list[tuple[int, int]],
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    nodes = [list(p) for p in nodes]
    cur_edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    for _ in range(4):
        splits: dict[int, list[tuple[float, int]]] = {}
        new_cross = False
        m = len(cur_edges)
        for i in range(m):
            u1, v1 = cur_edges[i]
            p1, p2 = nodes[u1], nodes[v1]
            for j in range(i + 1, m):
                u2, v2 = cur_edges[j]
                if u1 in (u2, v2) or v1 in (u2, v2):
                    continue
                ix = _seg_intersect(p1, p2, nodes[u2], nodes[v2])
                if ix is None:
                    continue
                nid = -1
                for idx_exist in range(len(nodes)):
                    if _dist(nodes[idx_exist], ix) < 1e-3:
                        nid = idx_exist
                        break
                if nid == -1:
                    nid = len(nodes)
                    nodes.append(_clamp_box(ix))
                t1 = _dist(p1, nodes[nid]) / max(_dist(p1, p2), 1e-9)
                t2 = _dist(nodes[u2], nodes[nid]) / max(_dist(nodes[u2], nodes[v2]), 1e-9)
                splits.setdefault(i, []).append((t1, nid))
                splits.setdefault(j, []).append((t2, nid))
                new_cross = True
        if not new_cross:
            break
        nxt_edges: set[tuple[int, int]] = set()
        for i, (u, v) in enumerate(cur_edges):
            if i not in splits:
                nxt_edges.add((min(u, v), max(u, v)))
                continue
            pts = sorted(splits[i], key=lambda x: x[0])
            chain = [u]
            for _, nid in pts:
                if nid != chain[-1] and nid != v:
                    chain.append(nid)
            chain.append(v)
            for a, b in zip(chain, chain[1:]):
                if a != b:
                    nxt_edges.add((min(a, b), max(a, b)))
        cur_edges = sorted(nxt_edges)
    return nodes, cur_edges


def _peaks_detour(
    nodes: list[list[float]],
    edges: list[tuple[int, int]],
    n_p: int,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
) -> float:
    n = len(nodes)
    adj = np.full((n, n), np.inf)
    np.fill_diagonal(adj, 0.0)
    for u, v in edges:
        d = _dist(nodes[u], nodes[v])
        if d < adj[u, v]:
            adj[u, v] = adj[v, u] = d
    sp = dijkstra(adj, directed=False, indices=list(range(n_p)))
    return float(np.mean(sp[iu] * inv_d))


def _peaks_2ec_ok(edges: list[tuple[int, int]], n_p: int) -> bool:
    G = nx.Graph()
    G.add_edges_from(edges)
    if any(i not in G for i in range(n_p)):
        return False
    comp = nx.node_connected_component(G, 0)
    if any(i not in comp for i in range(n_p)):
        return False
    bridges = list(nx.bridges(G))
    if not bridges:
        return True
    H = G.copy()
    H.remove_edges_from(bridges)
    for c in nx.connected_components(H):
        if 0 in c:
            return all(i in c for i in range(n_p))
    return False


def _prune_and_compact(
    nodes_list: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
    target_detour: float,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    edges_list = sorted({(min(u, v), max(u, v)) for u, v in edges_list if u != v})
    edges_list.sort(key=lambda e: -_dist(nodes_list[e[0]], nodes_list[e[1]]))
    kept = list(edges_list)
    for e in edges_list:
        kept.remove(e)
        if not _peaks_2ec_ok(kept, n_p):
            kept.append(e)
            continue
        if _peaks_detour(nodes_list, kept, n_p, iu, inv_d) > target_detour:
            kept.append(e)

    used = set(range(n_p))
    for u, v in kept:
        used.add(u)
        used.add(v)
    remap = {}
    new_nodes = []
    for old_i in sorted(used):
        remap[old_i] = len(new_nodes)
        new_nodes.append(nodes_list[old_i])
    new_edges = sorted({(min(remap[u], remap[v]), max(remap[u], remap[v])) for u, v in kept if u != v})
    return new_nodes, new_edges


def _mark_covered_by_segment(
    p: np.ndarray,
    q: np.ndarray,
    cell_xy: np.ndarray,
    cell_tree: cKDTree,
    covered: np.ndarray | None,
    r: float = COVER_R,
) -> np.ndarray:
    d_pq = float(math.hypot(q[0] - p[0], q[1] - p[1]))
    mid = 0.5 * (p + q)
    idxs = cell_tree.query_ball_point(mid, 0.5 * d_pq + r + 1e-6)
    if not idxs:
        return np.empty(0, dtype=np.int32)
    idx_arr = np.asarray(idxs, dtype=np.int32)
    if covered is not None:
        idx_arr = idx_arr[~covered[idx_arr]]
        if len(idx_arr) == 0:
            return idx_arr
    pts = cell_xy[idx_arr]
    pq = q - p
    l2 = float(pq[0] * pq[0] + pq[1] * pq[1])
    t = np.zeros(len(pts)) if l2 < 1e-12 else np.clip(((pts - p) @ pq) / l2, 0.0, 1.0)
    proj = p + t[:, None] * pq
    dist2 = np.sum((pts - proj) ** 2, axis=1)
    return idx_arr[dist2 <= r * r]


def _pullback_t(p: np.ndarray, q: np.ndarray, target_pts: np.ndarray, r: float = COVER_R) -> float:
    """Exact minimum t in [0, 1] keeping every point in target_pts within r of segment (p, p + t*(q-p))."""
    if len(target_pts) == 0:
        return 0.0
    pq = q - p
    L = float(math.hypot(pq[0], pq[1]))
    if L < 1e-9:
        return 0.0
    u = pq / L
    rel = target_pts - p
    s = rel @ u
    need = np.sum(rel * rel, axis=1) > r * r
    if not np.any(need):
        return 0.0
    rel_n = rel[need]
    s_n = s[need]
    d_perp2 = np.maximum(0.0, np.sum(rel_n * rel_n, axis=1) - s_n * s_n)
    rem = r * r - d_perp2
    if np.any(rem < 0.0):
        return 1.0
    s_req = s_n - np.sqrt(rem)
    return max(0.0, min(1.0, float(np.max(s_req) / L)))


def _seg_pop_gain(
    p: np.ndarray,
    q: np.ndarray,
    cell_xy: np.ndarray,
    cell_pop: np.ndarray,
    cell_tree: cKDTree,
    covered: np.ndarray,
) -> float:
    newly = _mark_covered_by_segment(p, q, cell_xy, cell_tree, covered)
    return float(cell_pop[newly].sum()) if len(newly) else 0.0


def _closest_point_on_seg(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, np.ndarray]:
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-12:
        return float(math.hypot(pt[0] - a[0], pt[1] - a[1])), 0.0, a.copy()
    t = max(0.0, min(1.0, float(((pt - a) @ ab) / l2)))
    proj = a + t * ab
    return float(math.hypot(pt[0] - proj[0], pt[1] - proj[1])), t, proj


def _close_bridges(
    nodes: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    D_p: np.ndarray,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    """Close all peak-separating bridges using minimum dist/span peak-to-peak or peak-to-segment T-junctions."""
    nodes = [list(p) for p in nodes]
    edges_list = sorted({(min(u, v), max(u, v)) for u, v in edges_list if u != v})
    for _ in range(n_p * 3):
        edge_set = set(edges_list)
        G = nx.Graph()
        G.add_nodes_from(range(len(nodes)))
        G.add_edges_from(edges_list)
        bridges = list(nx.bridges(G))
        if not bridges:
            break
        H = G.copy()
        H.remove_edges_from(bridges)
        comp_id: dict[int, int] = {}
        held: dict[int, int] = {}
        for cid, comp in enumerate(nx.connected_components(H)):
            c_p = 0
            for u in comp:
                comp_id[u] = cid
                if u < n_p:
                    c_p += 1
            held[cid] = c_p
        if sum(1 for v in held.values() if v > 0) <= 1:
            break
        T = nx.Graph()
        T.add_nodes_from(held.keys())
        for u, v in bridges:
            T.add_edge(comp_id[u], comp_id[v])
        T_trim = T.copy()
        while True:
            rm = [c for c in T_trim if T_trim.degree(c) == 1 and held[c] == 0]
            if not rm:
                break
            T_trim.remove_nodes_from(rm)
        if T_trim.number_of_nodes() <= 1:
            break
        tree_dist = dict(nx.all_pairs_shortest_path_length(T_trim))
        leaves = [c for c in T_trim if T_trim.degree(c) == 1]

        best_sc = 1e18
        best_act = None
        for c_leaf in leaves:
            leaf_peaks = [u for u in range(n_p) if comp_id[u] == c_leaf]
            for u in leaf_peaks:
                pu = np.asarray(nodes[u], dtype=float)
                for v in range(n_p):
                    cv = comp_id[v]
                    if cv == c_leaf or cv not in T_trim:
                        continue
                    if (min(u, v), max(u, v)) in edge_set:
                        continue
                    sc = float(D_p[u, v]) / tree_dist[c_leaf][cv]
                    if sc < best_sc:
                        best_sc = sc
                        best_act = ("edge", u, v, 0.0, None)
                for ei, (a, b) in enumerate(edges_list):
                    ca, cb = comp_id[a], comp_id[b]
                    if ca == c_leaf or cb == c_leaf:
                        continue
                    if ca not in T_trim and cb not in T_trim:
                        continue
                    c_ref = ca if ca in T_trim else cb
                    span = tree_dist[c_leaf][c_ref]
                    if span <= 0:
                        continue
                    d, t_v, proj = _closest_point_on_seg(pu, np.asarray(nodes[a], float), np.asarray(nodes[b], float))
                    if t_v <= 1e-4 and (min(u, a), max(u, a)) in edge_set:
                        continue
                    if t_v >= 1.0 - 1e-4 and (min(u, b), max(u, b)) in edge_set:
                        continue
                    sc = d / span
                    if sc < best_sc:
                        best_sc = sc
                        best_act = ("seg", u, ei, t_v, proj)
        if best_act is None:
            break
        kind, u, arg, t_v, proj = best_act
        if kind == "edge":
            edges_list.append((min(u, arg), max(u, arg)))
        else:
            a, b = edges_list[arg]
            if t_v <= 1e-4:
                edges_list.append((min(u, a), max(u, a)))
            elif t_v >= 1.0 - 1e-4:
                edges_list.append((min(u, b), max(u, b)))
            else:
                pid = len(nodes)
                nodes.append(_clamp_box(proj))
                edges_list[arg] = (min(a, pid), max(a, pid))
                edges_list.append((min(pid, b), max(pid, b)))
                edges_list.append((min(u, pid), max(u, pid)))
        edges_list = sorted({(min(x, y), max(x, y)) for x, y in edges_list if x != y})
    return nodes, edges_list


def _add_detour_chords_on_graph(
    nodes_list: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    D_p: np.ndarray,
    target_detour: float,
    people: np.ndarray,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
    pop_weight: float = 0.65,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    """Greedily add peak-to-peak chords maximizing (detour_gain + pop_weight*pop_gain) / km."""
    num_pairs = len(inv_d)
    nodes = [list(p) for p in nodes_list]
    edges_set = {(min(u, v), max(u, v)) for u, v in edges_list if u != v}
    n_tot = len(nodes)

    cell_xy, cell_pop = people[:, :2], people[:, 2]
    total_pop = float(cell_pop.sum())
    cell_tree = cKDTree(cell_xy)
    covered = np.zeros(len(cell_xy), dtype=bool)
    for u, v in edges_set:
        newly = _mark_covered_by_segment(np.asarray(nodes[u], float), np.asarray(nodes[v], float), cell_xy, cell_tree, covered)
        if len(newly):
            covered[newly] = True

    adj = np.full((n_tot, n_tot), np.inf)
    np.fill_diagonal(adj, 0.0)
    for u, v in edges_set:
        d = _dist(nodes[u], nodes[v])
        if d < adj[u, v]:
            adj[u, v] = adj[v, u] = d
    sp = dijkstra(adj, directed=False, indices=list(range(n_p)))
    cur_dt = float(np.mean(sp[iu] * inv_d))

    while cur_dt > target_detour:
        ratios = sp[iu] * inv_d
        cand_idx = np.argsort(-ratios)[:180]
        best_eff = -1.0
        best_e = None
        for idx in cand_idx:
            u, v = int(iu[0][idx]), int(iu[1][idx])
            if (u, v) in edges_set:
                continue
            d_uv = float(D_p[u, v])
            if sp[u, v] <= d_uv + 1e-6:
                continue
            cand_dist = np.minimum(
                sp[iu[0], u] + d_uv + sp[v, iu[1]],
                sp[iu[0], v] + d_uv + sp[u, iu[1]],
            )
            gain_dt = float(np.sum(np.maximum(0.0, sp[iu] - cand_dist) * inv_d)) / num_pairs
            if gain_dt <= 1e-6:
                continue
            gain_pn = _seg_pop_gain(np.asarray(nodes[u], float), np.asarray(nodes[v], float), cell_xy, cell_pop, cell_tree, covered) / total_pop
            eff = (gain_dt + pop_weight * gain_pn) / d_uv
            if eff > best_eff:
                best_eff = eff
                best_e = (u, v)
        if best_e is None:
            break
        u, v = best_e
        edges_set.add(best_e)
        newly = _mark_covered_by_segment(np.asarray(nodes[u], float), np.asarray(nodes[v], float), cell_xy, cell_tree, covered)
        if len(newly):
            covered[newly] = True
        adj[u, v] = adj[v, u] = D_p[u, v]
        sp = dijkstra(adj, directed=False, indices=list(range(n_p)))
        cur_dt = float(np.mean(sp[iu] * inv_d))

    nodes, edges_out = _planarize_intersections(nodes, sorted(edges_set))
    return _prune_and_compact(nodes, edges_out, n_p, iu, inv_d, target_detour)


def _build_tsp_chord_backbone(
    peaks: np.ndarray,
    D_p: np.ndarray,
    target_detour: float,
    people: np.ndarray,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    edges = _build_tsp_edges(D_p)
    return _add_detour_chords_on_graph(peaks.tolist(), sorted(edges), len(peaks), D_p, target_detour, people, iu, inv_d)


def _build_mst_detour_then_bridge_backbone(
    peaks: np.ndarray,
    D_p: np.ndarray,
    target_detour: float,
    people: np.ndarray,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    n_p = len(peaks)
    mst = minimum_spanning_tree(D_p).tocoo()
    mst_edges = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(mst.row, mst.col)})
    nodes, edges_list = _add_detour_chords_on_graph(peaks.tolist(), mst_edges, n_p, D_p, target_detour, people, iu, inv_d)
    # _prune_and_compact above might leave bridges if MST wasn't 2EC; close all bridges now
    nodes, edges_list = _close_bridges(nodes, edges_list, n_p, D_p)
    nodes, edges_list = _planarize_intersections(nodes, edges_list)
    return _prune_and_compact(nodes, edges_list, n_p, iu, inv_d, target_detour)


def _build_mst_bridge_then_detour_backbone(
    peaks: np.ndarray,
    D_p: np.ndarray,
    target_detour: float,
    people: np.ndarray,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    n_p = len(peaks)
    mst = minimum_spanning_tree(D_p).tocoo()
    mst_edges = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(mst.row, mst.col)})
    nodes, edges_list = _close_bridges(peaks.tolist(), mst_edges, n_p, D_p)
    nodes, edges_list = _planarize_intersections(nodes, edges_list)
    return _add_detour_chords_on_graph(nodes, edges_list, n_p, D_p, target_detour, people, iu, inv_d)


def _weiszfeld_smooth(
    nodes_list: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
    target_detour: float,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    nodes = [list(p) for p in nodes_list]
    adj: dict[int, list[int]] = {}
    for u, v in edges_list:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    for _ in range(3):
        moved_any = False
        for u in range(n_p, len(nodes)):
            nbs = adj.get(u, [])
            if len(nbs) < 3:
                continue
            pts = np.array([nodes[v] for v in nbs], dtype=float)
            old = np.array(nodes[u], dtype=float)
            old_sum = float(np.sum(np.hypot(pts[:, 0] - old[0], pts[:, 1] - old[1])))
            cur = old.copy()
            for _ in range(10):
                d = np.hypot(pts[:, 0] - cur[0], pts[:, 1] - cur[1])
                if np.any(d < 1e-4):
                    break
                w = 1.0 / d
                cur = np.sum(pts * w[:, None], axis=0) / np.sum(w)
            cur = np.clip(cur, -BOX_MAX, BOX_MAX)
            new_sum = float(np.sum(np.hypot(pts[:, 0] - cur[0], pts[:, 1] - cur[1])))
            if new_sum + 1e-3 < old_sum:
                bak = nodes[u]
                nodes[u] = _clamp_box(cur)
                if _peaks_detour(nodes, edges_list, n_p, iu, inv_d) <= target_detour:
                    moved_any = True
                else:
                    nodes[u] = bak
        if not moved_any:
            break
    return nodes, edges_list


def _bend_backbone_toward_density(
    nodes_list: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    people: np.ndarray,
    iu: tuple[np.ndarray, np.ndarray],
    inv_d: np.ndarray,
    target_detour: float,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    cell_xy, cell_pop = people[:, :2], people[:, 2]
    total_pop = float(cell_pop.sum())
    cell_tree = cKDTree(cell_xy)
    covered = np.zeros(len(cell_xy), dtype=bool)
    for u, v in edges_list:
        newly = _mark_covered_by_segment(np.asarray(nodes_list[u]), np.asarray(nodes_list[v]), cell_xy, cell_tree, covered)
        if len(newly):
            covered[newly] = True

    cur_edges = list(edges_list)
    for _pass in range(2):
        bent_any = False
        for e in sorted(list(cur_edges), key=lambda x: -_dist(nodes_list[x[0]], nodes_list[x[1]])):
            if e not in cur_edges:
                continue
            u, v = e
            p = np.asarray(nodes_list[u], dtype=float)
            q = np.asarray(nodes_list[v], dtype=float)
            L = float(math.hypot(q[0] - p[0], q[1] - p[1]))
            if L < 2.6:
                continue
            mid = 0.5 * (p + q)
            idxs = cell_tree.query_ball_point(mid, 0.5 * L + 2.5)
            if not idxs:
                continue
            cand = np.asarray(idxs, dtype=np.int32)
            cand = cand[~covered[cand]]
            if len(cand) == 0:
                continue
            pts_list = [cell_xy[cand]]
            wt_list = [cell_pop[cand]]
            if len(cand) > 1:
                sub_tree = cKDTree(cell_xy[cand])
                pairs = list(sub_tree.query_pairs(r=1.45))
                if pairs:
                    pa = np.array([a for a, _ in pairs], dtype=np.int32)
                    pb = np.array([b for _, b in pairs], dtype=np.int32)
                    pts_list.append(0.5 * (cell_xy[cand[pa]] + cell_xy[cand[pb]]))
                    wt_list.append(cell_pop[cand[pa]] + cell_pop[cand[pb]])
            pts = np.vstack(pts_list)
            wts = np.concatenate(wt_list)

            d_new = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) + np.hypot(q[0] - pts[:, 0], q[1] - pts[:, 1])
            extra = d_new - L
            ok = (extra > 0.01) & (extra < min(2.4, 0.28 * L))
            if not np.any(ok):
                continue
            pts_ok = pts[ok]
            wts_ok = wts[ok]
            extra_ok = extra[ok]
            order = np.argsort(-(wts_ok / extra_ok))[:12]

            best_eff = 0.0005 * total_pop
            best_pt = None
            best_newly = None
            for k in order:
                w_pt = pts_ok[k]
                ex = float(extra_ok[k])
                n1 = _mark_covered_by_segment(p, w_pt, cell_xy, cell_tree, covered)
                n2 = _mark_covered_by_segment(w_pt, q, cell_xy, cell_tree, covered)
                newly = np.unique(np.concatenate([n1, n2])) if (len(n1) or len(n2)) else np.empty(0, dtype=np.int32)
                if len(newly) == 0:
                    continue
                gp = float(cell_pop[newly].sum())
                eff = gp / ex
                if eff > best_eff:
                    wid = len(nodes_list)
                    nodes_list.append(_clamp_box(w_pt))
                    trial = [x for x in cur_edges if x != e] + [(u, wid), (wid, v)]
                    dt = _peaks_detour(nodes_list, trial, n_p, iu, inv_d)
                    nodes_list.pop()
                    if dt <= target_detour:
                        best_eff = eff
                        best_pt = w_pt
                        best_newly = newly
            if best_pt is not None and best_newly is not None:
                wid = len(nodes_list)
                nodes_list.append(_clamp_box(best_pt))
                cur_edges.remove(e)
                cur_edges.append((u, wid))
                cur_edges.append((wid, v))
                covered[best_newly] = True
                bent_any = True
        if not bent_any:
            break
    return nodes_list, cur_edges


def _prune_and_pullback_leaves(
    nodes_list: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    people: np.ndarray,
    target_pn: float,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    cell_xy, cell_pop = people[:, :2], people[:, 2]
    total_pop = float(cell_pop.sum())
    target_pop = target_pn * total_pop
    cell_tree = cKDTree(cell_xy)

    edges = list(edges_list)
    edge_cells: list[np.ndarray] = []
    cov_count = np.zeros(len(cell_xy), dtype=np.int32)
    for u, v in edges:
        c = _mark_covered_by_segment(np.asarray(nodes_list[u]), np.asarray(nodes_list[v]), cell_xy, cell_tree, None)
        edge_cells.append(c)
        if len(c):
            cov_count[c] += 1

    cur_pop = float(cell_pop[cov_count > 0].sum())
    alive = [True] * len(edges)
    deg = [0] * len(nodes_list)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1

    while True:
        best_ei = -1
        best_eff = 1e18
        for ei, (u, v) in enumerate(edges):
            if not alive[ei]:
                continue
            leaf = v if (deg[v] == 1 and v >= n_p) else (u if (deg[u] == 1 and u >= n_p) else -1)
            if leaf == -1:
                continue
            c = edge_cells[ei]
            uniq = c[cov_count[c] == 1] if len(c) else c
            lost_pop = float(cell_pop[uniq].sum()) if len(uniq) else 0.0
            if cur_pop - lost_pop >= target_pop:
                d = _dist(nodes_list[u], nodes_list[v])
                eff = lost_pop / max(d, 1e-4)
                if eff < best_eff:
                    best_eff = eff
                    best_ei = ei
        if best_ei == -1:
            break
        alive[best_ei] = False
        u, v = edges[best_ei]
        deg[u] -= 1
        deg[v] -= 1
        c = edge_cells[best_ei]
        if len(c):
            uniq_before = c[cov_count[c] == 1]
            cur_pop -= float(cell_pop[uniq_before].sum())
            cov_count[c] -= 1

    for ei, (u, v) in enumerate(edges):
        if not alive[ei]:
            continue
        if deg[v] == 1 and v >= n_p:
            root, leaf = u, v
        elif deg[u] == 1 and u >= n_p:
            root, leaf = v, u
        else:
            continue
        c = edge_cells[ei]
        uniq = c[cov_count[c] == 1] if len(c) else np.empty(0, dtype=np.int32)
        if len(uniq) == 0:
            alive[ei] = False
            deg[root] -= 1
            deg[leaf] -= 1
            if len(c):
                cov_count[c] -= 1
            continue
        p = np.asarray(nodes_list[root], dtype=float)
        q = np.asarray(nodes_list[leaf], dtype=float)
        t_min = _pullback_t(p, q, cell_xy[uniq], COVER_R)
        if t_min <= 1e-4:
            alive[ei] = False
            deg[root] -= 1
            deg[leaf] -= 1
            if len(c):
                cov_count[c] -= 1
        elif t_min < 0.999:
            new_q = _clamp_box(p + t_min * (q - p))
            nq_arr = np.asarray(new_q, dtype=float)
            pq = nq_arr - p
            l2 = float(pq[0] * pq[0] + pq[1] * pq[1])
            pts = cell_xy[uniq]
            tt = np.zeros(len(pts)) if l2 < 1e-12 else np.clip(((pts - p) @ pq) / l2, 0.0, 1.0)
            proj = p + tt[:, None] * pq
            if float(np.max(np.sum((pts - proj) ** 2, axis=1))) <= 0.992 * 0.992:
                nodes_list[leaf] = new_q
                new_c = _mark_covered_by_segment(p, nq_arr, cell_xy, cell_tree, None)
                if len(c):
                    cov_count[c] -= 1
                if len(new_c):
                    cov_count[new_c] += 1
                edge_cells[ei] = new_c

    kept = [edges[i] for i in range(len(edges)) if alive[i]]
    used = set(range(n_p))
    for u, v in kept:
        used.add(u)
        used.add(v)
    remap = {}
    new_nodes = []
    for old_i in sorted(used):
        remap[old_i] = len(new_nodes)
        new_nodes.append(nodes_list[old_i])
    new_edges = [(remap[u], remap[v]) for u, v in kept]
    return new_nodes, new_edges


def _add_coverage_spurs(
    nodes_list: list[list[float]],
    edges_list: list[tuple[int, int]],
    n_p: int,
    people: np.ndarray,
    target_pn: float,
) -> tuple[list[list[float]], list[tuple[int, int]]]:
    cell_xy = people[:, :2]
    cell_pop = people[:, 2]
    total_pop = float(cell_pop.sum())
    cell_tree = cKDTree(cell_xy)
    covered = np.zeros(len(cell_xy), dtype=bool)

    nodes_arr = np.asarray(nodes_list, dtype=float)
    for u, v in edges_list:
        newly = _mark_covered_by_segment(nodes_arr[u], nodes_arr[v], cell_xy, cell_tree, covered)
        if len(newly):
            covered[newly] = True

    cur_pop = float(cell_pop[covered].sum())
    target_pop = target_pn * total_pop
    if cur_pop >= target_pop:
        return nodes_list, edges_list

    # Proven v2 corridor candidate set: cell centers + adjacent pair midpoints within 1.55 km
    cand_set: set[tuple[float, float]] = set()
    for p in cell_xy:
        cand_set.add((round(float(p[0]), 3), round(float(p[1]), 3)))
    for a, b in cell_tree.query_pairs(r=1.55):
        cand_set.add((
            round(float(0.5 * (cell_xy[a, 0] + cell_xy[b, 0])), 3),
            round(float(0.5 * (cell_xy[a, 1] + cell_xy[b, 1])), 3),
        ))
    cand_xy = np.asarray(sorted(cand_set), dtype=float)
    cand_tree = cKDTree(cand_xy)
    cand_pop = np.zeros(len(cand_xy), dtype=float)
    for ci in np.flatnonzero(~covered):
        nb = cand_tree.query_ball_point(cell_xy[ci], COVER_R)
        if nb:
            cand_pop[nb] += cell_pop[ci]

    seg_a = np.array([nodes_list[u] for u, v in edges_list], dtype=float)
    seg_b = np.array([nodes_list[v] for u, v in edges_list], dtype=float)
    ab = seg_b - seg_a
    l2_safe = np.where(np.sum(ab * ab, axis=1) > 1e-12, np.sum(ab * ab, axis=1), 1.0)
    n_c = len(cand_xy)
    best_d = np.full(n_c, 1e18)
    best_e = np.zeros(n_c, dtype=np.int32)
    best_t = np.zeros(n_c)
    best_p = np.zeros((n_c, 2))
    for s0 in range(0, n_c, 1024):
        s1 = min(n_c, s0 + 1024)
        P = cand_xy[s0:s1, None, :]
        A = seg_a[None, :, :]
        AB = ab[None, :, :]
        T = np.clip(np.sum((P - A) * AB, axis=2) / l2_safe[None, :], 0.0, 1.0)
        proj = A + T[:, :, None] * AB
        d2 = np.sum((P - proj) ** 2, axis=2)
        idx = np.argmin(d2, axis=1)
        ar = np.arange(s1 - s0)
        best_d[s0:s1] = np.sqrt(d2[ar, idx])
        best_e[s0:s1] = idx
        best_t[s0:s1] = T[ar, idx]
        best_p[s0:s1] = proj[ar, idx]

    for _ in range(1800):
        if cur_pop >= target_pop:
            break
        act = np.flatnonzero(cand_pop > 0)
        if len(act) == 0:
            break
        d_act, p_act = best_d[act], cand_pop[act]
        eff_short = p_act / np.maximum(d_act, 0.10)
        k1 = min(50, len(act))
        idx1 = act[np.argpartition(-eff_short, k1 - 1)[:k1]]
        near = d_act <= 8.0
        if np.any(near):
            near_idx = act[near]
            k2 = min(15, len(near_idx))
            idx2 = near_idx[np.argpartition(-cand_pop[near_idx], k2 - 1)[:k2]]
            top_k = np.unique(np.concatenate([idx1, idx2]))
        else:
            top_k = idx1

        best_eff = -1.0
        best_ci = -1
        best_newly = None
        for ci in top_k:
            newly = _mark_covered_by_segment(best_p[ci], cand_xy[ci], cell_xy, cell_tree, covered)
            if len(newly) == 0:
                continue
            eff = float(cell_pop[newly].sum()) / max(float(best_d[ci]), 0.05)
            if eff > best_eff:
                best_eff = eff
                best_ci = int(ci)
                best_newly = newly
        if best_ci == -1 or best_newly is None:
            break

        e_idx = int(best_e[best_ci])
        t_val = float(best_t[best_ci])
        p_pt = best_p[best_ci]
        q_pt = cand_xy[best_ci]
        u, v = edges_list[e_idx]
        did_split = False
        split_idx2 = -1

        if t_val <= 1e-4:
            attach_id = u
            p_pt = np.asarray(nodes_list[u], dtype=float)
        elif t_val >= 1.0 - 1e-4:
            attach_id = v
            p_pt = np.asarray(nodes_list[v], dtype=float)
        else:
            did_split = True
            attach_id = len(nodes_list)
            nodes_list.append(_clamp_box(p_pt))
            edges_list[e_idx] = (u, attach_id)
            edges_list.append((attach_id, v))
            split_idx2 = len(edges_list) - 1
            seg_a[e_idx] = nodes_list[u]
            seg_b[e_idx] = nodes_list[attach_id]
            seg_a = np.vstack([seg_a, [nodes_list[attach_id]]])
            seg_b = np.vstack([seg_b, [nodes_list[v]]])

        if math.hypot(q_pt[0] - p_pt[0], q_pt[1] - p_pt[1]) > 1e-4:
            new_id = len(nodes_list)
            nodes_list.append(_clamp_box(q_pt))
            edges_list.append((attach_id, new_id))
            seg_a = np.vstack([seg_a, [nodes_list[attach_id]]])
            seg_b = np.vstack([seg_b, [nodes_list[new_id]]])
            new_seg_idx = len(edges_list) - 1

            a_n, b_n = seg_a[new_seg_idx], seg_b[new_seg_idx]
            ab_n = b_n - a_n
            l2_n = float(ab_n[0] * ab_n[0] + ab_n[1] * ab_n[1])
            if l2_n > 1e-12:
                a2 = np.flatnonzero(cand_pop > 0)
                if len(a2):
                    P = cand_xy[a2]
                    T = np.clip(((P - a_n) @ ab_n) / l2_n, 0.0, 1.0)
                    proj = a_n + T[:, None] * ab_n
                    dn = np.sqrt(np.sum((P - proj) ** 2, axis=1))
                    bt = dn < best_d[a2]
                    bi = a2[bt]
                    best_d[bi] = dn[bt]
                    best_e[bi] = new_seg_idx
                    best_t[bi] = T[bt]
                    best_p[bi] = proj[bt]

        covered[best_newly] = True
        cur_pop += float(cell_pop[best_newly].sum())
        for cell_i in best_newly:
            nb = cand_tree.query_ball_point(cell_xy[cell_i], COVER_R)
            if nb:
                cand_pop[nb] = np.maximum(0.0, cand_pop[nb] - cell_pop[cell_i])

        if did_split:
            for ai in np.flatnonzero((best_e == e_idx) & (cand_pop > 0)):
                d1, t1, p1 = _closest_point_on_seg(cand_xy[ai], seg_a[e_idx], seg_b[e_idx])
                d2, t2, p2 = _closest_point_on_seg(cand_xy[ai], seg_a[split_idx2], seg_b[split_idx2])
                if d1 <= d2:
                    best_d[ai], best_e[ai], best_t[ai], best_p[ai] = d1, e_idx, t1, p1
                else:
                    best_d[ai], best_e[ai], best_t[ai], best_p[ai] = d2, split_idx2, t2, p2

    return _prune_and_pullback_leaves(nodes_list, edges_list, n_p, people, target_pn)


def solve(city: dict) -> dict:
    peaks = np.asarray(city["peaks"], dtype=float)
    people = np.asarray(city["people"], dtype=float)
    n_p = len(peaks)
    D_p = cdist(peaks, peaks)
    iu = np.triu_indices(n_p, k=1)
    inv_d = 1.0 / np.maximum(D_p[iu], 1e-9)

    candidates = [
        _build_tsp_chord_backbone(peaks, D_p, DETOUR_TARGET, people, iu, inv_d),
        _build_mst_detour_then_bridge_backbone(peaks, D_p, DETOUR_TARGET, people, iu, inv_d),
        _build_mst_bridge_then_detour_backbone(peaks, D_p, DETOUR_TARGET, people, iu, inv_d),
    ]
    valid = [(n, e) for n, e in candidates if _peaks_2ec_ok(e, n_p)]
    nodes_list, edges_list = min(valid, key=lambda x: _total_length(x[0], x[1]))

    nodes_list, edges_list = _weiszfeld_smooth(nodes_list, edges_list, n_p, iu, inv_d, DETOUR_TARGET)
    nodes_list, edges_list = _bend_backbone_toward_density(nodes_list, edges_list, n_p, people, iu, inv_d, DETOUR_TARGET)
    nodes_list, edges_list = _add_coverage_spurs(nodes_list, edges_list, n_p, people, TARGET_PN)

    return {
        "nodes": nodes_list,
        "links": [[int(a), int(b)] for a, b in edges_list],
        "peaks": list(range(n_p)),
    }


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))
