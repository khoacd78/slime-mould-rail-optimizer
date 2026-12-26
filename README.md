# Slime Mould Rail Optimizer

Deterministic, general railway network optimizer for the **Beat the slime mould** challenge (`entry.py` at repo root).

## How It Works
1. **3-way 2-edge-connected peak backbone:** Builds three candidate 2-EC backbones over all peaks (guaranteeing `cut_off_share == 0.000`): (a) TSP-seeded (farthest insertion + multi-start nearest neighbor + 2-opt/Or-opt) with density-weighted detour chords; (b) MST-seeded detour-chords-first followed by minimum-ratio bridge closure with segment T-junctions; and (c) MST-seeded bridge closure with segment T-junctions first followed by detour chords. Proper segment crossings are planarized into 0-km interchange stations, redundant edges are pruned longest-first while preserving 2-EC and `mean_detour <= 1.37`, the shortest valid backbone is selected, and degree>=3 non-peak junctions undergo Weiszfeld geometric-median smoothing.
2. **Corridor bending & coverage spurs:** Long backbone edges bend up to 2 passes toward nearby uncovered dense cells or adjacent pair midpoints when marginal population per extra km exceeds 0.05% of total population and detour remains `<= 1.37`. Greedy corridor spurs attach to the network until `people_near >= 0.760` (`COVER_R = 0.985 km`), then redundant dead-end non-peak leaves are pruned and remaining leaf endpoints are analytically pulled back to the exact shortest point covering their unique cells.

## Usage
```bash
python entry.py city.json network.json
```

Dependencies: Python 3.12+, `numpy`, `scipy`, `networkx`. Fully deterministic (no random seeds, no external data, zero city-specific rules).

## Practice Results (5/5 cities beaten, `cut_off_share = 0.000`)
| City | Score | Track (ours / real km) | People Near (ours / real) | Mean Detour (ours / real) | Cut Off (ours / real) | Time |
|---|---:|---:|---:|---:|---:|---:|
| Berlin | 43.5 | 401 / 922 | 0.760 / 0.642 | 1.365 / 1.498 | 0.000 / 0.035 | 11s |
| Madrid | 58.6 | 416 / 710 | 0.761 / 0.734 | 1.379 / 1.454 | 0.000 / 0.128 | 10s |
| Seoul | 53.0 | 584 / 1101 | 0.760 / 0.725 | 1.377 / 1.422 | 0.000 / 0.048 | 13s |
| Vienna | 66.9 | 407 / 609 | 0.760 / 0.680 | 1.365 / 1.596 | 0.000 / 0.271 | 9s |
| Warsaw | 110.9 | 467 / 421 | 0.760 / 0.509 | 1.335 / 1.586 | 0.000 / 0.385 | 10s |
| **Average** | **66.6** | — | — | — | — | ~11s/city |
