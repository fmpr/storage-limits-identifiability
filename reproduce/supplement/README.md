# Supplement calculations

Run each script from the release root with `OPENBLAS_NUM_THREADS=1` and `RHPLAN_RESULTS` pointing to the records root. The scripts in this folder print computed and published values side by side and exit with status 1 if any comparison fails. The rows that link outside this folder name scripts that regenerate a report from the records or check against stored reference files.

| Location and published numbers | Script |
| --- | --- |
| Section 3.5, Table 1 and A.3. The worked case: maps, pieces, windows, strengths and the replay, against `data/worked-case/` | [../../experiments/worked_case.py](../../experiments/worked_case.py) |
| A.4, end floor only. 1 held floor, multiplier 1/50, schedule (1, 1, 1, 2), levels (5, 1) and (5, 0), first-action map [−25/5176, −1275/2588; −5075/5176, −25/2588], rank 2 | [a4_example.py](a4_example.py) |
| A.4, both floors. 2 held floors, multipliers 1/50 each, schedule (2, 3, 1, 1), levels (4, 0) and (4, 0), first-action map [−2550, −50; −2550, −50]/2651, rank 1 and rank change 2 → 1 | [a4_example.py](a4_example.py) |
| A.6 and Remark 1. The two exact KKT solutions of the one-node example and their identified combinations | [../remark1_example.py](../remark1_example.py) |
| D, search. 16 of 48 known better points, 0.8–100% loss improvement, 0 found, 9,700–87,000 nodes, 2 of 16 failed re-checks | [d_better_point.py](d_better_point.py) |
| D, witness starts. 13 of 16 better true plans, 1 of 13 passes the programme check, 3 accepted, 10 without an incumbent, 2 of 3 rejected, primal violations of 2–4 × 10⁻⁸, maximum action difference of 10⁻⁴ | [d_better_point.py](d_better_point.py) |
| D, executor witness. 4 of 5 development runs find the point, at 270–300 s; the run finding nothing stops after 14,981 nodes, against 17,289–20,473 | [d_better_point.py](d_better_point.py) |
| D, conditioning. Minimum eigenvalue 0.02 and 2 windows with lower executor objectives | [d_better_point.py](d_better_point.py) |
| E.1, true-plan refits. 16 of 18 lower objectives, 15 of 16 flagged, grades 0.28–7.0, 2 higher objectives (also E.2), 17 of 18 with a known lower point, profiled misfit ratio 156 | [e1_tail_refits.py](e1_tail_refits.py) |
| E.2, harmed control and joint repairs. Error from 11.3% to 12.5% and 13 repaired tail cases | [e2_start_strategies.py](e2_start_strategies.py) |
| E.2, E.3 and E.4 reports. Start strategies, alias test and plan revisions from the archived records | [../archived_reports.py](../archived_reports.py) |
| E.4 and Table E3. Intervals 14–40% and 6–28%, 10 of 12 threshold crossings, unrevised errors of 0.58–0.97%, increases of 0.15–1.0 percentage points, median shifts of 0.69% and 0.54% | [e4_random_revisions.py](e4_random_revisions.py) |
| Paper §6 and E.5. Largest single-target errors of 1.07–1.63%, larger than the revision in all 11 windows | [s6_revision_errors.py](s6_revision_errors.py) |
| F, solver retries. 2,193 episodes, 65,790 calls, retries counted by replay, action norms compared | [../fallback_count.py](../fallback_count.py) |
| G.1, target construction. Full-plan windows rise from 321 to 411 of 504 with four regions (higher in 8 of 8 networks) and from 277 to 295 with six | [g1_nested.py](g1_nested.py) |
| G.4, noise-aware differences. −0.076, −0.049, +0.004 | [g4_connected.py](g4_connected.py) |
| G.4, exact and noise-aware differences by family. Constant −0.033 and −0.021, step −0.065 and −0.071, event response −0.124 and −0.139 | [g4_connected.py](g4_connected.py) |
| G.4, event coverage. 7 of 16 move from one region to two, with mean differences of −0.31, −0.18 and −0.11, and one gain of 5 percentage points. Other 9 networks gain +0.02 to +0.03 on average | [g4_connected.py](g4_connected.py) |
| G.4, unidentified directions. 3 invisible entries in 53 of 63 windows (exact), and support in all 6 regions of the six-region outlier | [g4_connected.py](g4_connected.py) |
| G.4, attribution. Ceilings account for 28–48% of gains, outlet floors for 62–90% of floor gains, 0 gains at the first predicted level, 0 full-plan windows after all storage rows are released | [g4_connected.py](g4_connected.py) |
| G.4, individual releases. 2,261 of 29,796 lower the identified count (7.6%), 484 raise it, 2,146 of 2,261 coincide with a step-rank gain, 115 leave step rank unchanged (5.1%), 953 of 8,848 ceiling releases (10.8%) and 1,308 of 20,948 floor releases (6.2%) lower the identified count | [g4_connected.py](g4_connected.py) |
| G.5, outlet floor contact of 58–64% and 24 positive-baseline cases with an outlet-free region | [g5_outlets.py](g5_outlets.py) |
| G.5, network totals. 587 full-plan windows identify both totals, 974 of 1,333 outlet-covered windows have confined responses, 130 identify no network total, 33 rank-11 windows include a non-confined call | [g5_outlets.py](g5_outlets.py) |
| G.6, paired median ratios 1.01 and 1.07, interquartile ranges 1.00–1.12 and 0.96–1.35, and 0 of 16 known better points found | [g6_paired.py](g6_paired.py) |
