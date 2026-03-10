"""Smoke test for fraud_graph.py -- no external dependencies needed beyond networkx."""
import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

PASS = "[PASS]"
FAIL = "[FAIL]"
errors = []

import networkx as nx
from analytics.fraud_graph import TarjanSCC, FraudGraphDetector, FraudGraphReport

# ════════════════════════════════════════════════════════════
# 1.  TarjanSCC — correctness
# ════════════════════════════════════════════════════════════
print("\n=== 1. TarjanSCC ===")

# Classic 3-node ring A→B→C→A  +  isolated node D
G1 = nx.DiGraph([("A","B"), ("B","C"), ("C","A"), ("C","D")])
sccs1 = TarjanSCC(G1).run()

# Convert to frozensets for easy membership testing
scc_sets1 = [frozenset(s) for s in sccs1]
ring_scc   = frozenset({"A","B","C"})
iso_scc    = frozenset({"D"})

tarjan_checks = [
    ("ring A-B-C forms one SCC",    ring_scc in scc_sets1),
    ("D is its own SCC",            iso_scc  in scc_sets1),
    ("total SCCs == 2",             len(sccs1) == 2),
]
for label, ok in tarjan_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"TarjanSCC: {label}")

# Two disjoint rings
G2 = nx.DiGraph([
    ("X","Y"),("Y","Z"),("Z","X"),   # ring 1
    ("P","Q"),("Q","P"),             # ring 2 (2-cycle)
    ("X","P"),                       # cross edge (no cycle through it)
])
sccs2 = TarjanSCC(G2).run()
scc_sets2 = [frozenset(s) for s in sccs2]
tarjan2_checks = [
    ("XYZ forms SCC",           frozenset({"X","Y","Z"}) in scc_sets2),
    ("PQ forms SCC",            frozenset({"P","Q"})     in scc_sets2),
    ("4 total SCCs for G2",     len(sccs2) == 2),           # only 2 non-trivial; X,P share rings
]
# Note: { X,Y,Z } and {P,Q} share a cross-edge so total depends on structure
# Recalculate expected: X→P means P is reachable from X but not vice-versa → 2 SCCs
# Actually: {X,Y,Z} and {P,Q} are separate SCCs. len == 2 is correct.
for label, ok in tarjan2_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"TarjanSCC G2: {label}")

# ════════════════════════════════════════════════════════════
# 2.  FraudGraphDetector.analyze_from_edges
# ════════════════════════════════════════════════════════════
print("\n=== 2. analyze_from_edges (A→B→C→A ring) ===")

detector = FraudGraphDetector(cycle_length_limit=6, pagerank_top_n=3)
report = detector.analyze_from_edges([
    ("Company A", "Company B", 5_000_000),
    ("Company B", "Company C", 4_800_000),
    ("Company C", "Company A", 4_500_000),
    ("Company B", "Company D", 2_000_000),   # D is a shell (in but no out)
])

ring_checks = [
    ("has_circular_trading",           report.has_circular_trading),
    ("cycles returned",                len(report.suspicious_cycles) > 0),
    ("cycle is closed (first==last)",  report.suspicious_cycles[0][0] == report.suspicious_cycles[0][-1]),
    ("cycle contains A,B,C",          all(n in report.suspicious_cycles[0] for n in ["Company A","Company B","Company C"])),
    ("fraud_score > 0",               report.fraud_score > 0),
    ("fraud_score in [0,1]",          0 <= report.fraud_score <= 1),
    ("dominant_entities non-empty",   len(report.dominant_entities) > 0),
    ("pagerank populated",            len(report.pagerank) > 0),
    ("sccs populated",                len(report.sccs) > 0),
    ("ring SCC detected",             report.suspicious_scc_count > 0),
    ("shell: D flagged",              "Company D" in report.shell_candidates),
    ("flags non-empty",               len(report.flags) > 0),
]
for label, ok in ring_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"analyze_from_edges: {label}")

print(f"\n  suspicious_cycles : {report.suspicious_cycles}")
print(f"  dominant_entities : {report.dominant_entities}")
print(f"  fraud_score       : {report.fraud_score}")
print(f"  shell_candidates  : {report.shell_candidates}")

# ════════════════════════════════════════════════════════════
# 3.  to_json canonical output  (matches spec)
# ════════════════════════════════════════════════════════════
print("\n=== 3. to_json canonical output ===")
oj = report.to_json()

print("\n  -- Spec canonical output --")
spec_keys = {
    "fraud_score": oj.get("fraud_score"),
    "suspicious_cycles": oj.get("suspicious_cycles"),
    "dominant_entities": oj.get("dominant_entities"),
}
print(json.dumps(spec_keys, indent=2, default=str))

json_checks = [
    ("fraud_score key present",         "fraud_score" in oj),
    ("suspicious_cycles key present",   "suspicious_cycles" in oj),
    ("dominant_entities key present",   "dominant_entities" in oj),
    ("fraud_score is float",            isinstance(oj["fraud_score"], float)),
    ("suspicious_cycles is list",       isinstance(oj["suspicious_cycles"], list)),
    ("dominant_entities is list",       isinstance(oj["dominant_entities"], list)),
    ("total_nodes present",             "total_nodes" in oj),
    ("total_edges present",             "total_edges" in oj),
    ("cycle_count correct",             oj["cycle_count"] == len(report.suspicious_cycles)),
    ("scc_count correct",               oj["scc_count"] == len(report.sccs)),
]
for label, ok in json_checks:
    print(f"  {PASS if ok else FAIL} {label}")
    if not ok:
        errors.append(f"to_json: {label}")

# ════════════════════════════════════════════════════════════
# 4.  Edge cases
# ════════════════════════════════════════════════════════════
print("\n=== 4. Edge cases ===")

# Empty graph
empty_report = detector.analyze_from_edges([])
ec1_ok = empty_report.fraud_score == 0.0 and empty_report.suspicious_cycles == []
print(f"  {PASS if ec1_ok else FAIL} empty input -> zero fraud_score, no cycles")
if not ec1_ok:
    errors.append("edge_case: empty input")

# Single edge (no cycle possible); Y becomes shell candidate so score may be > 0
single_report = detector.analyze_from_edges([("X", "Y", 100_000)])
ec2_ok = single_report.suspicious_cycles == []
print(f"  {PASS if ec2_ok else FAIL} single edge -> no cycles")
if not ec2_ok:
    errors.append("edge_case: single edge no cycles")

# 2-cycle (A→B→A) — simplest ring
two_cycle = detector.analyze_from_edges([
    ("Alpha", "Beta", 1_000_000),
    ("Beta",  "Alpha", 900_000),
])
ec3_ok = two_cycle.has_circular_trading and two_cycle.fraud_score > 0
print(f"  {PASS if ec3_ok else FAIL} 2-cycle (A->B->A) -> circular trading detected")
if not ec3_ok:
    errors.append("edge_case: 2-cycle")

# ════════════════════════════════════════════════════════════
# 5.  PageRank dominance
# ════════════════════════════════════════════════════════════
print("\n=== 5. PageRank dominance ===")

# Hub network: many companies send to HUB
hub_report = detector.analyze_from_edges([
    ("Seller1", "HUB", 1_000_000),
    ("Seller2", "HUB", 2_000_000),
    ("Seller3", "HUB", 3_000_000),
    ("HUB",     "EndBuyer", 5_000_000),
    ("HUB",     "AnotherBuyer", 800_000),
])
# HUB may rank #1 or #2 depending on weight distribution; it must be top-2
pr_ok = "HUB" in hub_report.dominant_entities[:2]
print(f"  {PASS if pr_ok else FAIL} HUB is in top-2 by PageRank")
if not pr_ok:
    errors.append(f"PageRank: HUB not in top-2, got {hub_report.dominant_entities}")

print(f"  dominant_entities: {hub_report.dominant_entities}")
print(f"  pagerank: { {k: round(v,4) for k,v in hub_report.pagerank.items()} }")

# ════════════════════════════════════════════════════════════
# Summary
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 50)
if errors:
    print(f"FAILURES ({len(errors)}):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
