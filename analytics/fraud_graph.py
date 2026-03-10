"""
analytics/fraud_graph.py
=========================
Fraud Detection via Transaction Graph Analytics

Constructs a directed, weighted graph from company-level transaction data
and applies three complementary graph algorithms to detect fraud patterns:

  1. Tarjan's SCC algorithm (explicit implementation)
     ─ Identifies strongly connected components: groups of companies that
       can each reach every other company in the group via directed edges.
     ─ Non-trivial SCCs (>1 node) are characteristic of circular trading.

  2. Simple cycle enumeration (Johnson's algorithm via NetworkX)
     ─ Finds every elementary directed cycle up to a configurable length.
     ─ Cycles are returned in closed form: ["A","B","C","A"]

  3. PageRank centrality
     ─ Identifies the most "dominant" companies in the transaction network—
       those that receive the most value-weighted attention from others.
     ─ High-PageRank nodes in suspicious clusters are likely hubs.

Risk flagging
-------------
- ``circular_trading``       : any cycle of length ≥ 2 detected
- ``suspicious_scc_cluster`` : SCC with ≥ 3 members
- ``dominant_hub_in_cycle``  : a high-PageRank node is also inside a ring

Output specification
--------------------
    {
        "fraud_score":        0.71,          # float [0, 1]
        "suspicious_cycles":  [["A","B","C","A"]],
        "dominant_entities":  ["Company B"]  # top PageRank nodes
    }

Public API
----------
    detector = FraudGraphDetector()
    report   = detector.analyze(transactions_df)
    report.to_json()          # canonical output dict
    report.render_html()      # interactive pyvis HTML
    report.render_image()     # matplotlib Figure
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Set, Tuple

import networkx as nx

try:
    import pandas as pd
    _PANDAS = True
except ImportError:
    _PANDAS = False
    pd = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Tarjan SCC — explicit iterative implementation
# ══════════════════════════════════════════════════════════════════════════════

class TarjanSCC:
    """
    Iterative Tarjan Strongly-Connected-Components algorithm.

    Iterative formulation avoids Python recursion-depth limits on large graphs.

    Time complexity  : O(V + E)
    Space complexity : O(V)

    Usage
    -----
        sccs = TarjanSCC(graph).run()
        # sccs → list[list[node]]  (each inner list is one SCC)
    """

    def __init__(self, G: nx.DiGraph) -> None:
        self._G      = G
        self._index  = 0
        self._stack: List = []
        self._on_stack: Set = set()
        self._indices: Dict  = {}
        self._lowlink: Dict  = {}
        self._sccs: List[List] = []

    def run(self) -> List[List]:
        """Run Tarjan's algorithm and return all SCCs."""
        for node in self._G.nodes():
            if node not in self._indices:
                self._strongconnect(node)
        return self._sccs

    def _strongconnect(self, start) -> None:
        """Iterative DFS-based SCC discovery starting from ``start``."""
        # Each frame: (node, iterator-over-successors, min_lowlink_seen)
        frame_stack = [(start, iter(self._G.successors(start)))]
        self._indices[start]  = self._index
        self._lowlink[start]  = self._index
        self._index          += 1
        self._stack.append(start)
        self._on_stack.add(start)

        while frame_stack:
            node, successors = frame_stack[-1]
            try:
                w = next(successors)
                if w not in self._indices:
                    # Tree edge — recurse
                    self._indices[w]  = self._index
                    self._lowlink[w]  = self._index
                    self._index      += 1
                    self._stack.append(w)
                    self._on_stack.add(w)
                    frame_stack.append((w, iter(self._G.successors(w))))
                elif w in self._on_stack:
                    # Back edge — update lowlink
                    self._lowlink[node] = min(
                        self._lowlink[node], self._indices[w]
                    )
            except StopIteration:
                # All successors processed — pop frame
                frame_stack.pop()
                if frame_stack:
                    parent = frame_stack[-1][0]
                    self._lowlink[parent] = min(
                        self._lowlink[parent], self._lowlink[node]
                    )
                # Root of SCC
                if self._lowlink[node] == self._indices[node]:
                    scc: List = []
                    while True:
                        w = self._stack.pop()
                        self._on_stack.discard(w)
                        scc.append(w)
                        if w == node:
                            break
                    self._sccs.append(scc)


# ══════════════════════════════════════════════════════════════════════════════
# Result container
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FraudGraphReport:
    """
    Aggregated output of the fraud graph analysis.

    Attributes
    ----------
    graph             : The constructed NetworkX DiGraph
    sccs              : All strongly connected components (Tarjan)
    suspicious_cycles : Elementary directed cycles, closed form ["A","B","C","A"]
    dominant_entities : Top PageRank nodes (company names / GSTINs)
    shell_candidates  : Nodes with high in-flow but low out-flow
    fraud_score       : Overall fraud risk [0.0, 1.0]
    flags             : Human-readable risk flag strings
    pagerank          : Full PageRank score dict {node: score}
    """
    graph:              nx.DiGraph           = field(default_factory=nx.DiGraph)
    sccs:               List[List[str]]      = field(default_factory=list)
    suspicious_cycles:  List[List[str]]      = field(default_factory=list)
    dominant_entities:  List[str]            = field(default_factory=list)
    shell_candidates:   List[str]            = field(default_factory=list)
    fraud_score:        float                = 0.0     # [0, 1]
    flags:              List[str]            = field(default_factory=list)
    pagerank:           Dict[str, float]     = field(default_factory=dict)

    @property
    def has_circular_trading(self) -> bool:
        return bool(self.suspicious_cycles)

    @property
    def suspicious_scc_count(self) -> int:
        """Number of SCCs with more than one node (non-trivial)."""
        return sum(1 for s in self.sccs if len(s) > 1)

    def to_json(self) -> Dict:
        """
        Return the canonical output dict matching the pipeline specification.

        Example
        -------
        {
            "fraud_score":        0.71,
            "suspicious_cycles":  [["A", "B", "C", "A"]],
            "dominant_entities":  ["Company B"]
        }

        Extended keys are also included for the dashboard / scoring model.
        """
        return {
            # ── Spec-required keys ────────────────────────────────────────────
            "fraud_score":          round(self.fraud_score, 4),
            "suspicious_cycles":    self.suspicious_cycles,
            "dominant_entities":    self.dominant_entities,

            # ── Extended analytics ────────────────────────────────────────────
            "total_nodes":          self.graph.number_of_nodes(),
            "total_edges":          self.graph.number_of_edges(),
            "cycle_count":          len(self.suspicious_cycles),
            "scc_count":            len(self.sccs),
            "suspicious_scc_count": self.suspicious_scc_count,
            "shell_candidates":     self.shell_candidates,
            "flag_count":           len(self.flags),
            "flags":                self.flags,
        }

    def to_json_str(self, indent: int = 2) -> str:
        return json.dumps(self.to_json(), indent=indent, default=str)

    # ── Visualisation ─────────────────────────────────────────────────────────

    def render_html(self, height: str = "600px") -> str:
        """Render an interactive pyvis HTML graph (requires: pip install pyvis)."""
        try:
            from pyvis.network import Network  # type: ignore[import]
        except ImportError:
            logger.warning("pyvis not installed. Run: pip install pyvis")
            return "<p>pyvis not installed — run: pip install pyvis</p>"

        net = Network(height=height, width="100%", directed=True, notebook=False)
        net.from_nx(self.graph)

        ring_nodes: Set[str] = set()
        for cycle in self.suspicious_cycles:
            ring_nodes.update(cycle)

        for node in net.nodes:
            nid = node["id"]
            pr  = self.pagerank.get(nid, 0.0)
            if nid in ring_nodes and nid in self.dominant_entities:
                node["color"] = "#7c3aed"   # purple — dominant + ring
                node["title"] = f"DOMINANT+RING {nid}  PR={pr:.4f}"
                node["size"]  = 30
            elif nid in ring_nodes:
                node["color"] = "#ef4444"   # red — circular ring
                node["title"] = f"RING {nid}  PR={pr:.4f}"
                node["size"]  = 22
            elif nid in self.dominant_entities:
                node["color"] = "#f59e0b"   # amber — dominant hub
                node["title"] = f"DOMINANT {nid}  PR={pr:.4f}"
                node["size"]  = 25
            elif nid in self.shell_candidates:
                node["color"] = "#f97316"   # orange — shell candidate
                node["title"] = f"SHELL? {nid}  PR={pr:.4f}"
            else:
                node["color"] = "#3b82f6"   # blue — normal
                node["title"] = f"{nid}  PR={pr:.4f}"

        return net.generate_html()

    def render_image(self, figsize: Tuple[int, int] = (12, 8)):  # type: ignore[return]
        """Static matplotlib graph (requires: matplotlib)."""
        try:
            import matplotlib.pyplot as plt  # type: ignore[import]
        except ImportError:
            logger.warning("matplotlib not installed.")
            return None

        fig, ax = plt.subplots(figsize=figsize)
        pos = nx.spring_layout(self.graph, seed=42, k=1.5)

        ring_nodes: Set[str] = set()
        for cycle in self.suspicious_cycles:
            ring_nodes.update(cycle)

        node_colors = []
        for n in self.graph.nodes:
            if n in ring_nodes and n in self.dominant_entities:
                node_colors.append("#7c3aed")
            elif n in ring_nodes:
                node_colors.append("#ef4444")
            elif n in self.dominant_entities:
                node_colors.append("#f59e0b")
            elif n in self.shell_candidates:
                node_colors.append("#f97316")
            else:
                node_colors.append("#3b82f6")

        # Scale node sizes by PageRank
        pr_vals = [self.pagerank.get(n, 0.01) for n in self.graph.nodes]
        max_pr  = max(pr_vals) if pr_vals else 1.0
        node_sizes = [200 + 1600 * (v / max_pr) for v in pr_vals]

        nx.draw_networkx(
            self.graph, pos, ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            font_size=7,
            edge_color="#6b7280",
            arrows=True,
            arrowsize=14,
            with_labels=True,
        )
        ax.set_title(
            "Transaction Fraud Graph\n"
            "Red=Circular  Amber=Dominant  Purple=Both  Orange=Shell",
            fontsize=11,
        )
        ax.axis("off")
        return fig


# ══════════════════════════════════════════════════════════════════════════════
# Detector
# ══════════════════════════════════════════════════════════════════════════════

class FraudGraphDetector:
    """
    Builds a directed transaction graph and detects fraud indicators.

    Graph construction
    ------------------
    - Nodes  : company identifiers (GSTIN / name)
    - Edges  : directed transaction flows (A sold to B)
    - Weight : aggregated invoice value on each edge

    Detection algorithms
    --------------------
    1. TarjanSCC (explicit impl.)   — strongly-connected components
    2. nx.simple_cycles (Johnson)   — elementary directed cycles
    3. nx.pagerank                  — centrality / dominant-node detection

    Expected DataFrame schema
    -------------------------
    | from_gstin | to_gstin | invoice_value |
    (Column names are normalised automatically.)

    Parameters
    ----------
    cycle_length_limit : int
        Maximum cycle length to enumerate (default 6).
        Large values can be slow on dense graphs.
    min_ring_value : float
        Minimum total transaction value for a ring to be flagged (default 0).
    pagerank_top_n : int
        Number of top-PageRank nodes to return as ``dominant_entities``.
    pagerank_alpha : float
        PageRank damping factor (default 0.85).
    """

    def __init__(
        self,
        cycle_length_limit:  int   = 6,
        min_ring_value:      float = 0.0,
        pagerank_top_n:      int   = 5,
        pagerank_alpha:      float = 0.85,
    ) -> None:
        self.cycle_length_limit = cycle_length_limit
        self.min_ring_value     = min_ring_value
        self.pagerank_top_n     = pagerank_top_n
        self.pagerank_alpha     = pagerank_alpha

    # ── Public entry point ────────────────────────────────────────────────────

    def analyze(self, transactions) -> FraudGraphReport:
        """
        Analyse transaction data for fraud indicators.

        Parameters
        ----------
        transactions : pd.DataFrame or list[dict]
            Transaction records.  Must contain ``from_gstin`` / ``to_gstin``
            (or equivalent columns — see ``_normalise``).
        """
        report = FraudGraphReport()

        # Accept list-of-dicts for callers without pandas
        if isinstance(transactions, list):
            if not _PANDAS:
                raise ImportError("pandas is required when passing list input.")
            transactions = pd.DataFrame(transactions)  # type: ignore[arg-type]

        df = self._normalise(transactions)
        if df.empty:
            logger.warning("FraudGraphDetector: empty transaction set.")
            return report

        # ── 1. Build directed graph ───────────────────────────────────────────
        G = self._build_graph(df)
        report.graph = G

        # ── 2. Tarjan SCC ─────────────────────────────────────────────────────
        report.sccs = TarjanSCC(G).run()

        # ── 3. Cycle detection (Johnson's algorithm) ──────────────────────────
        report.suspicious_cycles = self._find_cycles(G)

        # ── 4. PageRank centrality ────────────────────────────────────────────
        report.pagerank         = self._compute_pagerank(G)
        report.dominant_entities = self._dominant_nodes(
            report.pagerank, top_n=self.pagerank_top_n
        )

        # ── 5. Shell candidate detection ──────────────────────────────────────
        report.shell_candidates = self._find_shell_candidates(G)

        # ── 6. Fraud scoring ──────────────────────────────────────────────────
        report.fraud_score = self._compute_fraud_score(report)

        # ── 7. Build human-readable flags ─────────────────────────────────────
        report.flags = self._build_flags(report)

        logger.info(
            "FraudGraph: %d nodes | %d edges | %d cycles | "
            "%d SCCs | fraud_score=%.3f",
            G.number_of_nodes(), G.number_of_edges(),
            len(report.suspicious_cycles), len(report.sccs),
            report.fraud_score,
        )
        return report

    # Also expose a dict-input shortcut
    def analyze_from_edges(
        self, edges: List[Tuple[str, str, float]]
    ) -> FraudGraphReport:
        """
        Build a graph directly from a list of ``(from, to, value)`` tuples
        without needing a DataFrame.

        Example
        -------
            report = detector.analyze_from_edges([
                ("A", "B", 1_000_000),
                ("B", "C", 800_000),
                ("C", "A", 900_000),
            ])
        """
        G = nx.DiGraph()
        for src, dst, val in edges:
            if G.has_edge(src, dst):
                G[src][dst]["weight"] += val
                G[src][dst]["count"]  += 1
            else:
                G.add_edge(src, dst, weight=float(val), count=1)
        return self._analyze_graph(G)

    # ── Graph construction ────────────────────────────────────────────────────

    @staticmethod
    def _build_graph(df) -> nx.DiGraph:
        """Aggregate transactions and build a weighted directed graph."""
        G = nx.DiGraph()
        for _, row in df.iterrows():
            src = str(row["from_gstin"]).strip()
            dst = str(row["to_gstin"]).strip()
            val = float(row.get("invoice_value", 0) or 0)
            if not src or not dst or src == dst:
                continue
            if G.has_edge(src, dst):
                G[src][dst]["weight"] += val
                G[src][dst]["count"]  += 1
            else:
                G.add_edge(src, dst, weight=val, count=1)
        return G

    def _analyze_graph(self, G: nx.DiGraph) -> FraudGraphReport:
        """Run all algorithms on an already-built DiGraph."""
        report = FraudGraphReport(graph=G)
        report.sccs              = TarjanSCC(G).run()
        report.suspicious_cycles = self._find_cycles(G)
        report.pagerank          = self._compute_pagerank(G)
        report.dominant_entities = self._dominant_nodes(
            report.pagerank, self.pagerank_top_n
        )
        report.shell_candidates  = self._find_shell_candidates(G)
        report.fraud_score       = self._compute_fraud_score(report)
        report.flags             = self._build_flags(report)
        return report

    # ── Cycle detection (Johnson's elementary cycles via NetworkX) ────────────

    def _find_cycles(self, G: nx.DiGraph) -> List[List[str]]:
        """
        Enumerate all elementary directed cycles up to ``cycle_length_limit``.

        Returns cycles in **closed form**: the first node is repeated at the
        end so the output matches the spec: ``["A", "B", "C", "A"]``.
        """
        cycles: List[List[str]] = []
        try:
            for raw_cycle in nx.simple_cycles(G):
                if len(raw_cycle) < 2:
                    continue
                if len(raw_cycle) > self.cycle_length_limit:
                    continue
                cycle_value = self._cycle_value(G, raw_cycle)
                if cycle_value < self.min_ring_value:
                    continue
                # Close the cycle: append start node at the end
                closed = raw_cycle + [raw_cycle[0]]
                cycles.append([str(n) for n in closed])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cycle enumeration error: %s", exc)
        return cycles

    @staticmethod
    def _cycle_value(G: nx.DiGraph, cycle: List) -> float:
        """Sum of edge weights around a cycle (open form)."""
        total = 0.0
        n = len(cycle)
        for i in range(n):
            edge = G.get_edge_data(cycle[i], cycle[(i + 1) % n], default={})
            total += edge.get("weight", 0.0)
        return total

    # ── PageRank ──────────────────────────────────────────────────────────────

    def _compute_pagerank(self, G: nx.DiGraph) -> Dict[str, float]:
        """
        Compute PageRank on the transaction graph.

        Edge weights (transaction values) are used as the weight parameter
        so that high-value transaction flows contribute more to centrality.
        """
        if G.number_of_nodes() == 0:
            return {}
        try:
            pr = nx.pagerank(
                G,
                alpha=self.pagerank_alpha,
                weight="weight",
                max_iter=300,
            )
            return {str(k): round(v, 6) for k, v in pr.items()}
        except nx.PowerIterationFailedConvergence:
            logger.warning("PageRank did not converge — using unweighted fallback.")
            try:
                pr = nx.pagerank(G, alpha=self.pagerank_alpha, max_iter=500)
                return {str(k): round(v, 6) for k, v in pr.items()}
            except Exception as exc:  # noqa: BLE001
                logger.error("PageRank failed: %s", exc)
                return {}

    @staticmethod
    def _dominant_nodes(
        pagerank: Dict[str, float], top_n: int = 5
    ) -> List[str]:
        """
        Return the top-N nodes by PageRank score.

        These represent 'dominant entities' — the most influential companies
        in the transaction network.
        """
        if not pagerank:
            return []
        sorted_nodes = sorted(pagerank, key=pagerank.get, reverse=True)  # type: ignore[arg-type]
        return sorted_nodes[:top_n]

    # ── Shell candidate detection ─────────────────────────────────────────────

    @staticmethod
    def _find_shell_candidates(G: nx.DiGraph) -> List[str]:
        """
        Identify companies that receive large in-flows but pass on very little.

        Criterion: in_weight > 0  AND  (out_weight == 0 OR in/out ratio > 5)
        This is a classic shell-company "invoice aggregator" signal.
        """
        in_weights: Dict[str, float] = {
            n: sum(d.get("weight", 0) for _, _, d in G.in_edges(n, data=True))
            for n in G.nodes
        }
        out_weights: Dict[str, float] = {
            n: sum(d.get("weight", 0) for _, _, d in G.out_edges(n, data=True))
            for n in G.nodes
        }
        candidates: List[str] = []
        for node in G.nodes:
            in_w  = in_weights.get(node, 0.0)
            out_w = out_weights.get(node, 0.0)
            if in_w > 0 and (out_w == 0 or in_w / (out_w + 1.0) > 5):
                candidates.append(str(node))
        return candidates

    # ── Fraud scoring ─────────────────────────────────────────────────────────

    def _compute_fraud_score(self, report: FraudGraphReport) -> float:
        """
        Compute a normalised fraud score in [0.0, 1.0].

        Scoring components
        ------------------
        Circular cycles             : +0.20 per cycle   (cap 0.60)
        Suspicious SCCs (size >= 3) : +0.15 per SCC     (cap 0.30)
        Shell candidates            : +0.05 per entity  (cap 0.20)
        Dominant node in cycle      : +0.10 bonus       (one-time)
        """
        score = 0.0

        # Circular cycles
        cycle_contrib = min(len(report.suspicious_cycles) * 0.20, 0.60)
        score += cycle_contrib

        # Suspicious SCCs (non-trivial — more than one member)
        scc_contrib = min(report.suspicious_scc_count * 0.15, 0.30)
        score += scc_contrib

        # Shell candidates
        shell_contrib = min(len(report.shell_candidates) * 0.05, 0.20)
        score += shell_contrib

        # Bonus: dominant entity is also in a cycle
        ring_nodes: Set[str] = set()
        for cycle in report.suspicious_cycles:
            ring_nodes.update(cycle)
        if any(e in ring_nodes for e in report.dominant_entities):
            score += 0.10

        return round(min(score, 1.0), 4)

    # ── Human-readable flags ──────────────────────────────────────────────────

    def _build_flags(self, report: FraudGraphReport) -> List[str]:
        flags: List[str] = []

        if report.suspicious_cycles:
            flags.append(
                f"[CRITICAL] {len(report.suspicious_cycles)} circular trading "
                f"ring(s) detected across "
                f"{len({n for c in report.suspicious_cycles for n in c})} entities."
            )

        if report.suspicious_scc_count:
            all_sccs = [s for s in report.sccs if len(s) > 1]
            biggest  = max(all_sccs, key=len) if all_sccs else []
            flags.append(
                f"[HIGH] {report.suspicious_scc_count} strongly-connected "
                f"cluster(s) detected. Largest: "
                f"{', '.join(str(n) for n in biggest[:5])}"
                + (" ..." if len(biggest) > 5 else "")
            )

        if report.shell_candidates:
            flags.append(
                f"[MEDIUM] {len(report.shell_candidates)} potential shell "
                f"entity/entities: "
                f"{', '.join(report.shell_candidates[:5])}"
                + (" ..." if len(report.shell_candidates) > 5 else "")
            )

        ring_dominants = [
            e for e in report.dominant_entities
            if any(e in c for c in report.suspicious_cycles)
        ]
        if ring_dominants:
            flags.append(
                f"[HIGH] Dominant hub(s) inside circular rings: "
                f"{', '.join(ring_dominants)} — likely round-tripping orchestrator."
            )

        return flags

    # ── Column normalisation ──────────────────────────────────────────────────

    @staticmethod
    def _normalise(df) -> "pd.DataFrame":
        """
        Normalise column names to ``from_gstin``, ``to_gstin``, ``invoice_value``.
        Handles common variations in Indian GST/bank transaction exports.
        """
        df = df.copy()
        df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

        col_map: Dict[str, str] = {}
        for col in df.columns:
            if col in col_map.values():
                continue
            if any(k in col for k in ["from", "supplier", "seller", "source"]):
                col_map[col] = "from_gstin"
            elif any(k in col for k in ["to", "buyer", "recipient", "dest"]):
                col_map[col] = "to_gstin"
            elif any(k in col for k in ["value", "amount", "invoice"]):
                if "invoice_value" not in col_map.values():
                    col_map[col] = "invoice_value"

        df = df.rename(columns=col_map)

        for req in ("from_gstin", "to_gstin"):
            if req not in df.columns:
                logger.error("Required column '%s' missing from transactions.", req)
                import pandas as _pd
                return _pd.DataFrame()

        if "invoice_value" not in df.columns:
            df["invoice_value"] = 0.0

        import pandas as _pd
        df["invoice_value"] = _pd.to_numeric(
            df["invoice_value"], errors="coerce"
        ).fillna(0.0)
        df = df.dropna(subset=["from_gstin", "to_gstin"])
        return df
