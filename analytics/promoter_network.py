"""
analytics/promoter_network.py
==============================
Promoter & Director Relationship Network Analysis

Constructs a director-company bipartite graph from DIN (Director
Identification Number) / CIN data to:

  1. Map related companies controlled by the same promoter(s)
  2. Find overlapping directorships (common directors across entities)
  3. Flag cross-entity guarantee / collateral pledging risks
  4. Compute centrality measures (betweenness, degree) for key promoters

Data sources
------------
- MCA21 DIN-lookup API (requires API key)
- Manual promoter list provided by credit officer
- Previously fetched RegulatoryResult.directors

Public API
----------
    mapper = PromoterNetworkMapper()
    report = mapper.build(directors, company_name)
    # report.graph            → networkx.Graph (bipartite)
    # report.central_promoters → list sorted by betweenness centrality
    # report.overlapping_cos  → list of company clusters
    # report.render_html()    → interactive pyvis HTML
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx

logger = logging.getLogger(__name__)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class PromoterNode:
    """A promoter / director in the network."""
    din: str
    name: str
    companies: List[str] = field(default_factory=list)
    betweenness: float = 0.0
    degree: int = 0


@dataclass
class PromoterNetworkReport:
    """Output of the promoter network analysis."""
    graph: nx.Graph = field(default_factory=nx.Graph)
    promoter_nodes: List[PromoterNode] = field(default_factory=list)
    central_promoters: List[PromoterNode] = field(default_factory=list)
    overlapping_companies: List[List[str]] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    risk_score: float = 0.0

    @property
    def has_overlapping_control(self) -> bool:
        return bool(self.overlapping_companies)

    def render_html(self, height: str = "500px") -> str:
        """Render as interactive pyvis network."""
        try:
            from pyvis.network import Network
        except ImportError:
            return "<p>pyvis not installed. Run: pip install pyvis</p>"

        net = Network(height=height, width="100%", notebook=False)
        net.from_nx(self.graph)

        # Colour nodes: director = blue, company = green
        for node in net.nodes:
            nid = node["id"]
            is_company = self.graph.nodes[nid].get("type") == "company"
            node["color"] = "#16a34a" if is_company else "#2563eb"
            node["shape"] = "box" if is_company else "dot"
            node["title"] = f"{'🏢' if is_company else '👤'} {nid}"

        return net.generate_html()

    def render_image(self, figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)
        pos = nx.spring_layout(self.graph, seed=42)

        # Separate node types
        company_nodes = [n for n, d in self.graph.nodes(data=True) if d.get("type") == "company"]
        director_nodes = [n for n, d in self.graph.nodes(data=True) if d.get("type") == "director"]

        nx.draw_networkx_nodes(self.graph, pos, nodelist=company_nodes,
                               node_color="#16a34a", node_size=800, ax=ax)
        nx.draw_networkx_nodes(self.graph, pos, nodelist=director_nodes,
                               node_color="#2563eb", node_size=500, ax=ax)
        nx.draw_networkx_edges(self.graph, pos, ax=ax, alpha=0.5)
        nx.draw_networkx_labels(self.graph, pos, font_size=8, ax=ax)

        ax.set_title("Promoter ↔ Company Relationship Network", fontsize=12)
        ax.legend(
            handles=[
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#16a34a', markersize=10, label='Company'),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#2563eb', markersize=10, label='Director'),
            ],
            loc="upper right",
        )
        ax.axis("off")
        return fig


# ── Mapper ────────────────────────────────────────────────────────────────────

class PromoterNetworkMapper:
    """
    Builds a bipartite director–company graph and computes centrality metrics.

    Parameters
    ----------
    primary_company : str
        The company being appraised (used for highlighting in-group vs. out-group).
    """

    def __init__(self, primary_company: str = "Target Company") -> None:
        self.primary_company = primary_company

    # ── Main entry point ──────────────────────────────────────────────────────
    def build(
        self,
        directors: List[Dict],
        additional_companies: Optional[List[Dict]] = None,
    ) -> PromoterNetworkReport:
        """
        Build the promoter network.

        Parameters
        ----------
        directors : list of dict
            Each dict must have at minimum: 'din', 'name'.
            Optionally: 'companies' – list of all companies the director holds DIN in.
        additional_companies : list of dict, optional
            {'company_name': str, 'directors': [din, …]} for related entities.
        """
        report = PromoterNetworkReport()
        G = nx.Graph()

        # ── Add primary company node ───────────────────────────────────────────
        G.add_node(self.primary_company, type="company", primary=True)

        # ── Add directors from primary company ────────────────────────────────
        for d in directors:
            din  = d.get("din", d.get("name", ""))
            name = d.get("name", din)
            G.add_node(din, type="director", name=name)
            G.add_edge(din, self.primary_company, role=d.get("designation", "Director"))

            # If director holds positions in other companies
            for other_co in d.get("companies", []):
                if other_co and other_co != self.primary_company:
                    G.add_node(other_co, type="company", primary=False)
                    G.add_edge(din, other_co, role="Director")

        # ── Add additional related companies ───────────────────────────────────
        for arc in (additional_companies or []):
            co_name  = arc.get("company_name", "")
            co_dins  = arc.get("directors", [])
            if co_name:
                G.add_node(co_name, type="company", primary=False)
                for din in co_dins:
                    if G.has_node(din):
                        G.add_edge(din, co_name, role="Director")

        report.graph = G

        # ── Centrality metrics ─────────────────────────────────────────────────
        if G.number_of_nodes() > 1:
            betweenness: Dict[str, float] = nx.betweenness_centrality(G, normalized=True)
        else:
            betweenness = {}

        promoter_nodes: List[PromoterNode] = []
        for node, data in G.nodes(data=True):
            if data.get("type") == "director":
                cos = [
                    nb for nb in G.neighbors(node)
                    if G.nodes[nb].get("type") == "company"
                ]
                pn = PromoterNode(
                    din=node,
                    name=data.get("name", node),
                    companies=cos,
                    betweenness=betweenness.get(node, 0.0),
                    degree=G.degree(node),
                )
                promoter_nodes.append(pn)

        report.promoter_nodes = promoter_nodes
        report.central_promoters = sorted(
            promoter_nodes, key=lambda p: p.betweenness, reverse=True
        )[:5]

        # ── Overlapping companies ──────────────────────────────────────────────
        report.overlapping_companies = self._find_overlapping_clusters(G)

        # ── Flags ─────────────────────────────────────────────────────────────
        multi_co_directors = [p for p in promoter_nodes if len(p.companies) > 2]
        if multi_co_directors:
            names = ", ".join(p.name for p in multi_co_directors[:3])
            report.flags.append(
                f"⚠ Directors with 3+ company affiliations: {names}. "
                "Verify for fund diversion risk."
            )

        company_count = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "company")
        report.risk_score = min(company_count * 5 + len(multi_co_directors) * 10, 100.0)

        logger.info(
            "PromoterNetwork: %d directors, %d companies, %d overlapping clusters",
            len(promoter_nodes), company_count, len(report.overlapping_companies),
        )
        return report

    # ── Helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _find_overlapping_clusters(G: nx.Graph) -> List[List[str]]:
        """
        Find company clusters that share directors.
        Two companies are in the same cluster if they share ≥1 director.
        Returns list of clusters (each cluster = list of company names).
        """
        company_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "company"]
        clusters: List[List[str]] = []
        visited: set = set()

        for co in company_nodes:
            if co in visited:
                continue
            # BFS / DFS through shared directors
            cluster = set()
            queue = [co]
            while queue:
                current = queue.pop()
                if current in visited:
                    continue
                visited.add(current)
                if G.nodes[current].get("type") == "company":
                    cluster.add(current)
                    for director in G.neighbors(current):
                        for sibling_co in G.neighbors(director):
                            if G.nodes[sibling_co].get("type") == "company" and sibling_co not in visited:
                                queue.append(sibling_co)

            if len(cluster) > 1:
                clusters.append(sorted(cluster))

        return clusters
