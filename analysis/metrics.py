"""
Quantitative metrics for graph comparison and analysis.
Implements Jaccard index, cycle density, community size, and node centrality.
"""
import networkx as nx
import numpy as np
from typing import Dict, Any, Set, Tuple, List


class GraphMetrics:
    """
    Compute quantitative metrics for causal graphs.
    """
    
    def __init__(self, graph: nx.DiGraph):
        """
        Initialize with a graph.
        
        Args:
            graph: NetworkX directed graph
        """
        self.graph = graph
    
    # ========================================================================
    # Graph Similarity (Jaccard Index)
    # ========================================================================
    
    @staticmethod
    def jaccard_similarity(G1: nx.DiGraph, G2: nx.DiGraph) -> float:
        """
        Compute Jaccard similarity between two graphs based on edge sets.
        
        J(G1, G2) = |E1 ∩ E2| / |E1 ∪ E2|
        
        Returns:
            Similarity score between 0 and 1
        """
        edges1 = set(G1.edges())
        edges2 = set(G2.edges())
        
        if len(edges1) == 0 and len(edges2) == 0:
            return 1.0
        
        intersection = len(edges1 & edges2)
        union = len(edges1 | edges2)
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def weighted_jaccard_similarity(G1: nx.DiGraph, G2: nx.DiGraph) -> float:
        """
        Compute weighted Jaccard similarity.
        
        Jw(G1, G2) = Σ min(w1(e), w2(e)) / Σ max(w1(e), w2(e))
        
        Returns:
            Weighted similarity score between 0 and 1
        """
        # Get edge weights
        weights1 = {(u, v): G1[u][v].get('weight', 1) for u, v in G1.edges()}
        weights2 = {(u, v): G2[u][v].get('weight', 1) for u, v in G2.edges()}
        
        all_edges = set(weights1.keys()) | set(weights2.keys())
        
        sum_min = 0.0
        sum_max = 0.0
        
        for edge in all_edges:
            w1 = weights1.get(edge, 0)
            w2 = weights2.get(edge, 0)
            sum_min += min(w1, w2)
            sum_max += max(w1, w2)
        
        return sum_min / sum_max if sum_max > 0 else 0.0
    
    # ========================================================================
    # Cycle Density
    # ========================================================================
    
    def cycle_density(self) -> float:
        """
        Compute cycle density ρ_cycle = |SCC_{≥2}| / |V|
        
        Returns:
            Density of non-trivial strongly connected components
        """
        sccs = list(nx.strongly_connected_components(self.graph))
        non_trivial_sccs = [scc for scc in sccs if len(scc) >= 2]
        
        num_nodes = self.graph.number_of_nodes()
        if num_nodes == 0:
            return 0.0
        
        return len(non_trivial_sccs) / num_nodes
    
    def get_cycles(self) -> List[Set[Any]]:
        """
        Get all non-trivial cycles (SCCs with size >= 2).
        
        Returns:
            List of cycles (each cycle is a set of nodes)
        """
        sccs = list(nx.strongly_connected_components(self.graph))
        return [scc for scc in sccs if len(scc) >= 2]
    
    # ========================================================================
    # Community Metrics
    # ========================================================================
    
    def community_size(self, communities: Dict[Any, int]) -> float:
        """
        Compute average community size μ = (1/|C|) Σ |c|
        
        Args:
            communities: Dictionary mapping node to community ID
        
        Returns:
            Average community size
        """
        if not communities:
            return 0.0
        
        community_counts = {}
        for community_id in communities.values():
            community_counts[community_id] = community_counts.get(community_id, 0) + 1
        
        avg_size = sum(community_counts.values()) / len(community_counts)
        return avg_size
    
    def modularity(self, communities: Dict[Any, int]) -> float:
        """
        Compute modularity of the partition.
        
        Args:
            communities: Dictionary mapping node to community ID
        
        Returns:
            Modularity score (higher = better community structure)
        """
        return nx.community.modularity(
            self.graph.to_undirected(),
            self._partition_to_communities(communities)
        )
    
    def _partition_to_communities(self, communities: Dict[Any, int]) -> List[Set[Any]]:
        """Convert community dict to list of sets."""
        community_dict = {}
        for node, comm_id in communities.items():
            if comm_id not in community_dict:
                community_dict[comm_id] = set()
            community_dict[comm_id].add(node)
        return list(community_dict.values())
    
    # ========================================================================
    # Node Centrality
    # ========================================================================
    
    def weighted_in_degree(self) -> Dict[Any, float]:
        """
        Compute weighted in-degree for each node.
        
        Returns:
            Dictionary mapping node to weighted in-degree
        """
        in_degree = {}
        for node in self.graph.nodes():
            total = 0
            for _, _, data in self.graph.in_edges(node, data=True):
                total += data.get('weight', 1)
            in_degree[node] = total
        return in_degree
    
    def weighted_out_degree(self) -> Dict[Any, float]:
        """
        Compute weighted out-degree for each node.
        
        Returns:
            Dictionary mapping node to weighted out-degree
        """
        out_degree = {}
        for node in self.graph.nodes():
            total = 0
            for _, _, data in self.graph.out_edges(node, data=True):
                total += data.get('weight', 1)
            out_degree[node] = total
        return out_degree
    
    def centrality_scores(self) -> Dict[Any, Dict[str, float]]:
        """
        Compute multiple centrality measures.
        
        Returns:
            Dictionary mapping node to dict of centrality scores
        """
        scores = {}
        
        for node in self.graph.nodes():
            scores[node] = {
                'in_degree': self.weighted_in_degree().get(node, 0),
                'out_degree': self.weighted_out_degree().get(node, 0),
                'degree_centrality': nx.degree_centrality(self.graph).get(node, 0),
                'betweenness_centrality': nx.betweenness_centrality(self.graph).get(node, 0),
            }
        
        return scores
    
    # ========================================================================
    # Summary Statistics
    # ========================================================================
    
    def get_all_metrics(self, communities: Dict[Any, int] = None) -> Dict[str, Any]:
        """
        Compute all metrics for the current graph.
        
        Args:
            communities: Optional pre-computed communities
        
        Returns:
            Dictionary with all metrics
        """
        metrics = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'cycle_density': self.cycle_density(),
            'num_cycles': len(self.get_cycles()),
            'is_directed': self.graph.is_directed(),
        }
        
        # Degree metrics
        in_deg = self.weighted_in_degree()
        out_deg = self.weighted_out_degree()
        
        if in_deg:
            metrics['avg_in_degree'] = np.mean(list(in_deg.values()))
            metrics['max_in_degree'] = max(in_deg.values())
        if out_deg:
            metrics['avg_out_degree'] = np.mean(list(out_deg.values()))
            metrics['max_out_degree'] = max(out_deg.values())
        
        # Community metrics (if provided)
        if communities:
            metrics['avg_community_size'] = self.community_size(communities)
            metrics['modularity'] = self.modularity(communities)
            metrics['num_communities'] = len(set(communities.values()))
        
        return metrics