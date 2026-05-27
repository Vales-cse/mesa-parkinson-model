"""
Causal graph builder from simulation event logs.
Constructs dynamic causal graphs G_t as defined in the formal specification.
"""
import networkx as nx
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional


class CausalGraphBuilder:
    """
    Builds causal graphs from event logs.
    
    Each node is identified by (agent_id, state).
    Each edge represents a causal influence: (source_node, target_node, action).
    """
    
    def __init__(self, events: List[Dict[str, Any]]):
        """
        Initialize the builder with a list of events.
        
        Args:
            events: List of event dictionaries from CausalLogger
        """
        self.events = events
        self.graph = None
    
    def build_raw_graph(self) -> nx.MultiDiGraph:
        """
        Build the raw causal graph G_t from all events.
        
        Returns:
            NetworkX MultiDiGraph where:
            - Nodes: (agent_id, state) tuples
            - Edges: (source, target, action) with temporal info
        """
        G = nx.MultiDiGraph()
        
        for event in self.events:
            # Create source node (agent in source state)
            src_node = (event['src_id'], event['src_state'])
            
            # Create target node (agent in new state)
            tgt_node = (event['tgt_id'], event['tgt_new'])
            
            # Add nodes
            G.add_node(src_node, agent_type=event['src_type'])
            G.add_node(tgt_node, agent_type=event['tgt_type'])
            
            # Add edge with metadata
            G.add_edge(
                src_node, tgt_node,
                action=event['action'],
                step=event['step'],
                key=event['action']  # For MultiDiGraph
            )
        
        self.graph = G
        return G
    
    def build_time_aggregated_graph(self, time_window: Tuple[int, int] = None) -> nx.MultiDiGraph:
        """
        Build time-aggregated graph \overline{G}_{[t1,t2]}.
        
        Args:
            time_window: (t_start, t_end) inclusive. If None, uses all events.
        
        Returns:
            Aggregated graph with combined edges from the time window.
        """
        if time_window is None:
            events_filtered = self.events
        else:
            t_start, t_end = time_window
            events_filtered = [e for e in self.events if t_start <= e['step'] <= t_end]
        
        G = nx.MultiDiGraph()
        
        for event in events_filtered:
            src_node = (event['src_id'], event['src_state'])
            tgt_node = (event['tgt_id'], event['tgt_new'])
            
            G.add_node(src_node, agent_type=event['src_type'])
            G.add_node(tgt_node, agent_type=event['tgt_type'])
            
            G.add_edge(
                src_node, tgt_node,
                action=event['action'],
                count=1
            )
        
        # Merge parallel edges by counting
        merged_G = nx.DiGraph()
        for u, v, data in G.edges(data=True):
            if merged_G.has_edge(u, v):
                merged_G[u][v]['count'] += 1
                if data['action'] not in merged_G[u][v]['actions']:
                    merged_G[u][v]['actions'].append(data['action'])
            else:
                merged_G.add_edge(u, v, count=1, actions=[data['action']])
        
        # Copy node attributes
        for node, attrs in G.nodes(data=True):
            merged_G.add_node(node, **attrs)
        
        return merged_G
    
    def get_graph_at_step(self, step: int) -> nx.MultiDiGraph:
        """
        Extract the causal graph at a specific simulation step.
        
        Args:
            step: The simulation step to extract
        
        Returns:
            Graph containing only events at that step
        """
        return self.build_time_aggregated_graph((step, step))
    
    def get_graph_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of the current graph.
        
        Returns:
            Dictionary with graph metrics
        """
        if self.graph is None:
            self.build_raw_graph()
        
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'node_types': self._count_node_types(),
            'action_counts': self._count_actions(),
            'density': nx.density(self.graph) if self.graph.number_of_nodes() > 0 else 0
        }
    
    def _count_node_types(self) -> Dict[str, int]:
        """Count nodes by agent type."""
        counts = defaultdict(int)
        for node, attrs in self.graph.nodes(data=True):
            counts[attrs.get('agent_type', 'unknown')] += 1
        return dict(counts)
    
    def _count_actions(self) -> Dict[str, int]:
        """Count edges by action type."""
        counts = defaultdict(int)
        for _, _, data in self.graph.edges(data=True):
            counts[data.get('action', 'unknown')] += 1
        return dict(counts)