"""
Multi-level graph abstraction functions.
Implements containment-based, type-based, state-based, and topological abstractions.
"""
import networkx as nx
from collections import defaultdict
from typing import Dict, Any, Tuple, Set, List, Optional
from itertools import combinations


class GraphAbstraction:
    """
    Apply abstraction functions to causal graphs.
    
    Implements:
    - Containment-based clustering (L1 → L2 projection)
    - Agent type clustering
    - State-based clustering
    - Topological contraction (cycles, cliques, communities)
    """
    
    def __init__(self, graph: nx.DiGraph):
        """
        Initialize with a causal graph.
        
        Args:
            graph: NetworkX directed graph (nodes: (agent_id, state) tuples)
        """
        self.original_graph = graph.copy()
        self.current_graph = graph.copy()
    
    # ========================================================================
    # Helper Methods
    # ========================================================================
    
    def _get_edge_action(self, data: Dict) -> str:
        """
        Safely extract action from edge data.
        Handles both 'action' (single) and 'actions' (list) formats.
        """
        if 'action' in data:
            return data['action']
        elif 'actions' in data and data['actions']:
            return data['actions'][0]
        else:
            return 'unknown'
    
    def _get_edge_count(self, data: Dict) -> int:
        """
        Safely extract count from edge data.
        """
        if 'count' in data:
            return data['count']
        elif 'weight' in data:
            return data['weight']
        else:
            return 1
    
    # ========================================================================
    # Containment-Based Abstraction (L1 → L2)
    # ========================================================================

    def apply_containment_abstraction(self, containment_map: Dict[str, str]) -> nx.DiGraph:
        """
        Apply containment-based clustering.
        Projects L1 agents (mitochondria, α-syn) onto their containing L2 agents (neurons).
        """
        G_abstract = nx.DiGraph()
        
        # Track aggregated internal states for each L2 node
        internal_states = defaultdict(lambda: {
            'mito_efficient': 0,
            'mito_dysfunctional': 0,
            'mito_fragmented': 0,
            'mito_permeable': 0,
            'alpha_monomer': 0,
            'alpha_oligomer': 0,
            'alpha_fibril': 0,
            'alpha_mutated': 0
        })
        
        node_to_container = {}
        
        for node in self.current_graph.nodes():
            agent_id, state = node
            container = containment_map.get(agent_id, agent_id)
            node_to_container[node] = container
            
            if 'mito' in agent_id or 'alpha' in agent_id:
                self._update_internal_state(internal_states[container], state)
        
        # Add nodes (L2 agents)
        for container in set(node_to_container.values()):
            G_abstract.add_node(container, internal_state=str(internal_states[container]))
        
        # Add edges (projected)
        for u, v, data in self.current_graph.edges(data=True):
            container_u = node_to_container.get(u, u)
            container_v = node_to_container.get(v, v)
            
            action = self._get_edge_action(data)
            count = self._get_edge_count(data)
            
            if G_abstract.has_edge(container_u, container_v):
                G_abstract[container_u][container_v]['count'] += count
                # Store as comma-separated string instead of list
                current_actions = G_abstract[container_u][container_v].get('actions', '')
                if action not in current_actions.split(','):
                    new_actions = f"{current_actions},{action}" if current_actions else action
                    G_abstract[container_u][container_v]['actions'] = new_actions
            else:
                G_abstract.add_edge(
                    container_u, container_v,
                    count=count,
                    actions=action
                )
        
        self.current_graph = G_abstract
        return G_abstract

    def _update_internal_state(self, state_dict: Dict, state: str):
        """Update internal state counters based on state string."""
        state_lower = state.lower()
        if 'efficient' in state_lower:
            state_dict['mito_efficient'] += 1
        elif 'dysfunctional' in state_lower:
            state_dict['mito_dysfunctional'] += 1
        elif 'fragmented' in state_lower:
            state_dict['mito_fragmented'] += 1
        elif 'permeable' in state_lower:
            state_dict['mito_permeable'] += 1
        elif 'monomer' in state_lower:
            state_dict['alpha_monomer'] += 1
        elif 'oligomer' in state_lower:
            state_dict['alpha_oligomer'] += 1
        elif 'fibril' in state_lower:
            state_dict['alpha_fibril'] += 1
        elif 'mutated' in state_lower:
            state_dict['alpha_mutated'] += 1
    
    # ========================================================================
    # Agent Type Abstraction
    # ========================================================================
    
    def apply_type_abstraction(self, type_map: Dict[str, str]) -> nx.DiGraph:
        """
        Apply agent type clustering.
        Groups all agents of the same type into a single node.
        
        Args:
            type_map: Dict mapping agent_id to type string
                     e.g., {'neuron_0': 'Neuron', 'mito_0_0': 'Mitochondrion'}
        
        Returns:
            Abstracted graph G^(type) where nodes are agent types
        """
        G_abstract = nx.DiGraph()
        
        # Map each node to its type
        node_to_type = {}
        for node in self.current_graph.nodes():
            if isinstance(node, tuple) and len(node) == 2:
                agent_id, state = node
            else:
                agent_id = str(node)
                state = str(node)
            agent_type = type_map.get(agent_id, 'Unknown')
            node_to_type[node] = (agent_type, state)
        
        # Add nodes (type, state) combinations
        for node, (atype, state) in node_to_type.items():
            type_node = (atype, state)
            G_abstract.add_node(type_node, agent_type=atype, state=state)
        
        # Add edges with weights
        for u, v, data in self.current_graph.edges(data=True):
            type_u = node_to_type[u]
            type_v = node_to_type[v]
            count = self._get_edge_count(data)
            
            if G_abstract.has_edge(type_u, type_v):
                G_abstract[type_u][type_v]['weight'] += count
            else:
                G_abstract.add_edge(type_u, type_v, weight=count)
        
        self.current_graph = G_abstract
        return G_abstract
    
    # ========================================================================
    # State-Based Abstraction
    # ========================================================================
    
    def apply_state_abstraction(self) -> nx.DiGraph:
        """
        Apply state-based clustering.
        Groups all agents sharing the same state, regardless of type.
        
        Returns:
            Abstracted graph G^(state) where nodes are state names
        """
        G_abstract = nx.DiGraph()
        
        # Group nodes by state
        state_groups = defaultdict(list)
        for node in self.current_graph.nodes():
            if isinstance(node, tuple) and len(node) == 2:
                _, state = node
            else:
                state = str(node)
            state_groups[state].append(node)
        
        # Add nodes (states)
        for state, nodes in state_groups.items():
            G_abstract.add_node(state, count=len(nodes))
        
        # Add edges between states
        for u, v, data in self.current_graph.edges(data=True):
            u_state = u[1] if isinstance(u, tuple) else str(u)
            v_state = v[1] if isinstance(v, tuple) else str(v)
            count = self._get_edge_count(data)
            
            if G_abstract.has_edge(u_state, v_state):
                G_abstract[u_state][v_state]['weight'] += count
            else:
                G_abstract.add_edge(u_state, v_state, weight=count)
        
        self.current_graph = G_abstract
        return G_abstract
    
    # ========================================================================
    # Topological Abstraction (Cycle Contraction)
    # ========================================================================
    
    def apply_topological_abstraction(self, min_cycle_size: int = 2) -> nx.DiGraph:
        """
        Apply topological contraction.
        Detects and contracts cycles (SCCs with size >= min_cycle_size).
        
        Args:
            min_cycle_size: Minimum size for a cycle to be contracted
        
        Returns:
            Contracted graph G^(cycles) where cycles become single nodes
        """
        # Find strongly connected components
        sccs = list(nx.strongly_connected_components(self.current_graph))
        
        # Identify cycles (non-trivial SCCs)
        cycles = [scc for scc in sccs if len(scc) >= min_cycle_size]
        
        # Create contraction mapping
        contraction_map = {}
        cycle_nodes = []
        
        for i, cycle in enumerate(cycles):
            cycle_node = f"Cycle_{i}"
            cycle_nodes.append(cycle_node)
            for node in cycle:
                contraction_map[node] = cycle_node
        
        # Remaining nodes map to themselves
        for node in self.current_graph.nodes():
            if node not in contraction_map:
                contraction_map[node] = node
        
        # Build contracted graph
        G_contracted = nx.DiGraph()
        
        # Add contracted nodes
        for node in set(contraction_map.values()):
            G_contracted.add_node(node)
        
        # Add edges
        for u, v, data in self.current_graph.edges(data=True):
            u_contracted = contraction_map[u]
            v_contracted = contraction_map[v]
            count = self._get_edge_count(data)
            
            if u_contracted != v_contracted:
                if G_contracted.has_edge(u_contracted, v_contracted):
                    G_contracted[u_contracted][v_contracted]['weight'] += count
                else:
                    G_contracted.add_edge(u_contracted, v_contracted, weight=count)
        
        self.current_graph = G_contracted
        return G_contracted
    
    # ========================================================================
    # Community Detection (Louvain)
    # ========================================================================
    
    def detect_communities(self, undirected: bool = True) -> Dict[Any, int]:
        """
        Detect communities using the Louvain algorithm.
        
        Args:
            undirected: Whether to treat the graph as undirected
        
        Returns:
            Dictionary mapping node to community ID
        """
        try:
            import community as community_louvain
        except ImportError:
            # Fallback to simple connected components
            print("Warning: python-louvain not installed. Using connected components.")
            if undirected:
                G_und = self.current_graph.to_undirected()
                components = list(nx.connected_components(G_und))
            else:
                components = list(nx.weakly_connected_components(self.current_graph))
            
            communities = {}
            for i, comp in enumerate(components):
                for node in comp:
                    communities[node] = i
            return communities
        
        # Use Louvain algorithm
        if undirected:
            G_work = self.current_graph.to_undirected()
        else:
            G_work = self.current_graph
        
        return community_louvain.best_partition(G_work)
    
    # ========================================================================
    # Pipeline Methods
    # ========================================================================
    
    def reset(self):
        """Reset to original graph."""
        self.current_graph = self.original_graph.copy()
    
    def apply_pipeline(self, abstractions: List[str], **kwargs) -> nx.DiGraph:
        """
        Apply a sequence of abstractions.
        
        Args:
            abstractions: List of abstraction names in order
                         Supported: 'containment', 'type', 'state', 'topology'
            **kwargs: Additional arguments for specific abstractions
        
        Returns:
            Graph after applying all abstractions
        """
        self.reset()
        
        for abstr in abstractions:
            if abstr == 'containment':
                containment_map = kwargs.get('containment_map', {})
                self.apply_containment_abstraction(containment_map)
            elif abstr == 'type':
                type_map = kwargs.get('type_map', {})
                self.apply_type_abstraction(type_map)
            elif abstr == 'state':
                self.apply_state_abstraction()
            elif abstr == 'topology':
                min_size = kwargs.get('min_cycle_size', 2)
                self.apply_topological_abstraction(min_size)
        
        return self.current_graph