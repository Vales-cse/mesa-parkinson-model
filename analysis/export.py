"""
Graph export utilities.
Exports graphs in GraphML format compatible with Gephi and other tools.
"""
import networkx as nx
from pathlib import Path
from typing import Dict, Any, Optional
import json


class GraphExporter:
    """
    Export graphs to various formats.
    """
    
    def __init__(self, output_dir: str = "data/graphs"):
        """
        Initialize exporter with output directory.
        
        Args:
            output_dir: Directory to save exported graphs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _sanitize_value(self, value: Any) -> Any:
        """
        Convert non-serializable values to GraphML-compatible types.
        GraphML only supports: int, float, bool, str.
        """
        if isinstance(value, list):
            # Convert list to comma-separated string
            return ','.join(str(v) for v in value)
        elif isinstance(value, dict):
            # Convert dict to JSON string
            return json.dumps(value)
        elif isinstance(value, tuple):
            # Convert tuple to string
            return str(value)
        elif isinstance(value, (str, int, float, bool)):
            return value
        elif value is None:
            return ''
        else:
            return str(value)
    
    def _sanitize_attributes(self, graph: nx.DiGraph) -> nx.DiGraph:
        """
        Convert non-serializable attributes to strings for GraphML compatibility.
        Creates a new graph with sanitized attributes.
        """
        # Create a new graph
        graph_copy = nx.DiGraph()
        
        # Copy nodes with sanitized attributes
        for node, attrs in graph.nodes(data=True):
            sanitized_attrs = {}
            for key, value in attrs.items():
                sanitized_attrs[key] = self._sanitize_value(value)
            graph_copy.add_node(node, **sanitized_attrs)
        
        # Copy edges with sanitized attributes
        for u, v, attrs in graph.edges(data=True):
            sanitized_attrs = {}
            for key, value in attrs.items():
                sanitized_attrs[key] = self._sanitize_value(value)
            graph_copy.add_edge(u, v, **sanitized_attrs)
        
        return graph_copy
    
    def to_graphml(self, graph: nx.DiGraph, filename: str) -> str:
        """
        Export graph to GraphML format (compatible with Gephi).
        
        Args:
            graph: NetworkX graph
            filename: Output filename (without extension)
        
        Returns:
            Path to the saved file
        """
        filepath = self.output_dir / f"{filename}.graphml"
        
        # Sanitize attributes for GraphML compatibility
        graph_clean = self._sanitize_attributes(graph)
        
        # Try with lxml first, fallback to XML
        try:
            nx.write_graphml(graph_clean, str(filepath))
        except Exception as e:
            print(f"Warning: write_graphml failed ({e}), trying write_graphml_xml...")
            try:
                nx.write_graphml_xml(graph_clean, str(filepath))
            except Exception as e2:
                print(f"Warning: write_graphml_xml also failed ({e2}), trying simple export...")
                # Fallback: export only essential attributes
                graph_simple = nx.DiGraph()
                for node in graph_clean.nodes():
                    graph_simple.add_node(str(node))
                for u, v in graph_clean.edges():
                    graph_simple.add_edge(str(u), str(v))
                nx.write_graphml(graph_simple, str(filepath))
        
        print(f"Graph exported to {filepath}")
        return str(filepath)
    
    def to_gexf(self, graph: nx.DiGraph, filename: str) -> str:
        """
        Export graph to GEXF format (compatible with Gephi).
        
        Args:
            graph: NetworkX graph
            filename: Output filename (without extension)
        
        Returns:
            Path to the saved file
        """
        filepath = self.output_dir / f"{filename}.gexf"
        
        # Sanitize attributes
        graph_clean = self._sanitize_attributes(graph)
        nx.write_gexf(graph_clean, str(filepath))
        
        print(f"Graph exported to {filepath}")
        return str(filepath)
    
    def to_json(self, graph: nx.DiGraph, filename: str) -> str:
        """
        Export graph to JSON format for web visualization.
        
        Args:
            graph: NetworkX graph
            filename: Output filename (without extension)
        
        Returns:
            Path to the saved file
        """
        filepath = self.output_dir / f"{filename}.json"
        
        # Convert to JSON-serializable format
        data = {
            'nodes': [],
            'edges': []
        }
        
        for node in graph.nodes():
            node_data = {'id': str(node)}
            
            # Handle tuple nodes
            if isinstance(node, tuple) and len(node) == 2:
                node_data['agent_id'] = node[0]
                node_data['state'] = node[1]
            else:
                node_data['name'] = str(node)
            
            # Add attributes
            for key, value in graph.nodes[node].items():
                node_data[key] = self._sanitize_value(value)
            
            data['nodes'].append(node_data)
        
        for u, v, attrs in graph.edges(data=True):
            edge_data = {
                'source': str(u),
                'target': str(v),
                'weight': attrs.get('weight', attrs.get('count', 1))
            }
            
            # Add action info
            if 'action' in attrs:
                edge_data['action'] = self._sanitize_value(attrs['action'])
            elif 'actions' in attrs:
                edge_data['action'] = self._sanitize_value(attrs['actions'])
            
            data['edges'].append(edge_data)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Graph exported to {filepath}")
        return str(filepath)
    
    def export_abstracted_graphs(
        self,
        graphs: Dict[str, nx.DiGraph],
        prefix: str = "causal_graph"
    ) -> Dict[str, Any]:
        """
        Export multiple abstracted graphs with different formats.
        
        Args:
            graphs: Dictionary mapping abstraction name to graph
            prefix: Prefix for filenames
        
        Returns:
            Dictionary mapping abstraction name to exported file paths
        """
        exported = {}
        
        for name, graph in graphs.items():
            filename = f"{prefix}_{name}"
            exported[name] = {
                'graphml': self.to_graphml(graph, filename),
                'json': self.to_json(graph, filename)
            }
        
        return exported