#!/usr/bin/env python3
"""
Compare healthy vs Parkinson-like scenarios using causal graphs.
"""
from parkinson_model import ParkinsonModel
from analysis import CausalGraphBuilder, GraphAbstraction, GraphMetrics, GraphExporter
import pandas as pd
import networkx as nx
from pathlib import Path
import random


def build_containment_map(model: ParkinsonModel) -> dict:
    """Build containment map from L1 agents to L2 containers."""
    containment = {}
    for agent in model.agents:
        if hasattr(agent, 'parent_neuron') and agent.parent_neuron:
            containment[str(agent.unique_id)] = str(agent.parent_neuron.unique_id)
        elif hasattr(agent, 'unique_id'):
            containment[str(agent.unique_id)] = str(agent.unique_id)
    return containment


def build_type_map(model: ParkinsonModel) -> dict:
    """Build type map from agent_id to agent type."""
    type_map = {}
    for agent in model.agents:
        type_map[str(agent.unique_id)] = agent.__class__.__name__
    return type_map


def run_scenario(name: str, gba_mutated: bool, steps: int = 300) -> dict:
    """
    Run a simulation scenario and extract graph metrics.
    
    Args:
        name: Scenario name (e.g., 'healthy', 'parkinson')
        gba_mutated: Whether GBA mutation is enabled
        steps: Number of simulation steps
    
    Returns:
        Dictionary with graph metrics and exported file paths
    """
    print(f"\n{'='*60}")
    print(f"Running scenario: {name.upper()}")
    print(f"GBA mutated: {gba_mutated}")
    print('='*60)
    
    # Small test but it works
    model = ParkinsonModel(
        num_neurons=25,
        num_microglia=5,
        num_astrocytes=5,
        mito_per_neuron=5,
        alpha_syn_per_neuron=10,
        grid_size=30,
        enable_logging=True,
        gba_mutated=gba_mutated
    )
    
    # Add small random stimulus to healthy scenario to trigger dynamics
    if not gba_mutated:
        print("  → Adding small random stimulus to healthy scenario")
    
    # Trigger initial mutation for Parkinson scenario
    if gba_mutated:
        # mutaded more α-syn to simulate better
        mutations_triggered = 0
        for agent in model.agents:
            if hasattr(agent, 'alpha_synucleins') and agent.alpha_synucleins:
                for i in range(min(3, len(agent.alpha_synucleins))):
                    agent.alpha_synucleins[i].receive_mutation()
                    agent.alpha_synucleins[i].conf_change()
                    mutations_triggered += 1
                break
        print(f"  → Initial α-syn mutations triggered: {mutations_triggered}")
    
    # Run simulation
    for step in range(steps):
        
        # Add small random stimulus to healthy scenario at step 10
        if not gba_mutated and step == 10:
            # stressed 2 neuron ;)
            stressed_count = 0
            for agent in model.agents:
                if hasattr(agent, 'receive_stress') and stressed_count < 2:
                    agent.receive_stress()
                    stressed_count += 1
            print(f"  → Random stress stimulus applied to {stressed_count} neurons")
        
        model.step()
        
        # Print progress every 50 steps
        if step % 50 == 0 and step > 0:
            healthy = model._count_healthy_neurons()
            stressed = model._count_stressed_neurons()
            mito_dysf = model._count_mitodysf_neurons()
            apoptotic = model._count_apoptotic_neurons()
            oligomer = model._count_alpha_syn_oligomer()
            fibril = model._count_alpha_syn_fibril()
            print(f"  Step {step}: H={healthy}, S={stressed}, M={mito_dysf}, A={apoptotic}, α: O={oligomer}, F={fibril}")
    
    # Build graphs from events
    events = model.logger.events if model.logger else []
    print(f"  Total events: {len(events)}")
    
    if not events:
        print(f"  ⚠️ No events recorded for {name}")
        return {'error': 'No events recorded', 'name': name}
    
    builder = CausalGraphBuilder(events)
    raw_graph = builder.build_raw_graph()
    aggregated_graph = builder.build_time_aggregated_graph()
    
    # Apply abstractions
    containment_map = build_containment_map(model)
    type_map = build_type_map(model)
    
    abstraction = GraphAbstraction(aggregated_graph)
    l2_graph = abstraction.apply_containment_abstraction(containment_map)
    
    abstraction.reset()
    type_graph = abstraction.apply_type_abstraction(type_map)
    
    abstraction.reset()
    state_graph = abstraction.apply_state_abstraction()
    
    abstraction.reset()
    topology_graph = abstraction.apply_topological_abstraction(min_cycle_size=2)
    
    # Compute metrics
    metrics = GraphMetrics(aggregated_graph)
    all_metrics = metrics.get_all_metrics()
    
    # Add scenario-specific metrics
    all_metrics['final_healthy_neurons'] = model._count_healthy_neurons()
    all_metrics['final_stressed_neurons'] = model._count_stressed_neurons()
    all_metrics['final_mito_dysf_neurons'] = model._count_mitodysf_neurons()
    all_metrics['final_apoptotic_neurons'] = model._count_apoptotic_neurons()
    all_metrics['final_alpha_syn_oligomer'] = model._count_alpha_syn_oligomer()
    all_metrics['final_alpha_syn_fibril'] = model._count_alpha_syn_fibril()
    
    # Export graphs
    exporter = GraphExporter(f"data/graphs/{name}")
    graphs = {
        'raw': raw_graph,
        'aggregated': aggregated_graph,
        'l2_containment': l2_graph,
        'type': type_graph,
        'state': state_graph,
        'topology': topology_graph
    }
    
    exported = exporter.export_abstracted_graphs(graphs, prefix=f"{name}")
    
    # Export metrics
    metrics_df = pd.DataFrame([all_metrics])
    metrics_df.to_csv(f"data/processed/metrics_{name}.csv")
    
    return {
        'name': name,
        'metrics': all_metrics,
        'graph_files': exported,
        'events_count': len(events)
    }


def compare_scenarios(healthy_result: dict, parkinson_result: dict):
    """
    Compare metrics between healthy and Parkinson scenarios.
    """
    print("\n" + "="*60)
    print("COMPARISON: HEALTHY vs PARKINSON")
    print("="*60)
    
    # Handle missing data
    if 'error' in healthy_result:
        print(f"Healthy scenario error: {healthy_result.get('error')}")
        print("Proceeding with Parkinson scenario only...")
        return show_parkinson_only(parkinson_result)
    
    if 'error' in parkinson_result:
        print(f"Parkinson scenario error: {parkinson_result.get('error')}")
        return
    
    h = healthy_result['metrics']
    p = parkinson_result['metrics']
    
    # Helper function to format change percentage, just to avoid something like "+infinite"
    def format_change(healthy_val, parkinson_val):
        if healthy_val == 0:
            if parkinson_val == 0:
                return "0%"
            else:
                return "NEW"
        else:
            change = ((parkinson_val - healthy_val) / healthy_val) * 100
            if change > 0:
                return f"+{change:.1f}%"
            else:
                return f"{change:.1f}%"
    
    # Helper to format numbers with appropriate precision (.2f is good)
    def format_number(val):
        if isinstance(val, float):
            return f"{val:.2f}"
        return str(val)
    
    # Key metrics to compare
    comparisons = [
        ('Neurons (Healthy)', h.get('final_healthy_neurons', 0), p.get('final_healthy_neurons', 0)),
        ('Neurons (Stressed)', h.get('final_stressed_neurons', 0), p.get('final_stressed_neurons', 0)),
        ('Neurons (MitoDysf)', h.get('final_mito_dysf_neurons', 0), p.get('final_mito_dysf_neurons', 0)),
        ('Neurons (Apoptotic)', h.get('final_apoptotic_neurons', 0), p.get('final_apoptotic_neurons', 0)),
        ('α-syn (Oligomer)', h.get('final_alpha_syn_oligomer', 0), p.get('final_alpha_syn_oligomer', 0)),
        ('α-syn (Fibril)', h.get('final_alpha_syn_fibril', 0), p.get('final_alpha_syn_fibril', 0)),
        ('Graph nodes', h.get('num_nodes', 0), p.get('num_nodes', 0)),
        ('Graph edges', h.get('num_edges', 0), p.get('num_edges', 0)),
        ('Cycle density', h.get('cycle_density', 0), p.get('cycle_density', 0)),
        ('Number of cycles', h.get('num_cycles', 0), p.get('num_cycles', 0)),
        ('Avg out-degree', h.get('avg_out_degree', 0), p.get('avg_out_degree', 0)),
        ('Max out-degree', h.get('max_out_degree', 0), p.get('max_out_degree', 0)),
    ]
    
    print("\n Metric Comparison:")
    print("-" * 65)
    print(f"{'Metric':<22} {'Healthy':<14} {'Parkinson':<14} {'Change':<12}")
    print("-" * 65)
    
    for name, healthy_val, parkinson_val in comparisons:
        if isinstance(healthy_val, (int, float)) and isinstance(parkinson_val, (int, float)):
            # Format values
            healthy_str = format_number(healthy_val)
            parkinson_str = format_number(parkinson_val)
            change_str = format_change(healthy_val, parkinson_val)
            print(f"{name:<22} {healthy_str:<14} {parkinson_str:<14} {change_str:<12}")
    
    print("-" * 65)
    
    # Summary interpretation in a smart way
    print("\n Interpretation:")
    print("-" * 45)
    
    if p.get('final_apoptotic_neurons', 0) > h.get('final_apoptotic_neurons', 0):
        apoptotic_count = p.get('final_apoptotic_neurons', 0)
        print(f"  ✓ Neuronal death observed in Parkinson scenario ({apoptotic_count} neurons)")
    elif p.get('final_apoptotic_neurons', 0) > 0:
        print(f"  ✓ Neuronal death observed only in Parkinson scenario ({p.get('final_apoptotic_neurons', 0)} neurons)")
    else:
        print("  !!! No neuronal death detected (may need longer simulation)")
    
    if p.get('final_alpha_syn_oligomer', 0) > h.get('final_alpha_syn_oligomer', 0):
        print("  ✓ Increased α-syn aggregation in Parkinson scenario")
    
    if p.get('cycle_density', 0) > h.get('cycle_density', 0):
        cycles = p.get('num_cycles', 0)
        density = p.get('cycle_density', 0)
        print(f"  ✓ {cycles} causal cycles detected (feedback loops) with density {density:.3f}")
    
    if p.get('num_edges', 0) > h.get('num_edges', 0):
        diff = p.get('num_edges', 0) - h.get('num_edges', 0)
        print(f"  ✓ {diff} more causal interactions in Parkinson scenario")
    
    if p.get('max_out_degree', 0) > h.get('max_out_degree', 0):
        print(f"  ✓ Max out-degree increased from {h.get('max_out_degree', 0)} to {p.get('max_out_degree', 0)}")
    
    print("\n Graphs exported to data/graphs/healthy/ and data/graphs/parkinson/")


def show_parkinson_only(parkinson_result: dict):
    """
    Show detailed analysis for Parkinson scenario only.
    """
    if 'error' in parkinson_result:
        print(f"Parkinson scenario error: {parkinson_result.get('error')}")
        return
    
    p = parkinson_result['metrics']
    
    print("\n PARKINSON SCENARIO METRICS:")
    print("-" * 40)
    print(f"  Total events recorded: {parkinson_result.get('events_count', 0)}")
    print(f"  Graph nodes: {p.get('num_nodes', 0)}")
    print(f"  Graph edges: {p.get('num_edges', 0)}")
    print(f"  Cycle density: {p.get('cycle_density', 0):.4f}")
    print(f"  Number of cycles: {p.get('num_cycles', 0)}")
    print(f"  Avg out-degree: {p.get('avg_out_degree', 0):.2f}")
    print(f"  Max out-degree: {p.get('max_out_degree', 0)}")
    
    print("\n FINAL POPULATION STATE:")
    print("-" * 40)
    print(f"  Healthy neurons: {p.get('final_healthy_neurons', 0)}")
    print(f"  Stressed neurons: {p.get('final_stressed_neurons', 0)}")
    print(f"  MitoDysf neurons: {p.get('final_mito_dysf_neurons', 0)}")
    print(f"  Apoptotic neurons: {p.get('final_apoptotic_neurons', 0)}")
    print(f"  α-syn oligomers: {p.get('final_alpha_syn_oligomer', 0)}")
    print(f"  α-syn fibrils: {p.get('final_alpha_syn_fibril', 0)}")
    
    print("\n Key Observations:")
    print("-" * 40)
    
    if p.get('final_alpha_syn_oligomer', 0) > 0:
        print("  ✓ α-syn aggregation occurred (pathological hallmark)")
    
    if p.get('final_apoptotic_neurons', 0) > 0:
        print("  ✓ Neuronal death observed")
    
    if p.get('final_stressed_neurons', 0) > 0 or p.get('final_mito_dysf_neurons', 0) > 0:
        print("  ✓ Cellular stress and mitochondrial dysfunction present")
    
    if p.get('num_cycles', 0) > 0:
        print(f"  ✓ {p.get('num_cycles', 0)} causal cycles detected (feedback loops)")
    
    print("\n Graphs exported to data/graphs/parkinson/")
    print("   Open 'parkinson_type.graphml' in Gephi to visualize the causal network")
    print("   Open 'parkinson_state.graphml' to see state transition patterns")


def main():
    """Run both scenarios and compare."""
    
    # Create output directories
    Path("data/graphs/healthy").mkdir(parents=True, exist_ok=True)
    Path("data/graphs/parkinson").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/logs").mkdir(parents=True, exist_ok=True)
    
    # Here I can add all the scenarios that I want eheheh

    # Run healthy scenario (GBA wildtype + random stimulus to avoid 0 interactiond)
    healthy_result = run_scenario("healthy", gba_mutated=False, steps=300)
    
    # Run Parkinson scenario (GBA mutated + initial α-syn mutation)
    parkinson_result = run_scenario("parkinson", gba_mutated=True, steps=300)
    
    # Compare
    compare_scenarios(healthy_result, parkinson_result)
    
    print("\n" + "="*60)
    print("DONE")
    print("="*60)


if __name__ == "__main__":
    main()