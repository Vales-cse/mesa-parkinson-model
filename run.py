#!/usr/bin/env python3
"""
Run the Parkinson's Disease Multi-Agent Model and export causal graphs.
Single scenario simulation with Parkinson-like configuration.
"""
from parkinson_model import ParkinsonModel
from analysis import CausalGraphBuilder, GraphAbstraction, GraphMetrics, GraphExporter
import pandas as pd
import networkx as nx
from pathlib import Path


def build_containment_map(model: ParkinsonModel) -> dict:
    """
    Build containment map from L1 agents to L2 containers.
    
    Args:
        model: The ParkinsonModel instance
    
    Returns:
        Dictionary mapping L1 agent_id to container (neuron) agent_id
    """
    containment = {}
    
    for agent in model.agents:
        if hasattr(agent, 'parent_neuron') and agent.parent_neuron:
            containment[str(agent.unique_id)] = str(agent.parent_neuron.unique_id)
        elif hasattr(agent, 'unique_id'):
            containment[str(agent.unique_id)] = str(agent.unique_id)
    
    return containment


def build_type_map(model: ParkinsonModel) -> dict:
    """
    Build type map from agent_id to agent type.
    
    Args:
        model: The ParkinsonModel instance
    
    Returns:
        Dictionary mapping agent_id to type string
    """
    type_map = {}
    
    for agent in model.agents:
        type_map[str(agent.unique_id)] = agent.__class__.__name__
    
    return type_map


def format_number(val):
    """Format number with appropriate precision."""
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)

def analyze_state_chain(model):
    """Analyze and print the pathological cascade."""
    print("\n" + "="*60)
    print("PATHOLOGICAL CASCADE ANALYSIS")
    print("="*60)
    
    # Count states
    alpha_states = {'MONOMER': 0, 'OLIGOMER': 0, 'FIBRIL': 0, 'MUTATED': 0}
    mito_states = {'EFFICIENT': 0, 'DYSFUNCTIONAL': 0, 'FRAGMENTED': 0, 'PERMEABLE': 0}
    neuron_states = {'HEALTHY': 0, 'STRESSED': 0, 'MITO_DYSF': 0, 'APOPTOTIC': 0}
    
    for agent in model.agents:
        if hasattr(agent, 'state'):
            state_name = agent.state.name if hasattr(agent.state, 'name') else str(agent.state)
            if 'MONOMER' in state_name:
                alpha_states['MONOMER'] += 1
            elif 'OLIGOMER' in state_name:
                alpha_states['OLIGOMER'] += 1
            elif 'FIBRIL' in state_name:
                alpha_states['FIBRIL'] += 1
            elif 'MUTATED' in state_name:
                alpha_states['MUTATED'] += 1
            elif 'EFFICIENT' in state_name:
                mito_states['EFFICIENT'] += 1
            elif 'DYSFUNCTIONAL' in state_name:
                mito_states['DYSFUNCTIONAL'] += 1
            elif 'FRAGMENTED' in state_name:
                mito_states['FRAGMENTED'] += 1
            elif 'PERMEABLE' in state_name:
                mito_states['PERMEABLE'] += 1
            elif 'HEALTHY' in state_name:
                neuron_states['HEALTHY'] += 1
            elif 'STRESSED' in state_name:
                neuron_states['STRESSED'] += 1
            elif 'MITO_DYSF' in state_name:
                neuron_states['MITO_DYSF'] += 1
            elif 'APOPTOTIC' in state_name:
                neuron_states['APOPTOTIC'] += 1
    
    print("\n α-synuclein Cascade:")
    print("   MONOMER → OLIGOMER → FIBRIL → MUTATED")
    print(f"   {alpha_states['MONOMER']:4d} → {alpha_states['OLIGOMER']:4d} → {alpha_states['FIBRIL']:4d} → {alpha_states['MUTATED']:4d}")
    
    print("\n Mitochondrion Cascade:")
    print("   EFFICIENT → DYSFUNCTIONAL → FRAGMENTED → PERMEABLE")
    print(f"   {mito_states['EFFICIENT']:4d} → {mito_states['DYSFUNCTIONAL']:4d} → {mito_states['FRAGMENTED']:4d} → {mito_states['PERMEABLE']:4d}")
    
    print("\n Neuron Cascade:")
    print("   HEALTHY → STRESSED → MITO_DYSF → APOPTOTIC")
    print(f"   {neuron_states['HEALTHY']:4d} → {neuron_states['STRESSED']:4d} → {neuron_states['MITO_DYSF']:4d} → {neuron_states['APOPTOTIC']:4d}")
    
    # Calculate progression percentages
    total_alpha = sum(alpha_states.values())
    total_mito = sum(mito_states.values())
    total_neurons = sum(neuron_states.values())
    
    print("\n Progression Summary:")
    print("-" * 35)
    if total_alpha > 0:
        aggregated = alpha_states['OLIGOMER'] + alpha_states['FIBRIL']
        print(f"  α-synuclein aggregated: {aggregated}/{total_alpha} ({aggregated/total_alpha*100:.1f}%)")
    if total_mito > 0:
        damaged = mito_states['DYSFUNCTIONAL'] + mito_states['FRAGMENTED'] + mito_states['PERMEABLE']
        print(f"  Mitochondria damaged: {damaged}/{total_mito} ({damaged/total_mito*100:.1f}%)")
    if total_neurons > 0:
        affected = total_neurons - neuron_states['HEALTHY']
        print(f"  Neurons affected: {affected}/{total_neurons} ({affected/total_neurons*100:.1f}%)")
    
    # Identify bottlenecks
    print("\n Critical Observations:")
    print("-" * 35)
    
    # Check if aggregation is occurring
    if alpha_states['OLIGOMER'] > 0 or alpha_states['FIBRIL'] > 0:
        print("  ✓ α-synuclein aggregation detected (pathological hallmark)")
    
    # Check mitochondrial damage
    if mito_states['DYSFUNCTIONAL'] > 0 or mito_states['FRAGMENTED'] > 0:
        print("  ✓ Mitochondrial dysfunction detected")
    
    # Check neuronal stress
    if neuron_states['STRESSED'] > 0:
        print("  ✓ Neuronal stress detected")
    
    # Check apoptosis
    if neuron_states['APOPTOTIC'] > 0:
        print(f"  ✓ Neuronal death detected ({neuron_states['APOPTOTIC']} neurons)")
    
    # Identify cascade progression
    if alpha_states['OLIGOMER'] > 0 and mito_states['DYSFUNCTIONAL'] == 0:
        print(" !!! α-synuclein aggregated but no mitochondrial damage (early stage)")
    elif alpha_states['OLIGOMER'] > 0 and mito_states['DYSFUNCTIONAL'] > 0 and neuron_states['APOPTOTIC'] == 0:
        print(" !!! Mitochondrial damage present but no neuronal death (mid stage)")
    elif neuron_states['APOPTOTIC'] > 0:
        print(" !!! Neuronal death detected (late stage)")


def main():
    print("="*60)
    print("PARKINSON'S DISEASE MULTI-AGENT SIMULATION")
    print("="*60)
    
    # Print configuration data
    print("\n Simulation Configuration:")
    print(f"   Neurons: 25")
    print(f"   Microglia: 5")
    print(f"   Astrocytes: 5")
    print(f"   Mitochondria per neuron: 5")
    print(f"   α-synuclein per neuron: 10")
    print(f"   Grid size: 30x30")
    print(f"   GBA mutation: ENABLED")
    print(f"   Steps: 300")
    
    model = ParkinsonModel(
        num_neurons=25,
        num_microglia=5,
        num_astrocytes=5,
        mito_per_neuron=5,
        alpha_syn_per_neuron=10,
        grid_size=30,
        enable_logging=True,
        gba_mutated=True
    )
    
    # Trigger initial α-syn mutations
    print("\n Initializing pathology...")
    mutations_triggered = 0
    for agent in model.agents:
        if hasattr(agent, 'alpha_synucleins') and agent.alpha_synucleins:
            for i in range(min(3, len(agent.alpha_synucleins))):
                agent.alpha_synucleins[i].receive_mutation()
                agent.alpha_synucleins[i].conf_change()
                mutations_triggered += 1
            break
    print(f"   → Initial α-syn mutations triggered: {mutations_triggered}")
    
    # Run simulation
    print("\n --- Running simulation ---")
    print("-" * 50)
    
    for step in range(300):
        model.step()
        
        if step % 50 == 0 and step > 0:
            healthy = model._count_healthy_neurons()
            stressed = model._count_stressed_neurons()
            mito_dysf = model._count_mitodysf_neurons()
            apoptotic = model._count_apoptotic_neurons()
            oligomer = model._count_alpha_syn_oligomer()
            fibril = model._count_alpha_syn_fibril()
            
            print(f"  Step {step:3d}: H={healthy:2d}, S={stressed:2d}, "
                  f"M={mito_dysf:2d}, A={apoptotic:2d}, α: O={oligomer:3d}, F={fibril:2d}")
    
    print("-" * 50)
    
    # Final state
    print("\n FINAL POPULATION STATE:")
    print("-" * 35)
    healthy_final = model._count_healthy_neurons()
    stressed_final = model._count_stressed_neurons()
    mito_dysf_final = model._count_mitodysf_neurons()
    apoptotic_final = model._count_apoptotic_neurons()
    oligomer_final = model._count_alpha_syn_oligomer()
    fibril_final = model._count_alpha_syn_fibril()
    
    print(f"  Healthy neurons:   {healthy_final}")
    print(f"  Stressed neurons:  {stressed_final}")
    print(f"  MitoDysf neurons:  {mito_dysf_final}")
    print(f"  Apoptotic neurons: {apoptotic_final}")
    print(f"  α-syn oligomers:   {oligomer_final}")
    print(f"  α-syn fibrils:     {fibril_final}")
    
    # ========================================================================
    # PATHOLOGICAL CASCADE ANALYSIS (At least we try...)
    # ========================================================================
    analyze_state_chain(model)
    
    # Save results
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df = model.datacollector.get_model_vars_dataframe()
    df.to_csv("data/processed/simulation_results.csv")
    print("\n Results saved to data/processed/simulation_results.csv")
    
    # Export logs
    log_files = model.export_logs()
    print(f" Logs exported: {log_files}")
    
    # ========================================================================
    # Build and export causal graphs
    # ========================================================================
    
    print("\n" + "="*60)
    print("BUILDING CAUSAL GRAPHS")
    print("="*60)
    
    # Get events from logger
    events = model.logger.events if model.logger else []
    print(f"Total events: {len(events)}")
    
    if events:
        # Build raw causal graph
        builder = CausalGraphBuilder(events)
        raw_graph = builder.build_raw_graph()
        print(f" Raw graph: {raw_graph.number_of_nodes()} nodes, {raw_graph.number_of_edges()} edges")
        
        # Build time-aggregated graph
        aggregated_graph = builder.build_time_aggregated_graph()
        print(f" Aggregated graph: {aggregated_graph.number_of_nodes()} nodes, {aggregated_graph.number_of_edges()} edges")
        
        # Prepare for abstractions
        containment_map = build_containment_map(model)
        type_map = build_type_map(model)
        
        # Apply abstractions
        abstraction = GraphAbstraction(aggregated_graph)
        
        # 1. Containment-based abstraction (L1 → L2)
        l2_graph = abstraction.apply_containment_abstraction(containment_map)
        print(f" L2 (containment) graph: {l2_graph.number_of_nodes()} nodes, {l2_graph.number_of_edges()} edges")
        
        # 2. Type-based abstraction
        type_graph = abstraction.apply_type_abstraction(type_map)
        print(f" Type graph: {type_graph.number_of_nodes()} nodes, {type_graph.number_of_edges()} edges")
        
        # 3. State-based abstraction
        abstraction.reset()
        state_graph = abstraction.apply_state_abstraction()
        print(f" State graph: {state_graph.number_of_nodes()} nodes, {state_graph.number_of_edges()} edges")
        
        # 4. Topological abstraction (cycle contraction)
        abstraction.reset()
        topology_graph = abstraction.apply_topological_abstraction(min_cycle_size=2)
        print(f" Topology graph: {topology_graph.number_of_nodes()} nodes, {topology_graph.number_of_edges()} edges")
        
        # Compute metrics
        metrics = GraphMetrics(aggregated_graph)
        all_metrics = metrics.get_all_metrics()
        
        print("\n Graph Metrics:")
        print("-" * 35)
        for key, value in all_metrics.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.4f}")
            else:
                print(f"   {key}: {value}")
        
        # Export all graphs
        Path("data/graphs").mkdir(parents=True, exist_ok=True)
        exporter = GraphExporter("data/graphs")
        
        graphs = {
            'raw': raw_graph,
            'aggregated': aggregated_graph,
            'l2_containment': l2_graph,
            'type': type_graph,
            'state': state_graph,
            'topology': topology_graph
        }
        
        exported = exporter.export_abstracted_graphs(graphs, prefix="parkinson")
        
        print("\n Graphs exported to data/graphs/")
        print("   - parkinson_raw.graphml: all causal events")
        print("   - parkinson_aggregated.graphml: time-aggregated")
        print("   - parkinson_l2_containment.graphml: cellular level")
        print("   - parkinson_type.graphml: by agent type")
        print("   - parkinson_state.graphml: state transitions")
        print("   - parkinson_topology.graphml: feedback loops")
        print("\n To visualize:")
        print("   1. Download Gephi from https://gephi.org/")
        print("   2. Open any .graphml file")
        print("   3. Apply ForceAtlas 2 layout")
        print("   4. Color nodes by 'agent_type' or 'state', trust me")
    
    else:
        print("!!! No events recorded. Run simulation with enable_logging=True")


if __name__ == "__main__":
    main()