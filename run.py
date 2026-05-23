#!/usr/bin/env python3
"""Run the Parkinson's Disease Multi-Agent Model."""

from parkinson_model import ParkinsonModel
import pandas as pd


def main():
    # Create model with GBA mutation enabled
    print("Starting Parkinson's Disease simulation with GBA mutation...")
    model = ParkinsonModel(
        num_neurons=10,
        num_microglia=3,
        num_astrocytes=3,
        mito_per_neuron=5,
        alpha_syn_per_neuron=10,
        grid_size=20,
        enable_logging=True,
        gba_mutated=True  # Enable GBA mutation
    )
    
    # Run for 200 steps
    for step in range(200):
        model.step()
        
        # Print progress every 20 steps
        if step % 20 == 0:
            healthy = model._count_healthy_neurons()
            stressed = model._count_stressed_neurons()
            mito_dysf = model._count_mitodysf_neurons()
            apoptotic = model._count_apoptotic_neurons()
            oligomer = model._count_alpha_syn_oligomer()
            fibril = model._count_alpha_syn_fibril()
            
            print(f"Step {step}: Healthy={healthy}, Stressed={stressed}, "
                  f"MitoDysf={mito_dysf}, Apoptotic={apoptotic}, "
                  f"α-syn: O={oligomer}, F={fibril}")
    
    # Save results
    df = model.datacollector.get_model_vars_dataframe()
    df.to_csv("data/processed/simulation_results.csv")
    print("\n✅ Results saved to data/processed/simulation_results.csv")
    
    # Export causal logs
    model.export_logs()
    print("✅ Causal logs exported")


if __name__ == "__main__":
    main()