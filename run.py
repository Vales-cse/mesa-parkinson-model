"""Run the Parkinson's Disease Multi-Agent Model."""

from parkinson_model import ParkinsonModel

def main():
    # Create model with default parameters
    model = ParkinsonModel(
        num_neurons=10,
        num_microglia=2,
        mito_per_neuron=5,
        alpha_syn_per_neuron=10,
        grid_size=15
    )
    
    # Run for 100 steps
    for step in range(100):
        model.step()
        
        # Print progress every 10 steps
        if step % 10 == 0:
            healthy = model._count_healthy_neurons()
            stressed = model._count_stressed_neurons()
            apoptotic = model._count_apoptotic_neurons()
            print(f"Step {step}: Healthy={healthy}, Stressed={stressed}, Apoptotic={apoptotic}")
    
    # Save results
    df = model.datacollector.get_model_vars_dataframe()
    df.to_csv("data/processed/simulation_results.csv")
    print("\nResults saved to data/processed/simulation_results.csv")

if __name__ == "__main__":
    main()