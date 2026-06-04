# Parkinson's Disease Multi-Agent Model

A multi-agent system for simulating Parkinson's disease pathogenesis using the Mesa framework. This model captures the complex interactions between α-synuclein proteins, mitochondria, neurons, microglia, astrocytes, and genetic risk factors (GBA).

## Overview

Parkinson's disease (PD) is a multifactorial neurodegenerative disorder characterized by:

- α-synuclein aggregation (misfolding and accumulation)
- Mitochondrial dysfunction (damage to energy-producing organelles)
- Neuroinflammation (activation of microglia and astrocytes)
- Genetic risk factors (GBA mutations)

This model implements these mechanisms as a formal multi-agent system where each agent follows automaton-based dynamics with explicit active and reactive actions.

## Features

- **Multi-agent simulation**: Neurons, mitochondria, α-synuclein, microglia, astrocytes, and GBA factor
- **Causal logging**: Records all state transitions and interactions
- **Graph extraction**: Builds causal graphs from simulation events
- **Multi-level abstraction**: L1 (molecular) → L2 (cellular) → L3 (population)
- **Graph export**: GraphML format compatible with Gephi
- **Scenario comparison**: Compare healthy vs Parkinson-like configurations

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup Instructions

**1. Clone or download the repository**

```bash
git clone https://github.com/Vales-cse/mesa-parkinson-model
cd mesa-parkinson-model
```

**2. Create a virtual environment**

```bash
python3 -m venv venv
```

**3. Activate the virtual environment**

- Linux/Mac (WSL):
```bash
source venv/bin/activate
```

- Windows:
```bash
venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Verify installation**

```bash
python -c "import mesa; print(f'Mesa version: {mesa.__version__}')"
```

## Usage

### Single Simulation

Run a single Parkinson-like simulation (25 neurons, GBA mutated, 300 steps):

```bash
python run.py
```

This will:
- Simulate the Parkinson-like scenario
- Print population state every 50 steps
- Export causal graphs to `data/graphs/`
- Save metrics to `data/processed/simulation_results.csv`

### Compare Scenarios

Run both Healthy and Parkinson scenarios and compare results:

```bash
python compare_scenarios.py
```

This will:
- Run Healthy scenario (GBA wildtype + random stimulus)
- Run Parkinson scenario (GBA mutated + initial α-syn mutations)
- Compare metrics and show differences
- Export graphs to `data/graphs/healthy/` and `data/graphs/parkinson/`

### Cleanup Data

Remove all generated files (graphs, logs, processed data):

```bash
# Full cleanup
python cleanup.py

# Show disk usage without deleting
python cleanup.py --disk-usage

# Dry run (show what would be deleted)
python cleanup.py --dry-run
```

## Output Files

### Data Directory Structure

```
data/
├── graphs/                    # Exported causal graphs
│   ├── parkinson_raw.graphml
│   ├── parkinson_aggregated.graphml
│   ├── parkinson_l2_containment.graphml
│   ├── parkinson_type.graphml
│   ├── parkinson_state.graphml
│   ├── parkinson_topology.graphml
│   ├── healthy/               # From compare_scenarios.py
│   └── parkinson/             # From compare_scenarios.py
├── logs/                      # Raw event logs (CSV/JSON)
├── processed/                 # Simulation results and metrics
│   ├── simulation_results.csv
│   ├── metrics_healthy.csv
│   └── metrics_parkinson.csv
└── raw/                       # Raw input data (if any)
```

### Graph Files Explained

| File | Level | Description |
|------|-------|-------------|
| `*_raw.graphml` | L0 | All causal events, node = (agent_id, state) |
| `*_aggregated.graphml` | L0 | Time-aggregated, edges have weights |
| `*_l2_containment.graphml` | L1→L2 | Cellular level, agents projected into neurons |
| `*_type.graphml` | L2 | Nodes = agent types (Neuron, Microglia, etc.) |
| `*_state.graphml` | L2 | Nodes = states (HEALTHY, STRESSED, etc.) |
| `*_topology.graphml` | L3 | Cycles contracted into single nodes |

## Visualization with Gephi

**1. Download Gephi** from [gephi.org](https://gephi.org/) (free)

**2. Open a graph file**:
   - `File → Open` → select any `.graphml` file

**3. Apply layout**:
   - Go to `Layout` → Choose `ForceAtlas 2` → Click `Run`

**4. Color nodes**:
   - Go to `Partition` (top left)
   - Select `agent_type` or `state`
   - Click `Apply`

**5. Size nodes by degree**:
   - Go to `Ranking` (top left)
   - Select `Degree` → Choose min/max size

**6. Show edge weights**:
   - Go to `Ranking` (edges)
   - Select `weight` or `count`

### Recommended Workflow

1. Start with `*_type.graphml` (few nodes, easy to understand)
2. Then explore `*_state.graphml` (state transition chains)
3. Finally examine `*_l2_containment.graphml` (detailed cellular interactions)
4. Use `*_topology.graphml` to identify feedback loops

## Project Structure

```
mesa-parkinson-model/
├── parkinson_model/           # Core MAS implementation
│   ├── __init__.py           # Package exports
│   ├── agents.py             # All agent definitions
│   ├── model.py              # Main model class
│   └── logger.py             # Causal event logger
├── analysis/                  # Graph analysis module
│   ├── __init__.py
│   ├── causal_graph.py       # Graph builder from logs
│   ├── abstraction.py        # Multi-level abstraction
│   ├── metrics.py            # Quantitative metrics
│   └── export.py             # GraphML/JSON export
├── data/                      # Simulation outputs (auto-generated)
├── run.py                     # Single simulation entry point
├── compare_scenarios.py       # Scenario comparison
├── cleanup.py                 # Data cleanup utility
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Requirements

- Python 3.8+
- Mesa 3.x - Agent-based modeling framework
- NetworkX - Graph analysis
- Pandas - Data collection and export
- Matplotlib - Visualization (optional)
- lxml - GraphML export
- python-louvain - Community detection

See `requirements.txt` for exact versions.

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'mesa'` | Activate virtual environment: `source venv/bin/activate` |
| `ImportError: cannot import name 'RandomActivation'` | Normal for Mesa 3.x; our implementation uses custom scheduler |
| No events recorded | Ensure `enable_logging=True` in model initialization |
| GraphML export fails | Install lxml: `pip install lxml` |
| Gephi shows "a bunch of points" | Apply ForceAtlas 2 layout and color nodes by attribute |

### Expected Simulation Output

**Healthy scenario** should show:
- Most neurons remain healthy (20-25 healthy)
- Few α-syn oligomers (< 30)
- Zero or few causal cycles

**Parkinson scenario** should show:
- Neurons in MITO_DYSF or APOPTOTIC states
- Many α-syn oligomers (> 200)
- Multiple causal cycles (feedback loops)
- Higher graph density and edges count

## License

MIT License

## Authors

[Valerio Ascione] - [Sofia Cuccù]

---

*This project was developed as part of a Multi-Agent Systems course.*
