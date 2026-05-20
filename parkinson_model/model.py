"""Parkinson's Disease Multi-Agent Model."""
import mesa
import random
from .agents import (
    NeuronAgent, MicrogliaAgent, AstrocyteAgent,
    MitochondrionAgent, AlphaSynucleinAgent,
    NeuronState, MicrogliaState
)


class ParkinsonModel(mesa.Model):
    """Main model class for Parkinson's Disease simulation."""
    
    def __init__(self, 
                 num_neurons=10,
                 num_microglia=2,
                 mito_per_neuron=5,
                 alpha_syn_per_neuron=10,
                 grid_size=20,
                 seed=None):
        super().__init__(seed=seed)
        self.num_neurons = num_neurons
        self.num_microglia = num_microglia
        self.mito_per_neuron = mito_per_neuron
        self.alpha_syn_per_neuron = alpha_syn_per_neuron
        self.grid_size = grid_size
        
        # Create grid
        self.grid = mesa.space.MultiGrid(grid_size, grid_size, torus=True)
        
        # Data collector
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Neurons_Healthy": self._count_healthy_neurons,
                "Neurons_Stressed": self._count_stressed_neurons,
                "Neurons_MitoDysf": self._count_mitodysf_neurons,
                "Neurons_Apoptotic": self._count_apoptotic_neurons,
                "Microglia_Activated": self._count_activated_microglia,
            }
        )
        
        # Create agents
        self._create_agents()
        
        # Causal logger
        self.causal_log = []
        
        self.running = True
    
    def _create_agents(self):
        """Create all agents and their internal components."""
        # Create neurons
        for i in range(self.num_neurons):
            x = self.random.randrange(self.grid_size)
            y = self.random.randrange(self.grid_size)
            
            neuron = NeuronAgent(self)
            self.grid.place_agent(neuron, (x, y))
            
            # Create mitochondria inside this neuron
            for j in range(self.mito_per_neuron):
                mito = MitochondrionAgent(self, parent_neuron=neuron)
                neuron.mitochondria.append(mito)
            
            # Create α-synuclein inside this neuron
            for j in range(self.alpha_syn_per_neuron):
                alpha = AlphaSynucleinAgent(self, parent_neuron=neuron)
                neuron.alpha_synucleins.append(alpha)
        
        # Create microglia
        for i in range(self.num_microglia):
            x = self.random.randrange(self.grid_size)
            y = self.random.randrange(self.grid_size)
            microglia = MicrogliaAgent(self)
            self.grid.place_agent(microglia, (x, y))
    
    def _count_healthy_neurons(self):
        return sum(1 for a in self.agents if isinstance(a, NeuronAgent) 
                  and a.state == NeuronState.HEALTHY)
    
    def _count_stressed_neurons(self):
        return sum(1 for a in self.agents if isinstance(a, NeuronAgent) 
                  and a.state == NeuronState.STRESSED)
    
    def _count_mitodysf_neurons(self):
        return sum(1 for a in self.agents if isinstance(a, NeuronAgent) 
                  and a.state == NeuronState.MITO_DYSF)
    
    def _count_apoptotic_neurons(self):
        return sum(1 for a in self.agents if isinstance(a, NeuronAgent) 
                  and a.state == NeuronState.APOPTOTIC)
    
    def _count_activated_microglia(self):
        return sum(1 for a in self.agents if isinstance(a, MicrogliaAgent) 
                  and a.state in [MicrogliaState.ACTIVATED, MicrogliaState.INFLAMMATORY])
    
    def step(self):
        """Advance the model by one step."""
        # Ottieni tutti gli agenti e mescolali per ordine casuale
        all_agents = list(self.agents)
        random.shuffle(all_agents)
        
        # Esegui lo step di ogni agente
        for agent in all_agents:
            agent.step()
        
        # Colleziona i dati
        self.datacollector.collect(self)