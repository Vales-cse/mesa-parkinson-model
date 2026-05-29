"""
Parkinson's Disease Multi-Agent Model.
Main model class orchestrating agents and their interactions.
"""
import mesa
import random
from .agents import (
    NeuronAgent, MicrogliaAgent, AstrocyteAgent,
    MitochondrionAgent, AlphaSynucleinAgent,
    NeuronState, MitochondrionState, AlphaSynState,
    MicrogliaState, AstrocyteState, GBAAgent, GBAState
)
from .logger import CausalLogger


class ParkinsonModel(mesa.Model):
    """
    Main model class for Parkinson's Disease simulation.
    
    Orchestrates all interactions between agents as defined in the
    Interaction Model section of the formal specification.
    """
    
    def __init__(self, 
                 num_neurons=10,
                 num_microglia=2,
                 num_astrocytes=2,
                 mito_per_neuron=5,
                 alpha_syn_per_neuron=10,
                 grid_size=20,
                 seed=None,
                 enable_logging=True,
                 gba_mutated=False):
        super().__init__(seed=seed)
        self.num_neurons = num_neurons
        self.num_microglia = num_microglia
        self.num_astrocytes = num_astrocytes
        self.mito_per_neuron = mito_per_neuron
        self.alpha_syn_per_neuron = alpha_syn_per_neuron
        self.grid_size = grid_size
        self.steps = 0
        
        # Create grid
        self.grid = mesa.space.MultiGrid(grid_size, grid_size, torus=True)
        
        # Initialize logger
        self.logger = CausalLogger() if enable_logging else None
        
        # Data collector
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "Neurons_Healthy": self._count_healthy_neurons,
                "Neurons_Stressed": self._count_stressed_neurons,
                "Neurons_MitoDysf": self._count_mitodysf_neurons,
                "Neurons_Apoptotic": self._count_apoptotic_neurons,
                "AlphaSyn_Oligomer": self._count_alpha_syn_oligomer,
                "AlphaSyn_Fibril": self._count_alpha_syn_fibril,
                "Microglia_Activated": self._count_activated_microglia,
                "Microglia_Inflammatory": self._count_inflammatory_microglia,
                "Astrocyte_Reactive": self._count_reactive_astrocytes,
            }
        )
        
        # Create GBA agent (genetic risk factor)
        initial_gba_state = GBAState.MUTATED if gba_mutated else GBAState.WILDTYPE
        self.gba = GBAAgent(self, initial_gba_state)
        
        # Create all agents
        self._create_agents()
        
        # Track removed agents (for phagocytosis)
        self.removed_agents = []
        
        self.running = True
    
    # ========================================================================
    # Agent Creation
    # ========================================================================
    
    def _create_agents(self):
        """Create all agents and their internal components."""
        # Create neurons with their internal components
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
            
            # Optionally trigger a mutation in the first neuron's first α-syn
            if i == 0 and self.gba.is_mutated:
                neuron.alpha_synucleins[0].receive_mutation()
        
        # Create microglia
        for i in range(self.num_microglia):
            x = self.random.randrange(self.grid_size)
            y = self.random.randrange(self.grid_size)
            microglia = MicrogliaAgent(self)
            self.grid.place_agent(microglia, (x, y))
        
        # Create astrocytes
        for i in range(self.num_astrocytes):
            x = self.random.randrange(self.grid_size)
            y = self.random.randrange(self.grid_size)
            astrocyte = AstrocyteAgent(self)
            self.grid.place_agent(astrocyte, (x, y))
    
    # ========================================================================
    # Counters for Data Collection
    # ========================================================================
    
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
    
    def _count_alpha_syn_oligomer(self):
        return sum(1 for a in self.agents if isinstance(a, AlphaSynucleinAgent) 
                  and a.state == AlphaSynState.OLIGOMER)
    
    def _count_alpha_syn_fibril(self):
        return sum(1 for a in self.agents if isinstance(a, AlphaSynucleinAgent) 
                  and a.state == AlphaSynState.FIBRIL)
    
    def _count_activated_microglia(self):
        return sum(1 for a in self.agents if isinstance(a, MicrogliaAgent) 
                  and a.state == MicrogliaState.ACTIVATED)
    
    def _count_inflammatory_microglia(self):
        return sum(1 for a in self.agents if isinstance(a, MicrogliaAgent) 
                  and a.state == MicrogliaState.INFLAMMATORY)
    
    def _count_reactive_astrocytes(self):
        return sum(1 for a in self.agents if isinstance(a, AstrocyteAgent) 
                  and a.state == AstrocyteState.REACTIVE)
    
    # ========================================================================
    # Interaction Processing
    # ========================================================================
    
    def _process_alpha_syn_mito_interactions(self):
        """
        E_αSyn-Mito: α-syn → mitochondrion (propagate → receiveDamage)
        When α-syn in oligomer or fibril state propagates, target mitochondrion receives damage.
        """
        for alpha in [a for a in self.agents if isinstance(a, AlphaSynucleinAgent)]:
            if alpha.state in [AlphaSynState.OLIGOMER, AlphaSynState.FIBRIL]:
                if alpha.parent_neuron:
                    for mito in alpha.parent_neuron.mitochondria:
                        old_state = mito.state.name
                        mito.receive_damage()
                        if self.logger:
                            self.logger.log_interaction(
                                step=self.steps,
                                src_agent=alpha,
                                action='propagate',
                                tgt_agent=mito,
                                tgt_old_state=old_state,
                                tgt_new_state=mito.state.name
                            )
    
    def _process_mito_neuron_interactions(self):
        """
        E_Mito-Neuron: mitochondrion → neuron (produceATP → senseATPDeficit)
        When mitochondria are dysfunctional or fragmented, they fail to produce enough ATP,
        causing the parent neuron to sense an ATP deficit.
        """
        for mito in [a for a in self.agents if isinstance(a, MitochondrionAgent)]:
            if mito.state in [MitochondrionState.DYSFUNCTIONAL, MitochondrionState.FRAGMENTED]:
                if mito.parent_neuron:
                    old_state = mito.parent_neuron.state.name
                    mito.parent_neuron.sense_ATP_deficit()
                    if self.logger:
                        self.logger.log_interaction(
                            step=self.steps,
                            src_agent=mito,
                            action='ATP_deficit',
                            tgt_agent=mito.parent_neuron,
                            tgt_old_state=old_state,
                            tgt_new_state=mito.parent_neuron.state.name
                        )
    
    def _process_neuron_alpha_syn_interactions(self):
        """
        E_Neuron-αSyn: neuron → α-syn (receiveStress → increased aggregation probability)
        Stressed neurons promote α-syn aggregation (feedback loop).
        """
        for neuron in [a for a in self.agents if isinstance(a, NeuronAgent)]:
            if neuron.state in [NeuronState.STRESSED, NeuronState.MITO_DYSF]:
                # With some probability, promote aggregation
                if random.random() < 0.1:  # 10% chance per step
                    for alpha in neuron.alpha_synucleins:
                        if alpha.state == AlphaSynState.MONOMER:
                            old_state = alpha.state.name
                            alpha.conf_change()  # Promote aggregation
                            if self.logger:
                                self.logger.log_interaction(
                                    step=self.steps,
                                    src_agent=neuron,
                                    action='promote_aggregation',
                                    tgt_agent=alpha,
                                    tgt_old_state=old_state,
                                    tgt_new_state=alpha.state.name
                                )
    
    def _process_alpha_syn_microglia_interactions(self):
        """
        E_αSyn-Microglia: α-syn → microglia (propagate → bindαSyn)
        Microglia detect α-syn aggregates and activate.
        """
        for microglia in [a for a in self.agents if isinstance(a, MicrogliaAgent)]:
            if microglia.state == MicrogliaState.SURVEILLANT:
                # Check nearby α-syn aggregates (within 2 cells)
                neighbors = self.grid.get_neighbors(microglia.pos, moore=True, radius=2)
                for neighbor in neighbors:
                    if isinstance(neighbor, AlphaSynucleinAgent):
                        if neighbor.state in [AlphaSynState.OLIGOMER, AlphaSynState.FIBRIL]:
                            old_state = microglia.state.name
                            microglia.bind_alpha_syn()
                            if self.logger:
                                self.logger.log_interaction(
                                    step=self.steps,
                                    src_agent=neighbor,
                                    action='bind_alpha_syn',
                                    tgt_agent=microglia,
                                    tgt_old_state=old_state,
                                    tgt_new_state=microglia.state.name
                                )
                            break  # Only need one trigger
    
    def _process_microglia_neuron_interactions(self):
        """
        E_Microglia-Neuron: microglia → neuron (releaseCytokines → receiveStress)
        Activated microglia release cytokines that stress neurons.
        """
        for microglia in [a for a in self.agents if isinstance(a, MicrogliaAgent)]:
            if microglia.state in [MicrogliaState.ACTIVATED, MicrogliaState.INFLAMMATORY]:
                # Affect neurons within 3 cells
                neighbors = self.grid.get_neighbors(microglia.pos, moore=True, radius=3)
                for neighbor in neighbors:
                    if isinstance(neighbor, NeuronAgent):
                        old_state = neighbor.state.name
                        neighbor.receive_stress()
                        if self.logger:
                            self.logger.log_interaction(
                                step=self.steps,
                                src_agent=microglia,
                                action='releaseCytokines',
                                tgt_agent=neighbor,
                                tgt_old_state=old_state,
                                tgt_new_state=neighbor.state.name
                            )
    
    def _process_microglia_phagocytosis(self):
        """
        E_Microglia-αSyn: microglia → α-syn (phagocytose → removal)
        Phagocytic microglia can clear α-syn aggregates.
        """
        for microglia in [a for a in self.agents if isinstance(a, MicrogliaAgent)]:
            if microglia.state == MicrogliaState.PHAGOCYTIC:
                neighbors = self.grid.get_neighbors(microglia.pos, moore=True, radius=1)
                for neighbor in neighbors:
                    if isinstance(neighbor, AlphaSynucleinAgent):
                        if neighbor.state in [AlphaSynState.OLIGOMER, AlphaSynState.FIBRIL]:
                            # Remove the α-syn aggregate
                            if self.logger:
                                self.logger.log_interaction(
                                    step=self.steps,
                                    src_agent=microglia,
                                    action='phagocytose',
                                    tgt_agent=neighbor,
                                    tgt_old_state=neighbor.state.name,
                                    tgt_new_state='REMOVED'
                                )
                            self.grid.remove_agent(neighbor)
                            self.removed_agents.append(neighbor)
                            break  # One phagocytosis per step
    
    def _process_astrocyte_neuron_interactions(self):
        """
        E_Astrocyte-Neuron: astrocyte → neuron
        - Supportive astrocytes provide support (protective)
        - Reactive/toxic astrocytes release harmful factors
        """
        for astrocyte in [a for a in self.agents if isinstance(a, AstrocyteAgent)]:
            neighbors = self.grid.get_neighbors(astrocyte.pos, moore=True, radius=2)
            for neighbor in neighbors:
                if isinstance(neighbor, NeuronAgent):
                    if astrocyte.state == AstrocyteState.SUPPORTIVE:
                        # Provide support (small chance of recovery)
                        if neighbor.state == NeuronState.STRESSED and random.random() < 0.05:
                            old_state = neighbor.state.name
                            neighbor.state = NeuronState.HEALTHY
                            if self.logger:
                                self.logger.log_interaction(
                                    step=self.steps,
                                    src_agent=astrocyte,
                                    action='provideSupport',
                                    tgt_agent=neighbor,
                                    tgt_old_state=old_state,
                                    tgt_new_state=neighbor.state.name
                                )
                    elif astrocyte.state in [AstrocyteState.REACTIVE, AstrocyteState.TOXIC]:
                        old_state = neighbor.state.name
                        neighbor.receive_stress()
                        if self.logger:
                            self.logger.log_interaction(
                                step=self.steps,
                                src_agent=astrocyte,
                                action='releaseFactors',
                                tgt_agent=neighbor,
                                tgt_old_state=old_state,
                                tgt_new_state=neighbor.state.name
                            )
    
    def _process_neuron_astrocyte_interactions(self):
        """
        E_Neuron-Astrocyte: neuron → astrocyte (receiveStress → senseInflammation)
        Damaged neurons signal to astrocytes, triggering reactive astrogliosis.
        """
        for neuron in [a for a in self.agents if isinstance(a, NeuronAgent)]:
            if neuron.state in [NeuronState.STRESSED, NeuronState.MITO_DYSF]:
                neighbors = self.grid.get_neighbors(neuron.pos, moore=True, radius=2)
                for neighbor in neighbors:
                    if isinstance(neighbor, AstrocyteAgent):
                        if neighbor.state == AstrocyteState.SUPPORTIVE:
                            old_state = neighbor.state.name
                            neighbor.sense_inflammation()
                            if self.logger:
                                self.logger.log_interaction(
                                    step=self.steps,
                                    src_agent=neuron,
                                    action='signal_damage',
                                    tgt_agent=neighbor,
                                    tgt_old_state=old_state,
                                    tgt_new_state=neighbor.state.name
                                )
    
    def _process_microglia_astrocyte_interactions(self):
        """
        E_Microglia-Astrocyte: microglia → astrocyte (releaseCytokines → senseInflammation)
        Microglial cytokines activate astrocytes.
        """
        for microglia in [a for a in self.agents if isinstance(a, MicrogliaAgent)]:
            if microglia.state in [MicrogliaState.ACTIVATED, MicrogliaState.INFLAMMATORY]:
                neighbors = self.grid.get_neighbors(microglia.pos, moore=True, radius=2)
                for neighbor in neighbors:
                    if isinstance(neighbor, AstrocyteAgent):
                        old_state = neighbor.state.name
                        neighbor.sense_inflammation()
                        if self.logger:
                            self.logger.log_interaction(
                                step=self.steps,
                                src_agent=microglia,
                                action='releaseCytokines',
                                tgt_agent=neighbor,
                                tgt_old_state=old_state,
                                tgt_new_state=neighbor.state.name
                            )
    
    def _process_astrocyte_microglia_interactions(self):
        """
        E_Astrocyte-Microglia: astrocyte → microglia (releaseFactors → receiveCytokines)
        Reactive astrocytes modulate microglial activity (amplification loop).
        """
        for astrocyte in [a for a in self.agents if isinstance(a, AstrocyteAgent)]:
            if astrocyte.state in [AstrocyteState.REACTIVE, AstrocyteState.TOXIC]:
                neighbors = self.grid.get_neighbors(astrocyte.pos, moore=True, radius=2)
                for neighbor in neighbors:
                    if isinstance(neighbor, MicrogliaAgent):
                        old_state = neighbor.state.name
                        neighbor.receive_cytokines()
                        if self.logger:
                            self.logger.log_interaction(
                                step=self.steps,
                                src_agent=astrocyte,
                                action='releaseFactors',
                                tgt_agent=neighbor,
                                tgt_old_state=old_state,
                                tgt_new_state=neighbor.state.name
                            )
    
    def _process_gba_alpha_syn_interactions(self):
        """
        E_GBA-αSyn: GBA → α-syn (impairLysosome → increased aggregation)
        GBA mutations increase α-syn aggregation probability.
        """
        if self.gba.is_mutated:
            # Increase aggregation probability for all α-syn
            for alpha in [a for a in self.agents if isinstance(a, AlphaSynucleinAgent)]:
                if alpha.state == AlphaSynState.MONOMER:
                    # Higher probability of aggregation (5x)
                    if random.random() < 0.05:
                        old_state = alpha.state.name
                        alpha.conf_change()
                        if self.logger:
                            self.logger.log_external_stimulus(
                                step=self.steps,
                                target_agent=alpha,
                                action='impairLysosome'
                            )
    
    def _process_gba_neuron_interactions(self):
        """
        E_GBA-Neuron: GBA → neuron (affectSynapticVesicles → receiveStress)
        GBA mutations independently stress neurons.
        """
        if self.gba.is_mutated:
            for neuron in [a for a in self.agents if isinstance(a, NeuronAgent)]:
                if neuron.state == NeuronState.HEALTHY and random.random() < 0.02:
                    old_state = neuron.state.name
                    neuron.receive_stress()
                    if self.logger:
                        self.logger.log_external_stimulus(
                            step=self.steps,
                            target_agent=neuron,
                            action='affectSynapticVesicles'
                        )
    
    def _process_neuron_neuron_propagation(self):
        """
        E_Neuron-Neuron: α-syn propagation between neighboring neurons.
        When a neuron has oligomeric α-syn, it CAN spread to nearby neurons.
        """
        # Get all neurons
        neurons = [a for a in self.agents if isinstance(a, NeuronAgent)]
        
        for neuron in neurons:
            # Check if this neuron has toxic α-syn
            has_toxic = any(a.state in [AlphaSynState.OLIGOMER, AlphaSynState.FIBRIL] 
                        for a in neuron.alpha_synucleins)
            
            if has_toxic:
                # Find neighboring neurons
                neighbors = self.grid.get_neighbors(neuron.pos, moore=True, radius=2)
                for neighbor in neighbors:
                    if isinstance(neighbor, NeuronAgent) and neighbor != neuron:
                        # Propagate toxicity to neighbor's α-syn
                        for alpha in neighbor.alpha_synucleins:
                            if alpha.state == AlphaSynState.MONOMER:
                                old_state = alpha.state.name
                                alpha.conf_change()  # Promote aggregation
                                if self.logger:
                                    self.logger.log_interaction(
                                        step=self.steps,
                                        src_agent=neuron,
                                        action='propagate_alpha_syn',
                                        tgt_agent=alpha,
                                        tgt_old_state=old_state,
                                        tgt_new_state=alpha.state.name
                                    )
                                break  # One propagation per step is enough
    
    def _process_all_interactions(self):
        """Process all interactions in the correct order."""
        # Order matters! This sequence follows the causal chain:
        
        # 1. Genetic influences (modulate probabilities)
        self._process_gba_alpha_syn_interactions()
        self._process_gba_neuron_interactions()
        
        # 2. α-syn → mitochondria (damage)
        self._process_alpha_syn_mito_interactions()
        
        # 3. Mitochondria → neurons (ATP deficit)
        self._process_mito_neuron_interactions()
        
        # 4. Neurons → α-syn (feedback loop)
        self._process_neuron_alpha_syn_interactions()
        
        # 5. α-syn → microglia (activation)
        self._process_alpha_syn_microglia_interactions()
        
        # 6. Microglia → neurons (inflammation)
        self._process_microglia_neuron_interactions()
        
        # 7. Microglia phagocytosis (clearance)
        self._process_microglia_phagocytosis()

        # 8. Neuron-to-neuron propagation (NEW)
        self._process_neuron_neuron_propagation()
        
        # 9. Astrocyte interactions
        self._process_astrocyte_neuron_interactions()
        self._process_neuron_astrocyte_interactions()
        self._process_microglia_astrocyte_interactions()
        self._process_astrocyte_microglia_interactions()
    
    # ========================================================================
    # Step Method
    # ========================================================================
    
    def step(self):
        """Advance the model by one step."""
        # 1. Process all interactions (causal relations)
        self._process_all_interactions()
        
        # 2. Execute agent steps (active actions)
        all_agents = list(self.agents)
        random.shuffle(all_agents)
        for agent in all_agents:
            agent.step()
        
        # 3. Collect data
        self.datacollector.collect(self)
        
        self.steps += 1
        self.running = self.steps < 1000  # Stop after 1000 steps
    
    def export_logs(self):
        """Export causal logs to files."""
        if self.logger:
            self.logger.export_csv()
            self.logger.export_json()