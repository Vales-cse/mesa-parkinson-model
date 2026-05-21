"""Agent definitions for Parkinson's Disease model based on formal specification."""
from enum import Enum, auto
import mesa


# ============================================================================
# Enumerations for all agent states
# ============================================================================

class AlphaSynState(Enum):
    """States for α-synuclein agent (Section 3.1)."""
    MONOMER = auto()      # Healthy monomeric state
    OLIGOMER = auto()     # Toxic oligomeric conformation
    FIBRIL = auto()       # Fibrillar aggregated state
    MUTATED = auto()      # Genetically mutated state


class MitochondrionState(Enum):
    """States for mitochondrion agent (Section 3.2)."""
    EFFICIENT = auto()    # Normal functioning
    DYSFUNCTIONAL = auto() # Impaired function
    FRAGMENTED = auto()   # Fragmented morphology
    PERMEABLE = auto()    # Permeabilized membrane


class NeuronState(Enum):
    """States for dopaminergic neuron agent (Section 3.3)."""
    HEALTHY = auto()      # Normal functioning
    STRESSED = auto()     # Under oxidative stress
    MITO_DYSF = auto()    # With dysfunctional mitochondria
    APOPTOTIC = auto()    # Undergoing cell death


class MicrogliaState(Enum):
    """States for microglia agent (Section 3.4)."""
    SURVEILLANT = auto()  # Resting, monitoring state
    ACTIVATED = auto()    # Activated immune response
    INFLAMMATORY = auto() # Chronic pro-inflammatory state
    PHAGOCYTIC = auto()   # Engulfing pathogens/debris


class AstrocyteState(Enum):
    """States for astrocyte agent (Section 3.5)."""
    SUPPORTIVE = auto()   # Normal homeostatic function
    REACTIVE = auto()     # Reactive astrogliosis
    TOXIC = auto()        # Neurotoxic phenotype


class GBAState(Enum):
    """States for genetic risk agent (Section 3.6)."""
    WILDTYPE = auto()     # Normal enzyme function
    MUTATED = auto()      # Pathogenic mutation


# ============================================================================
# α-Synuclein Agent
# ============================================================================

class AlphaSynucleinAgent(mesa.Agent):
    """
    α-synuclein protein agent.
    
    States: MONOMER, OLIGOMER, FIBRIL, MUTATED
    Active actions: confChange, aggregate, propagate
    Reactive actions: receiveMutation, bindMembrane
    """
    
    def __init__(self, model, parent_neuron=None):
        super().__init__(model)
        self.state = AlphaSynState.MONOMER
        self.parent_neuron = parent_neuron
        self.is_mutated = False
    
    def step(self):
        """Execute active actions based on current state."""
        # In future: probabilistic actions based on state and environment
        pass
    
    # Active Actions (L_A)
    
    def conf_change(self):
        """
        Active action: conformational change.
        monomer -> oligomer (low probability for wild-type)
        mutated -> oligomer (higher probability)
        """
        if self.state == AlphaSynState.MONOMER:
            self.state = AlphaSynState.OLIGOMER
            self._log_transition("confChange")
        elif self.state == AlphaSynState.MUTATED:
            self.state = AlphaSynState.OLIGOMER
            self._log_transition("confChange")
    
    def aggregate(self):
        """
        Active action: aggregation into fibrils.
        oligomer -> fibril
        """
        if self.state == AlphaSynState.OLIGOMER:
            self.state = AlphaSynState.FIBRIL
            self._log_transition("aggregate")
    
    def propagate(self):
        """
        Active action: spread pathology to neighboring cells.
        This action affects other agents (mitochondria), not self.
        State remains unchanged.
        """
        if self.state in [AlphaSynState.OLIGOMER, AlphaSynState.FIBRIL]:
            self._log_transition("propagate")
            # Interaction will be handled by the model
            return True
        return False
    
    # Reactive Actions (L_R)
    
    def receive_mutation(self):
        """Reactive action: respond to genetic mutation trigger."""
        if self.state == AlphaSynState.MONOMER:
            self.state = AlphaSynState.MUTATED
            self.is_mutated = True
            self._log_transition("receiveMutation")
    
    def bind_membrane(self):
        """Reactive action: interact with cellular membranes."""
        # No state change, just interaction
        self._log_transition("bindMembrane")
    
    def _log_transition(self, action):
        """Log causal event for graph extraction."""
        if hasattr(self.model, 'causal_log'):
            self.model.causal_log.append({
                'step': self.model.steps if hasattr(self.model, 'steps') else 0,
                'agent_type': 'AlphaSynuclein',
                'agent_id': str(self.unique_id),
                'action': action,
                'old_state': self.state.name if hasattr(self.state, 'name') else str(self.state),
                'new_state': self.state.name if hasattr(self.state, 'name') else str(self.state)
            })


# ============================================================================
# Mitochondrion Agent
# ============================================================================

class MitochondrionAgent(mesa.Agent):
    """
    Mitochondrion organelle agent.
    
    States: EFFICIENT, DYSFUNCTIONAL, FRAGMENTED, PERMEABLE
    Active actions: produceATP, fragment, openPore
    Reactive actions: receiveDamage, receiveStressSignal, respondToMitophagy
    """
    
    def __init__(self, model, parent_neuron=None):
        super().__init__(model)
        self.state = MitochondrionState.EFFICIENT
        self.parent_neuron = parent_neuron
    
    def step(self):
        """Execute active actions based on current state."""
        pass
    
    # Active Actions (L_A)
    
    def produce_ATP(self):
        """
        Active action: generate ATP for cellular energy.
        efficient -> efficient (successful)
        dysfunctional -> fragmented (failed attempt)
        fragmented -> fragmented (reduced ATP)
        """
        old_state = self.state
        if self.state == MitochondrionState.EFFICIENT:
            # Successful ATP production, state unchanged
            pass
        elif self.state == MitochondrionState.DYSFUNCTIONAL:
            self.state = MitochondrionState.FRAGMENTED
        elif self.state == MitochondrionState.FRAGMENTED:
            # Reduced ATP, state unchanged
            pass
        elif self.state == MitochondrionState.PERMEABLE:
            # No effect
            pass
        self._log_transition("produceATP", old_state)
    
    def fragment(self):
        """
        Active action: undergo fission/fragmentation.
        Any state -> fragmented (or remains fragmented)
        """
        old_state = self.state
        if self.state != MitochondrionState.PERMEABLE:
            self.state = MitochondrionState.FRAGMENTED
        self._log_transition("fragment", old_state)
    
    def open_pore(self):
        """
        Active action: open mitochondrial permeability transition pore.
        dysfunctional/fragmented -> permeable
        """
        old_state = self.state
        if self.state in [MitochondrionState.DYSFUNCTIONAL, MitochondrionState.FRAGMENTED]:
            self.state = MitochondrionState.PERMEABLE
        self._log_transition("openPore", old_state)
    
    # Reactive Actions (L_R)
    
    def receive_damage(self):
        """
        Reactive action: respond to α-syn toxicity.
        efficient -> dysfunctional
        """
        old_state = self.state
        if self.state == MitochondrionState.EFFICIENT:
            self.state = MitochondrionState.DYSFUNCTIONAL
        self._log_transition("receiveDamage", old_state)
    
    def receive_stress_signal(self):
        """
        Reactive action: respond to cellular stress.
        efficient -> dysfunctional
        dysfunctional/fragmented -> permeable
        """
        old_state = self.state
        if self.state == MitochondrionState.EFFICIENT:
            self.state = MitochondrionState.DYSFUNCTIONAL
        elif self.state in [MitochondrionState.DYSFUNCTIONAL, MitochondrionState.FRAGMENTED]:
            self.state = MitochondrionState.PERMEABLE
        self._log_transition("receiveStressSignal", old_state)
    
    def respond_to_mitophagy(self):
        """
        Reactive action: respond to quality control signals.
        dysfunctional -> efficient (successful mitophagy)
        fragmented -> dysfunctional (partial recovery)
        permeable -> dysfunctional (rare recovery)
        """
        old_state = self.state
        if self.state == MitochondrionState.DYSFUNCTIONAL:
            self.state = MitochondrionState.EFFICIENT
        elif self.state == MitochondrionState.FRAGMENTED:
            self.state = MitochondrionState.DYSFUNCTIONAL
        elif self.state == MitochondrionState.PERMEABLE:
            self.state = MitochondrionState.DYSFUNCTIONAL
        self._log_transition("respondToMitophagy", old_state)
    
    def _log_transition(self, action, old_state):
        """Log causal event for graph extraction."""
        if hasattr(self.model, 'causal_log'):
            self.model.causal_log.append({
                'step': self.model.steps if hasattr(self.model, 'steps') else 0,
                'agent_type': 'Mitochondrion',
                'agent_id': str(self.unique_id),
                'action': action,
                'old_state': old_state.name if hasattr(old_state, 'name') else str(old_state),
                'new_state': self.state.name if hasattr(self.state, 'name') else str(self.state)
            })


# ============================================================================
# Neuron Agent
# ============================================================================

class NeuronAgent(mesa.Agent):
    """
    Dopaminergic neuron agent.
    
    States: HEALTHY, STRESSED, MITO_DYSF, APOPTOTIC
    Active actions: produceNeurotransmitter, requestEnergy, apoptosis
    Reactive actions: receiveToxicαSyn, senseATPDeficit, receiveStress
    """
    
    def __init__(self, model):
        super().__init__(model)
        self.state = NeuronState.HEALTHY
        self.mitochondria = []
        self.alpha_synucleins = []
    
    def step(self):
        """Execute active actions and manage contained agents."""
        # Step all contained agents
        for m in self.mitochondria:
            m.step()
        for a in self.alpha_synucleins:
            a.step()
    
    # Active Actions (L_A)
    
    def produce_neurotransmitter(self):
        """
        Active action: generate dopamine.
        healthy -> healthy
        stressed -> stressed (reduced production)
        mitoDysf -> mitoDysf (severely reduced)
        """
        self._log_transition("produceNeurotransmitter")
    
    def request_energy(self):
        """
        Active action: demand ATP from mitochondria.
        No state change, triggers interaction with mitochondria.
        """
        self._log_transition("requestEnergy")
        # Interaction will be handled by the model
        return True
    
    def apoptosis(self):
        """
        Active action: initiate programmed cell death.
        stressed/mitoDysf -> apoptotic
        """
        old_state = self.state
        if self.state in [NeuronState.STRESSED, NeuronState.MITO_DYSF]:
            self.state = NeuronState.APOPTOTIC
        self._log_transition("apoptosis", old_state)
    
    # Reactive Actions (L_R)
    
    def receive_toxic_alpha_syn(self):
        """
        Reactive action: respond to α-syn oligomers/fibrils.
        healthy -> stressed
        mitoDysf -> apoptotic
        """
        old_state = self.state
        if self.state == NeuronState.HEALTHY:
            self.state = NeuronState.STRESSED
        elif self.state == NeuronState.MITO_DYSF:
            self.state = NeuronState.APOPTOTIC
        self._log_transition("receiveToxicαSyn", old_state)
    
    def sense_ATP_deficit(self):
        """
        Reactive action: detect energy shortage.
        stressed -> mitoDysf
        """
        old_state = self.state
        if self.state == NeuronState.STRESSED:
            self.state = NeuronState.MITO_DYSF
        self._log_transition("senseATPDeficit", old_state)
    
    def receive_stress(self):
        """
        Reactive action: respond to oxidative stress.
        healthy -> stressed
        stressed -> mitoDysf
        mitoDysf -> apoptotic
        """
        old_state = self.state
        if self.state == NeuronState.HEALTHY:
            self.state = NeuronState.STRESSED
        elif self.state == NeuronState.STRESSED:
            self.state = NeuronState.MITO_DYSF
        elif self.state == NeuronState.MITO_DYSF:
            self.state = NeuronState.APOPTOTIC
        self._log_transition("receiveStress", old_state)
    
    def _log_transition(self, action, old_state=None):
        """Log causal event for graph extraction."""
        if hasattr(self.model, 'causal_log'):
            self.model.causal_log.append({
                'step': self.model.steps if hasattr(self.model, 'steps') else 0,
                'agent_type': 'Neuron',
                'agent_id': str(self.unique_id),
                'action': action,
                'old_state': old_state.name if old_state and hasattr(old_state, 'name') else self.state.name,
                'new_state': self.state.name if hasattr(self.state, 'name') else str(self.state)
            })


# ============================================================================
# Microglia Agent
# ============================================================================

class MicrogliaAgent(mesa.Agent):
    """
    Microglia immune cell agent.
    
    States: SURVEILLANT, ACTIVATED, INFLAMMATORY, PHAGOCYTIC
    Active actions: releaseCytokines, phagocytose, migrate
    Reactive actions: senseDamage, bindαSyn, receiveCytokines
    """
    
    def __init__(self, model):
        super().__init__(model)
        self.state = MicrogliaState.SURVEILLANT
    
    def step(self):
        """Execute active actions."""
        pass
    
    # Active Actions (L_A)
    
    def release_cytokines(self):
        """
        Active action: secrete inflammatory mediators.
        activated -> inflammatory
        inflammatory -> inflammatory (chronic)
        """
        old_state = self.state
        if self.state == MicrogliaState.ACTIVATED:
            self.state = MicrogliaState.INFLAMMATORY
        self._log_transition("releaseCytokines", old_state)
    
    def phagocytose(self):
        """
        Active action: engulf α-syn aggregates or debris.
        activated/inflammatory -> phagocytic
        phagocytic -> phagocytic
        """
        old_state = self.state
        if self.state in [MicrogliaState.ACTIVATED, MicrogliaState.INFLAMMATORY]:
            self.state = MicrogliaState.PHAGOCYTIC
        self._log_transition("phagocytose", old_state)
    
    def migrate(self):
        """
        Active action: move toward damage signals.
        No state change (movement handled by grid).
        """
        self._log_transition("migrate")
    
    # Reactive Actions (L_R)
    
    def sense_damage(self):
        """
        Reactive action: detect neuronal stress.
        surveillant -> activated
        activated -> activated (remains)
        """
        old_state = self.state
        if self.state == MicrogliaState.SURVEILLANT:
            self.state = MicrogliaState.ACTIVATED
        self._log_transition("senseDamage", old_state)
    
    def bind_alpha_syn(self):
        """
        Reactive action: recognize α-syn aggregates.
        surveillant -> activated
        activated -> phagocytic
        inflammatory -> phagocytic
        """
        old_state = self.state
        if self.state == MicrogliaState.SURVEILLANT:
            self.state = MicrogliaState.ACTIVATED
        elif self.state == MicrogliaState.ACTIVATED:
            self.state = MicrogliaState.PHAGOCYTIC
        elif self.state == MicrogliaState.INFLAMMATORY:
            self.state = MicrogliaState.PHAGOCYTIC
        self._log_transition("bindαSyn", old_state)
    
    def receive_cytokines(self):
        """
        Reactive action: respond to other immune signals.
        activated -> inflammatory
        phagocytic -> inflammatory
        """
        old_state = self.state
        if self.state == MicrogliaState.ACTIVATED:
            self.state = MicrogliaState.INFLAMMATORY
        elif self.state == MicrogliaState.PHAGOCYTIC:
            self.state = MicrogliaState.INFLAMMATORY
        self._log_transition("receiveCytokines", old_state)
    
    def _log_transition(self, action, old_state=None):
        """Log causal event for graph extraction."""
        if hasattr(self.model, 'causal_log'):
            self.model.causal_log.append({
                'step': self.model.steps if hasattr(self.model, 'steps') else 0,
                'agent_type': 'Microglia',
                'agent_id': str(self.unique_id),
                'action': action,
                'old_state': old_state.name if old_state and hasattr(old_state, 'name') else self.state.name,
                'new_state': self.state.name if hasattr(self.state, 'name') else str(self.state)
            })


# ============================================================================
# Astrocyte Agent
# ============================================================================

class AstrocyteAgent(mesa.Agent):
    """
    Astrocyte glial cell agent.
    
    States: SUPPORTIVE, REACTIVE, TOXIC
    Active actions: provideSupport, releaseFactors, becomeReactive
    Reactive actions: senseInflammation, receiveDamage
    """
    
    def __init__(self, model):
        super().__init__(model)
        self.state = AstrocyteState.SUPPORTIVE
    
    def step(self):
        """Execute active actions."""
        pass
    
    # Active Actions (L_A)
    
    def provide_support(self):
        """
        Active action: supply nutrients to neurons.
        supportive -> supportive
        """
        self._log_transition("provideSupport")
    
    def release_factors(self):
        """
        Active action: release gliotransmitters.
        reactive -> toxic (if factors are inflammatory)
        """
        old_state = self.state
        if self.state == AstrocyteState.REACTIVE:
            self.state = AstrocyteState.TOXIC
        self._log_transition("releaseFactors", old_state)
    
    def become_reactive(self):
        """
        Active action: transform to reactive state.
        supportive -> reactive
        """
        old_state = self.state
        if self.state == AstrocyteState.SUPPORTIVE:
            self.state = AstrocyteState.REACTIVE
        self._log_transition("becomeReactive", old_state)
    
    # Reactive Actions (L_R)
    
    def sense_inflammation(self):
        """
        Reactive action: detect inflammatory signals.
        supportive -> reactive
        reactive -> toxic
        """
        old_state = self.state
        if self.state == AstrocyteState.SUPPORTIVE:
            self.state = AstrocyteState.REACTIVE
        elif self.state == AstrocyteState.REACTIVE:
            self.state = AstrocyteState.TOXIC
        self._log_transition("senseInflammation", old_state)
    
    def receive_damage(self):
        """
        Reactive action: respond to neuronal stress.
        supportive -> reactive
        reactive -> toxic
        """
        old_state = self.state
        if self.state == AstrocyteState.SUPPORTIVE:
            self.state = AstrocyteState.REACTIVE
        elif self.state == AstrocyteState.REACTIVE:
            self.state = AstrocyteState.TOXIC
        self._log_transition("receiveDamage", old_state)
    
    def _log_transition(self, action, old_state=None):
        """Log causal event for graph extraction."""
        if hasattr(self.model, 'causal_log'):
            self.model.causal_log.append({
                'step': self.model.steps if hasattr(self.model, 'steps') else 0,
                'agent_type': 'Astrocyte',
                'agent_id': str(self.unique_id),
                'action': action,
                'old_state': old_state.name if old_state and hasattr(old_state, 'name') else self.state.name,
                'new_state': self.state.name if hasattr(self.state, 'name') else str(self.state)
            })


# ============================================================================
# Genetic Risk Agent - GBA
# ============================================================================

class GBAAgent:
    """
    Genetic risk factor agent (GBA).
    Note: This is not a Mesa agent (no step/movement), just a parameter holder
    that modulates transition probabilities in the model (computational trick!).
    
    States: WILDTYPE, MUTATED
    Active actions: impairLysosome, affectSynapticVesicles
    Reactive actions: respondToMutation
    """
    
    def __init__(self, model, initial_state=GBAState.WILDTYPE):
        self.model = model
        self.state = initial_state
        self.is_mutated = (initial_state == GBAState.MUTATED)
    
    # Active Actions (L_A)
    
    def impair_lysosome(self):
        """
        Active action: disrupt lysosomal function.
        This increases probability of α-syn aggregation.
        """
        if self.state == GBAState.MUTATED:
            return True  # Signal to increase α-syn aggregation probability
        return False
    
    def affect_synaptic_vesicles(self):
        """
        Active action: alter synaptic vesicle trafficking.
        This directly stresses neurons.
        """
        if self.state == GBAState.MUTATED:
            return True  # Signal to stress neurons
        return False
    
    # Reactive Actions (L_R)
    
    def respond_to_mutation(self):
        """
        Reactive action: trigger pathological cascade.
        wildtype -> mutated
        """
        if self.state == GBAState.WILDTYPE:
            self.state = GBAState.MUTATED
            self.is_mutated = True
            return True
        return False