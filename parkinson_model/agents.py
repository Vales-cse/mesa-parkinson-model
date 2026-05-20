"""Agent definitions for Parkinson's Disease model."""
from enum import Enum, auto
import mesa


class NeuronState(Enum):
    HEALTHY = auto()
    STRESSED = auto()
    MITO_DYSF = auto()
    APOPTOTIC = auto()


class MitochondrionState(Enum):
    EFFICIENT = auto()
    DYSFUNCTIONAL = auto()
    FRAGMENTED = auto()
    PERMEABLE = auto()


class AlphaSynState(Enum):
    MONOMER = auto()
    OLIGOMER = auto()
    FIBRIL = auto()
    MUTATED = auto()


class MicrogliaState(Enum):
    SURVEILLANT = auto()
    ACTIVATED = auto()
    INFLAMMATORY = auto()
    PHAGOCYTIC = auto()


class AstrocyteState(Enum):
    SUPPORTIVE = auto()
    REACTIVE = auto()
    TOXIC = auto()


class AlphaSynucleinAgent(mesa.Agent):
    """α-synuclein protein agent."""
    
    def __init__(self, model, parent_neuron=None):
        # In Mesa 3.5.1, Agent.__init__ richiede model
        super().__init__(model)
        self.state = AlphaSynState.MONOMER
        self.parent_neuron = parent_neuron
        self.is_mutated = False
    
    def step(self):
        """Execute active actions based on current state."""
        pass
    
    def receive_mutation(self):
        if self.state == AlphaSynState.MONOMER:
            self.state = AlphaSynState.MUTATED
            self.is_mutated = True
    
    def conf_change(self):
        if self.state == AlphaSynState.MONOMER:
            self.state = AlphaSynState.OLIGOMER
        elif self.state == AlphaSynState.MUTATED:
            self.state = AlphaSynState.OLIGOMER
    
    def aggregate(self):
        if self.state == AlphaSynState.OLIGOMER:
            self.state = AlphaSynState.FIBRIL
    
    def propagate(self):
        """Spread pathology to neighboring cells."""
        pass


class MitochondrionAgent(mesa.Agent):
    """Mitochondrion organelle agent."""
    
    def __init__(self, model, parent_neuron=None):
        super().__init__(model)
        self.state = MitochondrionState.EFFICIENT
        self.parent_neuron = parent_neuron
    
    def step(self):
        pass
    
    def receive_damage(self):
        if self.state == MitochondrionState.EFFICIENT:
            self.state = MitochondrionState.DYSFUNCTIONAL
    
    def produce_ATP(self):
        if self.state == MitochondrionState.EFFICIENT:
            pass
        elif self.state == MitochondrionState.DYSFUNCTIONAL:
            self.state = MitochondrionState.FRAGMENTED
    
    def open_pore(self):
        if self.state in [MitochondrionState.DYSFUNCTIONAL, MitochondrionState.FRAGMENTED]:
            self.state = MitochondrionState.PERMEABLE


class NeuronAgent(mesa.Agent):
    """Dopaminergic neuron agent."""
    
    def __init__(self, model):
        super().__init__(model)
        self.state = NeuronState.HEALTHY
        self.mitochondria = []
        self.alpha_synucleins = []
    
    def step(self):
        for m in self.mitochondria:
            m.step()
        for a in self.alpha_synucleins:
            a.step()
    
    def receive_toxic_alpha_syn(self):
        if self.state == NeuronState.HEALTHY:
            self.state = NeuronState.STRESSED
        elif self.state == NeuronState.MITO_DYSF:
            self.state = NeuronState.APOPTOTIC
    
    def sense_ATP_deficit(self):
        if self.state == NeuronState.STRESSED:
            self.state = NeuronState.MITO_DYSF
    
    def apoptosis(self):
        if self.state in [NeuronState.MITO_DYSF, NeuronState.STRESSED]:
            self.state = NeuronState.APOPTOTIC


class MicrogliaAgent(mesa.Agent):
    """Microglia immune cell agent."""
    
    def __init__(self, model):
        super().__init__(model)
        self.state = MicrogliaState.SURVEILLANT
    
    def step(self):
        pass
    
    def bind_alpha_syn(self):
        if self.state == MicrogliaState.SURVEILLANT:
            self.state = MicrogliaState.ACTIVATED
    
    def release_cytokines(self):
        if self.state == MicrogliaState.ACTIVATED:
            self.state = MicrogliaState.INFLAMMATORY
    
    def phagocytose(self):
        if self.state in [MicrogliaState.ACTIVATED, MicrogliaState.INFLAMMATORY]:
            self.state = MicrogliaState.PHAGOCYTIC


class AstrocyteAgent(mesa.Agent):
    """Astrocyte glial cell agent."""
    
    def __init__(self, model):
        super().__init__(model)
        self.state = AstrocyteState.SUPPORTIVE
    
    def step(self):
        pass
    
    def sense_inflammation(self):
        if self.state == AstrocyteState.SUPPORTIVE:
            self.state = AstrocyteState.REACTIVE
    
    def become_reactive(self):
        if self.state == AstrocyteState.SUPPORTIVE:
            self.state = AstrocyteState.REACTIVE
    
    def release_factors(self):
        if self.state == AstrocyteState.REACTIVE:
            self.state = AstrocyteState.TOXIC