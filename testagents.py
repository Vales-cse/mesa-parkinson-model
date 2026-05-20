from parkinson_model.agents import NeuronAgent, AlphaSynucleinAgent, MitochondrionAgent, mesa

# Test della creazione dell'agente
class DummyModel(mesa.Model):
    def __init__(self):
        super().__init__()
        # In Mesa 3.x, il modello tiene traccia degli agenti automaticamente
        pass

model = DummyModel()

# Ora gli agenti accettano solo model (e opzionalmente parent_neuron)
neuron = NeuronAgent(model)
print(f"NeuronAgent creato, stato: {neuron.state}")

alpha = AlphaSynucleinAgent(model, parent_neuron=neuron)
print(f"AlphaSynucleinAgent creato, stato: {alpha.state}, parent_neuron: {alpha.parent_neuron}")

mito = MitochondrionAgent(model, parent_neuron=neuron)
print(f"MitochondrionAgent creato, stato: {mito.state}, parent_neuron: {mito.parent_neuron}")

print("\nTutti gli agenti funzionano correttamente!")