# test_import.py
import sys
print("Python path:", sys.path)

try:
    from parkinson_model import ParkinsonModel
    print("ParkinsonModel importato con successo!")
except ImportError as e:
    print(f"Errore model: {e}")
    
try:
    from parkinson_model.agents import NeuronAgent, MicrogliaAgent, AstrocyteAgent
    print("Agents importati con successo!")
except ImportError as e:
    print(f"Errore agent: {e}")