"""
Test suite for all agents in the Parkinson's Disease Multi-Agent Model.
Tests agent creation, initial states, and basic action execution.
"""
from parkinson_model.agents import (
    NeuronAgent,
    AlphaSynucleinAgent,
    MitochondrionAgent,
    MicrogliaAgent,
    AstrocyteAgent,
    GBAAgent,
    AlphaSynState,
    MitochondrionState,
    NeuronState,
    MicrogliaState,
    AstrocyteState,
    GBAState,
    mesa
)


# ============================================================================
# Dummy Model for testing (Mesa-compatible)
# ============================================================================

class DummyModel(mesa.Model):
    """Minimal model for testing agents."""
    
    def __init__(self):
        super().__init__()
        self.causal_log = []  # For testing causal logging
        self.steps = 0


# ============================================================================
# Test functions
# ============================================================================

def test_neuron_agent():
    """Test NeuronAgent creation and actions."""
    print("\n" + "="*50)
    print("Testing NeuronAgent")
    print("="*50)
    
    model = DummyModel()
    neuron = NeuronAgent(model)
    
    # Test initial state
    assert neuron.state == NeuronState.HEALTHY
    print(f"NeuronAgent created, initial state: {neuron.state}")
    
    # Test receive_toxic_alpha_syn
    neuron.receive_toxic_alpha_syn()
    assert neuron.state == NeuronState.STRESSED
    print(f"receive_toxic_alpha_syn() → state: {neuron.state}")
    
    # Test sense_ATP_deficit
    neuron.sense_ATP_deficit()
    assert neuron.state == NeuronState.MITO_DYSF
    print(f"sense_ATP_deficit() → state: {neuron.state}")
    
    # Test apoptosis
    neuron.apoptosis()
    assert neuron.state == NeuronState.APOPTOTIC
    print(f"apoptosis() → state: {neuron.state}")
    
    # Test receive_stress from apoptotic state (should remain apoptotic)
    neuron.receive_stress()
    assert neuron.state == NeuronState.APOPTOTIC
    print(f"receive_stress() on APOPTOTIC → no state changed: {neuron.state}")
    
    print("NeuronAgent: all test passed!")


def test_alpha_synuclein_agent():
    """Test AlphaSynucleinAgent creation and actions."""
    print("\n" + "="*50)
    print("Testing AlphaSynucleinAgent")
    print("="*50)
    
    model = DummyModel()
    neuron = NeuronAgent(model)
    alpha = AlphaSynucleinAgent(model, parent_neuron=neuron)
    
    # Test initial state
    assert alpha.state == AlphaSynState.MONOMER
    print(f"AlphaSynucleinAgent created, initial state: {alpha.state}")
    
    # Test receive_mutation
    alpha.receive_mutation()
    assert alpha.state == AlphaSynState.MUTATED
    assert alpha.is_mutated == True
    print(f"receive_mutation() → state: {alpha.state}")
    
    # Test conf_change from mutated
    alpha.conf_change()
    assert alpha.state == AlphaSynState.OLIGOMER
    print(f"conf_change() from MUTATED → state: {alpha.state}")
    
    # Test aggregate
    alpha.aggregate()
    assert alpha.state == AlphaSynState.FIBRIL
    print(f"aggregate() → state: {alpha.state}")
    
    # Test propagate (should return True for oligomer/fibril)
    result = alpha.propagate()
    assert result == True
    print(f"propagate() → return {result}")
    
    # Test bind_membrane (no state change)
    alpha.state = AlphaSynState.MONOMER
    alpha.bind_membrane()
    assert alpha.state == AlphaSynState.MONOMER
    print(f"bind_membrane() → no state change: {alpha.state}")
    
    print("AlphaSynucleinAgent: all test passed!")


def test_mitochondrion_agent():
    """Test MitochondrionAgent creation and actions."""
    print("\n" + "="*50)
    print("Testing MitochondrionAgent")
    print("="*50)
    
    model = DummyModel()
    neuron = NeuronAgent(model)
    mito = MitochondrionAgent(model, parent_neuron=neuron)
    
    # Test initial state
    assert mito.state == MitochondrionState.EFFICIENT
    print(f"MitochondrionAgent created, initial state: {mito.state}")
    
    # Test receive_damage
    mito.receive_damage()
    assert mito.state == MitochondrionState.DYSFUNCTIONAL
    print(f"receive_damage() → state: {mito.state}")
    
    # Test produce_ATP from dysfunctional (should become fragmented)
    mito.produce_ATP()
    assert mito.state == MitochondrionState.FRAGMENTED
    print(f"produce_ATP() from DYSFUNCTIONAL → state: {mito.state}")
    
    # Test open_pore
    mito.open_pore()
    assert mito.state == MitochondrionState.PERMEABLE
    print(f"open_pore() → state: {mito.state}")
    
    # Test respond_to_mitophagy from permeable
    mito.respond_to_mitophagy()
    assert mito.state == MitochondrionState.DYSFUNCTIONAL
    print(f"respond_to_mitophagy() from PERMEABLE → state: {mito.state}")
    
    # Test produce_ATP from efficient (successful, no change)
    mito.state = MitochondrionState.EFFICIENT
    mito.produce_ATP()
    assert mito.state == MitochondrionState.EFFICIENT
    print(f"produce_ATP() from EFFICIENT → no state change: {mito.state}")
    
    print("MitochondrionAgent: all test passed!")


def test_microglia_agent():
    """Test MicrogliaAgent creation and actions."""
    print("\n" + "="*50)
    print("Testing MicrogliaAgent")
    print("="*50)
    
    model = DummyModel()
    microglia = MicrogliaAgent(model)
    
    # Test initial state
    assert microglia.state == MicrogliaState.SURVEILLANT
    print(f"MicrogliaAgent created, initial state: {microglia.state}")
    
    # Test sense_damage
    microglia.sense_damage()
    assert microglia.state == MicrogliaState.ACTIVATED
    print(f"sense_damage() → state: {microglia.state}")
    
    # Test release_cytokines
    microglia.release_cytokines()
    assert microglia.state == MicrogliaState.INFLAMMATORY
    print(f"release_cytokines() → state: {microglia.state}")
    
    # Test bind_alpha_syn from inflammatory
    microglia.bind_alpha_syn()
    assert microglia.state == MicrogliaState.PHAGOCYTIC
    print(f"bind_alpha_syn() from INFLAMMATORY → state: {microglia.state}")
    
    # Test receive_cytokines
    microglia.state = MicrogliaState.ACTIVATED
    microglia.receive_cytokines()
    assert microglia.state == MicrogliaState.INFLAMMATORY
    print(f"receive_cytokines() → state: {microglia.state}")
    
    # Test migrate (no state change)
    microglia.migrate()
    assert microglia.state == MicrogliaState.INFLAMMATORY
    print(f"migrate() → no state change: {microglia.state}")
    
    print("MicrogliaAgent: all test passef!")


def test_astrocyte_agent():
    """Test AstrocyteAgent creation and actions."""
    print("\n" + "="*50)
    print("Testing AstrocyteAgent")
    print("="*50)
    
    model = DummyModel()
    astrocyte = AstrocyteAgent(model)
    
    # Test initial state
    assert astrocyte.state == AstrocyteState.SUPPORTIVE
    print(f"AstrocyteAgent created, initial state: {astrocyte.state}")
    
    # Test sense_inflammation
    astrocyte.sense_inflammation()
    assert astrocyte.state == AstrocyteState.REACTIVE
    print(f"sense_inflammation() → state: {astrocyte.state}")
    
    # Test release_factors
    astrocyte.release_factors()
    assert astrocyte.state == AstrocyteState.TOXIC
    print(f"release_factors() → state: {astrocyte.state}")
    
    # Test become_reactive (should not change from toxic)
    astrocyte.state = AstrocyteState.SUPPORTIVE
    astrocyte.become_reactive()
    assert astrocyte.state == AstrocyteState.REACTIVE
    print(f"become_reactive() → state: {astrocyte.state}")
    
    # Test receive_damage
    astrocyte.state = AstrocyteState.SUPPORTIVE
    astrocyte.receive_damage()
    assert astrocyte.state == AstrocyteState.REACTIVE
    print(f"receive_damage() → state: {astrocyte.state}")
    
    # Test provide_support (no state change)
    astrocyte.provide_support()
    assert astrocyte.state == AstrocyteState.REACTIVE
    print(f"provide_support() → no state change: {astrocyte.state}")
    
    print("AstrocyteAgent: all test passed!")


def test_gba_agent():
    """Test GBAAgent creation and actions."""
    print("\n" + "="*50)
    print("Testing GBAAgent")
    print("="*50)
    
    model = DummyModel()
    
    # Test initial state wildtype
    gba = GBAAgent(model, GBAState.WILDTYPE)
    assert gba.state == GBAState.WILDTYPE
    assert gba.is_mutated == False
    print(f"GBAAgent created with state: {gba.state}")
    
    # Test impair_lysosome from wildtype (returns False)
    result = gba.impair_lysosome()
    assert result == False
    print(f"impair_lysosome() from WILDTYPE → return {result}")
    
    # Test respond_to_mutation
    result = gba.respond_to_mutation()
    assert result == True
    assert gba.state == GBAState.MUTATED
    assert gba.is_mutated == True
    print(f"respond_to_mutation() → state: {gba.state}")
    
    # Test impair_lysosome from mutated (returns True)
    result = gba.impair_lysosome()
    assert result == True
    print(f"impair_lysosome() from MUTATED → return {result}")
    
    # Test affect_synaptic_vesicles
    result = gba.affect_synaptic_vesicles()
    assert result == True
    print(f"affect_synaptic_vesicles() → return {result}")
    
    print("GBAAgent: all ok!")


def test_causal_logging():
    """Test that actions are properly logged to causal_log."""
    print("\n" + "="*50)
    print("Testing Causal Logging")
    print("="*50)
    
    model = DummyModel()
    neuron = NeuronAgent(model)
    alpha = AlphaSynucleinAgent(model, parent_neuron=neuron)
    
    # Clear initial log
    model.causal_log = []
    
    # Perform some actions
    alpha.receive_mutation()
    alpha.conf_change()
    alpha.aggregate()
    neuron.receive_toxic_alpha_syn()
    
    # Check log entries
    assert len(model.causal_log) >= 4
    print(f"{len(model.causal_log)} events saved on casual log")
    
    # Check log structure
    for event in model.causal_log:
        assert 'step' in event
        assert 'agent_type' in event
        assert 'action' in event
        assert 'old_state' in event
        assert 'new_state' in event
    print("Correct structure for log")
    
    print("Causal Logging: all test passed, well done!")


# ============================================================================
# Main test runner
# ============================================================================

def run_all_tests():
    """Run all agent tests."""
    print("\n" + "="*60)
    print("PARKINSON'S DISEASE MAS - AGENT TESTS")
    print("="*60)
    
    tests = [
        test_neuron_agent,
        test_alpha_synuclein_agent,
        test_mitochondrion_agent,
        test_microglia_agent,
        test_astrocyte_agent,
        test_gba_agent,
        test_causal_logging,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"{test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"{test.__name__} ERROR: {e}")
            failed += 1
    
    print("\n" + "="*60)
    print(f"RESULTS: {passed} test passed, {failed} test failed")
    print("="*60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)