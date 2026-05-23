"""
Causal Logger for recording agent interactions and state transitions.
"""
import csv
import json
from datetime import datetime
from pathlib import Path


class CausalLogger:
    """
    Logger that records all causal events during simulation.
    
    As a reminder, each event is a tuple:
    (step, src_id, src_type, src_state, action, tgt_id, tgt_type, tgt_old, tgt_new)
    """
    
    def __init__(self, log_dir="data/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.simulation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def log_transition(self, step, agent_type, agent_id, action, old_state, new_state):
        """
        Log a state transition (self-transition or internal change).
        """
        event = {
            'step': step,
            'src_id': agent_id,
            'src_type': agent_type,
            'src_state': old_state,
            'action': action,
            'tgt_id': agent_id,
            'tgt_type': agent_type,
            'tgt_old': old_state,
            'tgt_new': new_state,
            'timestamp': datetime.now().isoformat()
        }
        self.events.append(event)
    
    def log_interaction(self, step, src_agent, action, tgt_agent, tgt_old_state, tgt_new_state):
        """
        Log an interaction between two different agents.
        """
        event = {
            'step': step,
            'src_id': str(src_agent.unique_id),
            'src_type': src_agent.__class__.__name__,
            'src_state': src_agent.state.name if hasattr(src_agent.state, 'name') else str(src_agent.state),
            'action': action,
            'tgt_id': str(tgt_agent.unique_id),
            'tgt_type': tgt_agent.__class__.__name__,
            'tgt_old': tgt_old_state,
            'tgt_new': tgt_new_state,
            'timestamp': datetime.now().isoformat()
        }
        self.events.append(event)
    
    def log_external_stimulus(self, step, target_agent, action):
        """
        Log an external stimulus (Track B).
        """
        event = {
            'step': step,
            'src_id': 'EXTERNAL',
            'src_type': 'Stimulus',
            'src_state': 'N/A',
            'action': action,
            'tgt_id': str(target_agent.unique_id),
            'tgt_type': target_agent.__class__.__name__,
            'tgt_old': target_agent.state.name if hasattr(target_agent.state, 'name') else str(target_agent.state),
            'tgt_new': 'stimulus_applied',
            'timestamp': datetime.now().isoformat()
        }
        self.events.append(event)
    
    def export_csv(self, filename=None):
        """Export events to CSV file."""
        if filename is None:
            filename = self.log_dir / f"causal_events_{self.simulation_id}.csv"
        
        if not self.events:
            print("No events to export.")
            return None
        
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.events[0].keys())
            writer.writeheader()
            writer.writerows(self.events)
        
        print(f"Exported {len(self.events)} events to {filename}")
        return filename
    
    def export_json(self, filename=None):
        """Export events to JSON file."""
        if filename is None:
            filename = self.log_dir / f"causal_events_{self.simulation_id}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.events, f, indent=2)
        
        print(f"Exported {len(self.events)} events to {filename}")
        return filename
    
    def clear(self):
        """Clear all events."""
        self.events = []
    
    def get_events_by_step(self, step):
        """Get all events at a specific step."""
        return [e for e in self.events if e['step'] == step]
    
    def get_events_by_agent(self, agent_id):
        """Get all events involving a specific agent."""
        return [e for e in self.events if e['src_id'] == agent_id or e['tgt_id'] == agent_id]