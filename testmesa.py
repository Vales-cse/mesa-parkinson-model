import mesa

print(f"Mesa version: {mesa.__version__}")

# Test minimale
class TestAgent(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        self.state = "healthy"
    
    def step(self):
        pass

class TestModel(mesa.Model):
    def __init__(self):
        super().__init__()
        self.agent = TestAgent(self)
        self.running = True
    
    def step(self):
        self.agent.step()
        self.running = False

model = TestModel()
model.step()
print("Mesa funziona correttamente!")
