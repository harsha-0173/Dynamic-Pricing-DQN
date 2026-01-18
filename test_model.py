import torch
from models.dqn_model import DQN

model = DQN(state_size=3, action_size=3)
sample_state = torch.tensor([[50.0, 70.0, 40.0]])

output = model(sample_state)
print("Q-values:", output)
