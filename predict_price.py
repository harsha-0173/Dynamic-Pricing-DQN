import torch
import numpy as np
from models.dqn_model import DQN

state_size = 3
action_size = 3

model = DQN(state_size, action_size)
model.load_state_dict(torch.load("dqn_pricing_model.pth"))
model.eval()

# Example new market condition
state = np.array([60, 40, 50], dtype=np.float32)
state = torch.tensor(state).unsqueeze(0)

q_values = model(state)
action = torch.argmax(q_values).item()

price_map = {0: 20, 1: 50, 2: 80}
print("Recommended Price:", price_map[action])
