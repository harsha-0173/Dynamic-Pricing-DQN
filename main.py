from env.pricing_env import PricingEnv
from models.dqn_agent import DQNAgent
import matplotlib.pyplot as plt
import torch



env = PricingEnv()
state_size = 3
action_size = 3

agent = DQNAgent(state_size, action_size)
episodes = 50
revenues = []

for e in range(episodes):
    state, _ = env.reset()
    total_reward = 0

    for _ in range(200):
        action = agent.act(state)
        next_state, reward, done, _, _ = env.step(action)

        agent.remember(state, action, reward, next_state, done)
        agent.replay()

        state = next_state
        total_reward += reward

        if done:
            break

    revenues.append(total_reward)
    print(f"Episode {e+1}/{episodes} | Revenue: {total_reward:.2f}")

# Plot learning curve
plt.plot(revenues)
plt.xlabel("Episodes")
plt.ylabel("Total Profit")
plt.title("DQN Learning Curve - Profit Optimization")
plt.show()

torch.save(agent.model.state_dict(), "dqn_pricing_model.pth")
print("Model saved as dqn_pricing_model.pth")

