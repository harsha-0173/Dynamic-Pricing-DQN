from env.pricing_env import PricingEnv

env = PricingEnv()
state, _ = env.reset()

for _ in range(5):
    action = env.action_space.sample()
    next_state, reward, done, _, _ = env.step(action)
    print("State:", next_state, "Reward:", reward)

    if done:
        break