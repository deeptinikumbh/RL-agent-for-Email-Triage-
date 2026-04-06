import random
from collections import defaultdict
from my_env import EmailTriageEnv, EmailAction


class LearningAgent:
    def __init__(self):
        # Q-values: (keyword, action_tuple) → score
        self.q_table = defaultdict(float)
        self.counts = defaultdict(int)

        self.labels = ["SPAM", "URGENT", "NORMAL", "IMPORTANT"]
        self.priorities = [1, 2, 3, 4, 5]
        self.actions = ["reply", "ignore", "escalate"]

        self.epsilon = 0.2  # exploration

    def extract_key(self, email):
        """Simple feature extraction"""
        email = email.lower()

        if "urgent" in email:
            return "urgent"
        elif "free" in email:
            return "spam"
        elif "deadline" in email:
            return "important"
        else:
            return "normal"

    def get_all_actions(self):
        """Generate all possible actions"""
        return [
            (l, p, a)
            for l in self.labels
            for p in self.priorities
            for a in self.actions
        ]

    def choose_action(self, email):
        key = self.extract_key(email)

        # Exploration
        if random.random() < self.epsilon:
            return random.choice(self.get_all_actions())

        # Exploitation
        best_action = None
        best_score = -1

        for action in self.get_all_actions():
            score = self.q_table[(key, action)]
            if score > best_score:
                best_score = score
                best_action = action

        return best_action or random.choice(self.get_all_actions())

    def update(self, email, action, reward):
        key = self.extract_key(email)
        pair = (key, action)

        self.counts[pair] += 1
        n = self.counts[pair]

        # Incremental update (average reward)
        self.q_table[pair] += (reward - self.q_table[pair]) / n


def train_agent(episodes=50):
    agent = LearningAgent()

    with EmailTriageEnv(base_url="http://localhost:8000").sync() as client:
        for ep in range(episodes):
            result = client.reset()
            email = result.observation.email_text

            label, priority, action_type = agent.choose_action(email)

            result = client.step(
                EmailAction(
                    label=label,
                    priority=priority,
                    action_type=action_type
                )
            )

            reward = result.reward

            agent.update(email, (label, priority, action_type), reward)

            print(f"Episode {ep+1}")
            print("Email:", email)
            print("Action:", label, priority, action_type)
            print("Reward:", reward)
            print("-" * 40)

    return agent


def evaluate_agent(agent, episodes=20):
    total = 0

    with EmailTriageEnv(base_url="http://localhost:8000").sync() as client:
        for _ in range(episodes):
            result = client.reset()
            email = result.observation.email_text

            label, priority, action_type = agent.choose_action(email)

            result = client.step(
                EmailAction(
                    label=label,
                    priority=priority,
                    action_type=action_type
                )
            )

            total += result.reward

    print("\n📊 Average Reward:", total / episodes)


if __name__ == "__main__":
    print("🚀 Training agent...\n")
    trained_agent = train_agent(episodes=50)

    print("\n🎯 Evaluating agent...\n")
    evaluate_agent(trained_agent)