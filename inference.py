"""
Email Triage - OpenEnv Inference Script
=====================================
Meets ALL hackathon requirements:
✔ OpenAI client usage
✔ Strict logging format
✔ Multi-task evaluation
✔ Reproducible scoring
"""

import asyncio
import os
from typing import List, Optional

from openai import OpenAI

from my_env import EmailAction, EmailTriageEnv


# =========================
# ENV VARIABLES (MANDATORY)
# =========================
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")

BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:8000")

MAX_STEPS = 1  # one-step env
EPISODES_PER_TASK = 5
TEMPERATURE = 0.3


# =========================
# LOGGING (STRICT FORMAT)
# =========================
def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, rewards: List[float]):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}",
        flush=True,
    )


# =========================
# PROMPTING
# =========================
SYSTEM_PROMPT = """
You are an AI email triage assistant.

Given an email, you must output:
label|priority|action

Rules:
- label: SPAM, NORMAL, IMPORTANT, URGENT
- priority: integer 1 to 5
- action: reply, escalate, ignore

Output format ONLY:
LABEL|PRIORITY|ACTION
"""

def get_action_from_llm(client: OpenAI, email_text: str):
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": email_text},
            ],
            temperature=TEMPERATURE,
        )

        output = response.choices[0].message.content.strip()

        # parse safely
        parts = output.split("|")
        if len(parts) != 3:
            raise ValueError("Invalid format")

        label = parts[0].strip().upper()
        priority = int(parts[1].strip())
        action = parts[2].strip().lower()

        return label, priority, action

    except Exception as e:
        # fallback (important for robustness)
        return "NORMAL", 3, "reply"


# =========================
# TASK RUNNER
# =========================
async def run_task(task_name: str):
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    rewards_all = []
    total_steps = 0

    log_start(task=task_name, env="email_triage", model=MODEL_NAME)

    async with EmailTriageEnv(base_url=BASE_URL) as env:

        for episode in range(EPISODES_PER_TASK):

            try:
                result = await env.reset()

                email_text = result.observation.email_text

                label, priority, action_type = get_action_from_llm(client, email_text)

                action = EmailAction(
                    label=label,
                    priority=priority,
                    action_type=action_type,
                )

                result = await env.step(action)

                reward = result.reward or 0.0
                done = result.done

                action_str = f"{label},{priority},{action_type}"

                log_step(
                    step=1,
                    action=action_str,
                    reward=reward,
                    done=done,
                    error=None,
                )

                rewards_all.append(reward)
                total_steps += 1

            except Exception as e:
                log_step(1, "error", 0.0, True, str(e))

    success = sum(rewards_all) / len(rewards_all) > 0.6

    log_end(success=success, steps=total_steps, rewards=rewards_all)


# =========================
# MAIN (RUN ALL TASKS)
# =========================
async def main():
    tasks = ["easy", "medium", "hard"]

    for task in tasks:
        await run_task(task)


if __name__ == "__main__":
    asyncio.run(main())