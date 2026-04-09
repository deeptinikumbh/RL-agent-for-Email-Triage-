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
from typing import List

from openai import OpenAI
from my_env.client import EmailTriageEnv, EmailAction

# =========================
# 🔑 ENV VARIABLES
# =========================
API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")
BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

# ✅ SAFE CLIENT INIT
client = None
if API_KEY:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
else:
    print("[INFO] No API key found → using rule-based fallback", flush=True)

TASKS = ["easy", "medium", "hard"]

SYSTEM_PROMPT = """
You are an email triage assistant.

Output STRICT format:
LABEL|PRIORITY|ACTION

Rules:
SPAM → 1 → ignore
URGENT → 5 → escalate
IMPORTANT → 4 → reply
NORMAL → 3 → reply

Only output ONE action.
"""

# =========================
# 📝 LOGGING
# =========================
def log_start(task):
    print(f"[START] task={task} env=email_triage model={MODEL}", flush=True)


def log_step(step, action, reward, done):
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error=null",
        flush=True,
    )


def log_end(success, steps, rewards):
    r = ",".join(f"{x:.2f}" for x in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} rewards={r}", flush=True)


# =========================
# 🤖 LLM ACTION
# =========================
def get_llm_action(email):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": email},
            ],
        )

        text = response.choices[0].message.content.strip()
        label, priority, action = text.split("|")

        return label.strip(), int(priority), action.strip()

    except Exception as e:
        print(f"[DEBUG] LLM failed: {e}", flush=True)
        return "NORMAL", 3, "reply"


# =========================
# 🧠 FALLBACK (NO API KEY)
# =========================
def rule_based_action(email):
    text = email.lower()

    if "urgent" in text or "server" in text:
        return "URGENT", 5, "escalate"
    elif "free" in text or "win" in text:
        return "SPAM", 1, "ignore"
    elif "complaint" in text:
        return "IMPORTANT", 4, "escalate"
    elif "deadline" in text:
        return "IMPORTANT", 4, "reply"
    else:
        return "NORMAL", 3, "reply"


def get_action(email):
    if client:
        return get_llm_action(email)
    else:
        return rule_based_action(email)


# =========================
# 🚀 RUN TASK
# =========================
async def run_task(task):

    rewards: List[float] = []
    steps = 0

    log_start(task)

    async with EmailTriageEnv(base_url="http://localhost:8000") as env:

        for i in range(5):
            result = await env.reset(task=task)
            email = result.observation.email_text

            label, priority, action = get_action(email)

            action_obj = EmailAction(
                label=label,
                priority=priority,
                action_type=action
            )

            result = await env.step(action_obj)

            reward = result.reward
            done = result.done

            rewards.append(reward)
            steps += 1

            log_step(steps, f"{label},{priority},{action}", reward, done)

    success = sum(r > 0 for r in rewards) >= 4

    log_end(success, steps, rewards)


# =========================
# ▶️ MAIN
# =========================
async def main():
    for task in TASKS:
        await run_task(task)


if __name__ == "__main__":
    asyncio.run(main())