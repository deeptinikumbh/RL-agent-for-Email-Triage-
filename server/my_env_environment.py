# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Email Triage Environment Implementation.

This environment simulates an email classification system where the agent
must classify emails into categories like SPAM, URGENT, NORMAL, IMPORTANT.
"""

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
Email Triage Environment Implementation (Advanced Version).

This environment simulates a real-world email triage system with:
- Multi-task learning (classification, priority, action)
- Partial reward scoring (0.0 to 1.0)
- Realistic business logic
"""

# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Email Triage Environment Implementation (FINAL VERSION).

Supports:
✔ Classification (label)
✔ Priority prediction
✔ Action selection
✔ Business-aware reward
✔ Smooth tanh reward scaling
"""

# Copyright (c) Meta Platforms, Inc.

"""
Email Triage Environment (FINAL - CONVERGENCE OPTIMIZED)

✔ Strong penalties for wrong decisions
✔ Reduced partial rewards
✔ Clear learning signal
✔ tanh normalization
"""

import random
import math
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from my_env.models import EmailAction, EmailObservation
except ImportError:
    from models import EmailAction, EmailObservation


class EmailTriageEnvironment(Environment):

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)

        self._emails = [
            ("Meeting at 5pm", "NORMAL", 2, "reply"),
            ("URGENT: server down", "URGENT", 5, "escalate"),
            ("Win a free iPhone!!!", "SPAM", 1, "ignore"),
            ("Project deadline tomorrow", "IMPORTANT", 4, "reply"),
            ("Security alert: suspicious login", "URGENT", 5, "escalate"),
            ("Client complaint unresolved", "IMPORTANT", 4, "escalate"),
        ]

        self._current_email = None
        self._correct_label = None
        self._correct_priority = None
        self._correct_action = None
        self._task_type = "easy"

    # =========================
    # 🔄 RESET
    # =========================
    def reset(self, task: str = "easy") -> EmailObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)

        self._task_type = task

        (
            self._current_email,
            self._correct_label,
            self._correct_priority,
            self._correct_action,
        ) = random.choice(self._emails)

        print(f"RESET [{task}]:", self._current_email)

        return EmailObservation(
            email_text=self._current_email,
            reward=0.01,
            done=False,
            metadata={"task": task}
        )

    # =========================
    # 🧠 EASY REWARD
    # =========================
    def _easy_reward(self, action):
        correct = action.label == self._correct_label
        reward = 0.9 if correct else 0.01
        #reward = (reward + 1) / 2
        #reward = max(0.01, min(0.99, reward))
        return reward, {"task": "easy", "correct": correct}

    # =========================
    # 🧠 MEDIUM REWARD
    # =========================
    def _medium_reward(self, action):
        cls_correct = action.label == self._correct_label
        priority_diff = abs(action.priority - self._correct_priority)

        p_score = max(0, 1 - priority_diff / 4)

        reward = (0.6 if cls_correct else -0.6) + 0.4 * p_score
        reward = (reward + 1) / 2
        reward = max(0.01, min(0.99, reward))

        return round(reward, 3), {
            "task": "medium",
            "classification": cls_correct,
            "priority_score": round(p_score, 3)
        }

    # =========================
    # 🧠 HARD REWARD (your logic)
    # =========================
    def _hard_reward(self, action):

        cls_correct = action.label == self._correct_label
        cls_score = 0.4 if cls_correct else 0.01

        diff = abs(action.priority - self._correct_priority)
        p_score = max(0.01, 0.2 * (1 - diff / 4))

        action_correct = action.action_type == self._correct_action
        a_score = 0.4 if action_correct else 0.01

        penalty = 0.01

        if not cls_correct:
            penalty -= 0.4

        if not action_correct:
            penalty -= 0.4

        if diff >= 2:
            penalty -= 0.3

        if not cls_correct and not action_correct:
            penalty -= 0.6

        if self._correct_label == "URGENT" and action.action_type != "escalate":
            penalty -= 0.5

        if self._correct_label == "SPAM" and action.action_type == "escalate":
            penalty -= 0.3

        bonus = 0.01
        if cls_correct and action_correct and action.priority == self._correct_priority:
            bonus += 0.3

        raw_score = cls_score + p_score + a_score + bonus + penalty
        reward = math.tanh(raw_score * 1.8)
        reward = (reward + 1) / 2
        reward = max(0.01, min(0.99, reward))

        return round(reward, 3), {
            "task": "hard",
            "raw_score": round(raw_score, 3)
        }

    # =========================
    # ⚡ STEP
    # =========================
    def step(self, action: EmailAction) -> EmailObservation:

        self._state.step_count += 1

        if self._current_email is None:
            return EmailObservation(
                email_text="No email loaded. Call /reset first.",
                reward=0.01,
                done=True,
            )

        if self._task_type == "easy":
            reward, breakdown = self._easy_reward(action)

        elif self._task_type == "medium":
            reward, breakdown = self._medium_reward(action)

        else:
            reward, breakdown = self._hard_reward(action)

        return EmailObservation(
            email_text=self._current_email,
            reward=reward,
            done=True,
            metadata={
                "task": self._task_type,
                "correct_label": self._correct_label,
                "correct_priority": self._correct_priority,
                "correct_action": self._correct_action,
                "breakdown": breakdown,
            },
        )

    @property
    def state(self) -> State:
        return self._state