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
    from ..models import EmailAction, EmailObservation
except ImportError:
    from models import EmailAction, EmailObservation


class EmailTriageEnvironment(Environment):

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)

        # 📩 Dataset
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

    # =========================
    # 🔄 RESET
    # =========================
    def reset(self) -> EmailObservation:
        self._state = State(episode_id=str(uuid4()), step_count=0)

        (
            self._current_email,
            self._correct_label,
            self._correct_priority,
            self._correct_action,
        ) = random.choice(self._emails)

        print("RESET:", self._current_email,
              self._correct_label,
              self._correct_priority,
              self._correct_action)

        return EmailObservation(
            email_text=self._current_email,
            reward=0.0,
            done=False,
            metadata={"task": "classify + priority + action"}
        )

    # =========================
    # 🧠 REWARD FUNCTION (FIXED)
    # =========================
    def compute_reward(self, action):
        breakdown = {}

        # 🔹 Classification
        cls_correct = action.label == self._correct_label
        cls_score = 0.4 if cls_correct else 0.0
        breakdown["classification"] = cls_score

        # 🔹 Priority (reduced weight)
        if action.priority is not None:
            diff = abs(action.priority - self._correct_priority)
            p_score = max(0.0, 0.2 * (1 - diff / 4))  # reduced from 0.3
        else:
            p_score = 0.0

        breakdown["priority"] = round(p_score, 3)

        # 🔹 Action
        action_correct = action.action_type == self._correct_action
        a_score = 0.4 if action_correct else 0.0  # increased importance
        breakdown["action"] = a_score

        # =========================
        # 🔥 STRONG PENALTIES
        # =========================
        penalty = 0.0

        # ❌ Wrong classification
        if not cls_correct:
            penalty -= 0.4

        # ❌ Wrong action
        if not action_correct:
            penalty -= 0.4

        # ❌ Bad priority (large mismatch)
        if action.priority is not None and abs(action.priority - self._correct_priority) >= 2:
            penalty -= 0.3

        # 🚨 Critical failure (everything wrong)
        if not cls_correct and not action_correct:
            penalty -= 0.6

        # 🚨 URGENT but not escalated
        if self._correct_label == "URGENT" and action.action_type != "escalate":
            penalty -= 0.5

        # 🚫 Escalating SPAM
        if self._correct_label == "SPAM" and action.action_type == "escalate":
            penalty -= 0.3

        breakdown["penalty"] = penalty

        # =========================
        # 🎯 BONUS (strict given)
        # =========================
        bonus = 0.0
        if (
            cls_correct and
            action_correct and
            action.priority == self._correct_priority
        ):
            bonus += 0.3  # increased

        breakdown["bonus"] = bonus

        # =========================
        # 📊 RAW SCORE
        # =========================
        raw_score = cls_score + p_score + a_score + bonus + penalty
        breakdown["raw_score"] = round(raw_score, 3)

        # =========================
        # 🔄 TANH NORMALIZATION
        # =========================
        reward = math.tanh(raw_score * 1.8)  # stronger scaling
        breakdown["final_reward"] = round(reward, 3)

        return round(reward, 3), breakdown

    # =========================
    # ⚡ STEP
    # =========================
    def step(self, action: EmailAction) -> EmailObservation:

        self._state.step_count += 1

        if self._current_email is None:
            return EmailObservation(
                email_text="No email loaded. Call /reset first.",
                reward=0.0,
                done=True,
                metadata={"error": "reset_not_called"}
            )

        reward, breakdown = self.compute_reward(action)

        return EmailObservation(
            email_text=self._current_email,
            reward=reward,
            done=True,
            metadata={
                "correct_label": self._correct_label,
                "correct_priority": self._correct_priority,
                "correct_action": self._correct_action,
                "breakdown": breakdown,
            },
        )

    # =========================
    # 📍 STATE
    # =========================
    @property
    def state(self) -> State:
        return self._state