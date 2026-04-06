# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Email Triage Environment.

The email triage environment classifies incoming emails into categories
like SPAM, URGENT, NORMAL, and IMPORTANT.
"""

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
Data models for the Email Triage Environment (Advanced Version).

This environment supports multi-task learning:
1. Email classification
2. Priority prediction
3. Action decision

Designed for reinforcement learning with structured rewards.
"""

from typing import Optional, Dict, Any

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


# =========================
# 🎯 ACTION MODEL
# =========================

class EmailAction(Action):
    """
    Action taken by the agent.

    The agent must predict:
    - label (mandatory)
    - priority (optional but needed for full reward)
    - action_type (optional but needed for full reward)
    """

    label: str = Field(
        ...,
        description="Email category (SPAM, URGENT, NORMAL, IMPORTANT)"
    )

    priority: Optional[int] = Field(
        default=None,
        description="Priority level from 1 (lowest) to 5 (highest)"
    )

    action_type: Optional[str] = Field(
        default=None,
        description="Recommended action: reply / ignore / escalate"
    )


# =========================
# OBSERVATION MODEL
# =========================

class EmailObservation(Observation):
    """
    Observation returned by the environment.

    Contains:
    - email text
    - task type
    - reward feedback
    - additional metadata
    """

    email_text: str = Field(
        default="",
        description="The email content shown to the agent"
    )

    task_type: str = Field(
        default="classification",
        description="Current task: classification / priority / action"
    )

    reward: float = Field(
        default=0.0,
        description="Reward received after action (0.0 to 1.0)"
    )

    done: bool = Field(
        default=False,
        description="Whether the episode has ended"
    )

    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional info like correct answers, breakdown, etc."
    )