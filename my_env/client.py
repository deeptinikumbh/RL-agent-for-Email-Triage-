# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Email Triage Environment Client."""

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Email Triage Environment Client (Advanced Version)."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import EmailAction, EmailObservation


class EmailTriageEnv(
    EnvClient[EmailAction, EmailObservation, State]
):
    """
    Client for the Email Triage Environment.

    Supports multi-task interaction:
    - classification
    - priority prediction
    - action decision

    Example:
        >>> with EmailTriageEnv(base_url="http://localhost:8000").sync() as client:
        ...     result = client.reset()
        ...     print(result.observation.email_text)
        ...
        ...     result = client.step(
        ...         EmailAction(
        ...             label="URGENT",
        ...             priority=5,
        ...             action_type="escalate"
        ...         )
        ...     )
        ...     print(result.reward)
    """

    def _step_payload(self, action: EmailAction) -> Dict:
        """
        Convert EmailAction → JSON payload for API.

        Args:
            action: EmailAction instance

        Returns:
            Dictionary for JSON encoding
        """
        return {
            "label": action.label,
            "priority": action.priority,
            "action_type": action.action_type,
        }

    def _parse_result(self, payload: Dict) -> StepResult[EmailObservation]:
        """
        Parse server response → StepResult.

        Args:
            payload: JSON response from server

        Returns:
            StepResult with EmailObservation
        """
        obs_data = payload.get("observation", {})

        observation = EmailObservation(
            email_text=obs_data.get("email_text", ""),
            task_type=obs_data.get("task_type", ""),
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server state response.

        Args:
            payload: JSON response

        Returns:
            State object
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )