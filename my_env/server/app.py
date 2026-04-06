# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
FastAPI application for the Email Triage Environment.

This module creates an HTTP + WebSocket server that exposes the
EmailTriageEnvironment for agent interaction.

Endpoints:
    - POST /reset
    - POST /step
    - GET /state
    - GET /schema
    - WS /ws

Usage:
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required. Install dependencies properly."
    ) from e

try:
    from ..models import EmailAction, EmailObservation
    from .my_env_environment import EmailTriageEnvironment
except ModuleNotFoundError:
    from models import EmailAction, EmailObservation
    from server.my_env_environment import EmailTriageEnvironment


# 👉 Create FastAPI app
app = create_app(
    EmailTriageEnvironment,
    EmailAction,
    EmailObservation,
    env_name="email_triage",
    max_concurrent_envs=5,  # allow multiple users/agents
)


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Entry point for running server directly.

    Example:
        python -m server.app
        python -m server.app --port 8001
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    main(port=args.port)