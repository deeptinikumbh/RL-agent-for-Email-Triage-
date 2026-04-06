---
title: My Env Environment Server
emoji: 📷
colorFrom: pink
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# 📧 Email Triage RL Environment (OpenEnv)

## 🚀 Overview

This project implements a **real-world reinforcement learning environment**
for automated email triage using OpenEnv.

The agent learns to:
- Classify emails
- Assign priority
- Decide action (reply / escalate / ignore)

---

## 🧠 Problem Statement

In enterprise systems, incoming emails must be processed efficiently.
Incorrect triage can lead to:
- Missed urgent issues
- Wasted resources
- Poor customer experience

This environment simulates this real-world decision-making problem.

---

## 🎯 Action Space

```json
{
  "label": "SPAM | NORMAL | IMPORTANT | URGENT",
  "priority": 1-5,
  "action_type": "reply | escalate | ignore"
}