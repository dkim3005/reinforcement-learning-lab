"""
Reinforcement Learning Lab — FastAPI backend (port 9001).

Two reinforcement-learning workbenches in one service:
  Control Tasks — a DQN agent learning Gymnasium environments, with per-episode
                  metrics streamed live over WebSocket.
  Game Play     — Connect-4 against alpha-beta minimax, Monte Carlo Tree Search,
                  and an AlphaZero-style self-play network.

The Connect-4 logic lives in connect4.py; this module hosts the DQN trainer and
exposes both feature sets through one app.
"""

from __future__ import annotations

import asyncio
import random
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import connect4

app = FastAPI(title="Reinforcement Learning Lab", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "reinforcement-learning-lab"}


# ══════════════════════════════════════════════════════════════════════════════
#  Control Tasks — DQN trainer
# ══════════════════════════════════════════════════════════════════════════════

ENV_REGISTRY = [
    {
        "name": "CartPole-v1", "obs_dim": 4, "act_dim": 2, "max_reward": 500,
        "solved_at": 475,
        "goal": "Keep a pole balanced upright on a moving cart as long as possible.",
        "reward_meaning": "The agent earns +1 for every timestep the pole stays "
                          "upright — a perfect episode scores 500.",
        "obs_labels": ["Cart position", "Cart velocity", "Pole angle",
                       "Pole angular velocity"],
        "action_labels": ["Push cart left", "Push cart right"],
        "description": "Balance a pole on a cart by moving left/right. Episode "
                       "ends when the pole tips past ±12° or the cart drifts "
                       "±2.4 units. Max reward 500.",
    },
    {
        "name": "Acrobot-v1", "obs_dim": 6, "act_dim": 3, "max_reward": -100,
        "solved_at": -100,
        "goal": "Swing the tip of a two-link chain above the bar in as few "
                "steps as possible.",
        "reward_meaning": "The agent loses -1 per timestep until it reaches the "
                          "goal — closer to zero is better.",
        "obs_labels": ["cos(joint 1)", "sin(joint 1)", "cos(joint 2)",
                       "sin(joint 2)", "Joint 1 velocity", "Joint 2 velocity"],
        "action_labels": ["Apply -1 torque", "Apply 0 torque", "Apply +1 torque"],
        "description": "Swing a two-link chain above a threshold. -1 per step; "
                       "reach the goal quickly. Max reward -100.",
    },
]
_ENV_MAP = {e["name"]: e for e in ENV_REGISTRY}


class DQN(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 20_000) -> None:
        self._buf: deque[tuple[Any, ...]] = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done) -> None:
        self._buf.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = random.sample(self._buf, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            torch.tensor(np.array(obs), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_obs), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self._buf)


@dataclass
class SessionState:
    done: bool = False
    episode: int = 0
    best_reward: float = float("-inf")
    episode_data: list[dict[str, Any]] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


sessions: dict[str, SessionState] = {}

GAMMA = 0.99
BATCH_SIZE = 64
TARGET_SYNC_EVERY = 10
EPSILON_START, EPSILON_END, EPSILON_DECAY = 1.0, 0.05, 0.995
MIN_BUFFER = 500
MAX_FRAMES = 300


def _train_loop(session_id, env_name, total_episodes, lr, hidden) -> None:
    state = sessions[session_id]
    env_meta = _ENV_MAP.get(env_name, _ENV_MAP["CartPole-v1"])
    obs_dim, act_dim = env_meta["obs_dim"], env_meta["act_dim"]
    env = gym.make(env_name)

    policy_net = DQN(obs_dim, act_dim, hidden)
    target_net = DQN(obs_dim, act_dim, hidden)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer()
    loss_fn = nn.MSELoss()
    epsilon = EPSILON_START

    for ep in range(1, total_episodes + 1):
        if state.stop_event.is_set():
            break
        obs, _ = env.reset()
        obs = np.array(obs, dtype=np.float32)
        total_reward, ep_loss, steps = 0.0, 0.0, 0
        trajectory: list[list[float]] = [obs.tolist()]
        done = truncated = False

        while not (done or truncated):
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    q = policy_net(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                    action = int(q.argmax(dim=1).item())
            next_obs, reward, done, truncated, _ = env.step(action)
            next_obs = np.array(next_obs, dtype=np.float32)
            trajectory.append(next_obs.tolist())
            buffer.push(obs, action, float(reward), next_obs, done or truncated)
            obs = next_obs
            total_reward += float(reward)
            steps += 1

            if len(buffer) >= MIN_BUFFER:
                s_obs, s_act, s_rew, s_next, s_done = buffer.sample(BATCH_SIZE)
                with torch.no_grad():
                    max_next_q = target_net(s_next).max(dim=1)[0]
                    td_target = s_rew + GAMMA * max_next_q * (1.0 - s_done)
                current_q = policy_net(s_obs).gather(1, s_act.unsqueeze(1)).squeeze(1)
                loss = loss_fn(current_q, td_target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                optimizer.step()
                ep_loss += loss.item()

        if ep % TARGET_SYNC_EVERY == 0:
            target_net.load_state_dict(policy_net.state_dict())
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        state.episode = ep
        state.best_reward = max(state.best_reward, total_reward)
        avg_loss = ep_loss / max(steps, 1) if len(buffer) >= MIN_BUFFER else 0.0

        if len(trajectory) > MAX_FRAMES:
            stride = (len(trajectory) + MAX_FRAMES - 1) // MAX_FRAMES
            trajectory = trajectory[::stride]
        frames = [[round(float(v), 4) for v in f] for f in trajectory]
        state.episode_data.append({
            "episode": ep, "reward": round(total_reward, 2),
            "epsilon": round(epsilon, 5), "loss": round(avg_loss, 6),
            "frames": frames,
        })

    env.close()
    state.done = True


@app.get("/api/envs")
async def list_envs() -> list[dict[str, Any]]:
    return ENV_REGISTRY


@app.post("/api/train/start")
async def start_training(episodes: int = 300, lr: float = 0.001,
                         hidden: int = 128, env: str = "CartPole-v1") -> dict[str, str]:
    session_id = str(uuid.uuid4())
    state = SessionState()
    sessions[session_id] = state
    thread = threading.Thread(target=_train_loop,
                              args=(session_id, env, episodes, lr, hidden),
                              daemon=True)
    state.thread = thread
    thread.start()
    return {"session_id": session_id}


@app.get("/api/train/{session_id}/status")
async def get_status(session_id: str) -> dict[str, Any]:
    state = sessions.get(session_id)
    if state is None:
        return {"error": "session not found"}
    return {"done": state.done, "episode": state.episode,
            "best_reward": state.best_reward}


@app.post("/api/train/{session_id}/stop")
async def stop_training(session_id: str) -> dict[str, str]:
    state = sessions.get(session_id)
    if state is None:
        return {"error": "session not found"}
    state.stop_event.set()
    return {"status": "stopping"}


@app.websocket("/ws/train/{session_id}")
async def ws_train(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    state = sessions.get(session_id)
    if state is None:
        await websocket.send_json({"error": "session not found"})
        await websocket.close()
        return
    cursor = 0
    try:
        while True:
            current_len = len(state.episode_data)
            if current_len > cursor:
                for i in range(cursor, current_len):
                    await websocket.send_json(state.episode_data[i])
                cursor = current_len
            if state.done and cursor >= len(state.episode_data):
                break
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════════════════════
#  Game Play — Connect-4 engines (logic in connect4.py)
# ══════════════════════════════════════════════════════════════════════════════

ROWS, COLS = connect4.ROWS, connect4.COLS


class MoveRequest(BaseModel):
    board: list[int]
    col: int
    player: int


class AiRequest(BaseModel):
    board: list[int]
    player: int
    engine: str = "neural"


@app.get("/api/engines")
def game_engines():
    return connect4.engines()


@app.post("/api/new")
def game_new():
    return connect4._state(tuple([0] * (ROWS * COLS)))


@app.post("/api/move")
def game_move(req: MoveRequest):
    board = tuple(req.board)
    if len(board) != ROWS * COLS:
        raise HTTPException(status_code=400, detail="bad board")
    if req.col not in connect4.legal_moves(board):
        raise HTTPException(status_code=400, detail="illegal move")
    return connect4._state(connect4.apply_move(board, req.col, req.player))


@app.post("/api/ai-move")
def game_ai_move(req: AiRequest):
    import time
    board = tuple(req.board)
    if len(board) != ROWS * COLS:
        raise HTTPException(status_code=400, detail="bad board")
    if req.engine not in connect4.ENGINES:
        raise HTTPException(status_code=400, detail="unknown engine")
    if connect4.check_winner(board) != 0 or not connect4.legal_moves(board):
        raise HTTPException(status_code=400, detail="game already over")
    t0 = time.time()
    result = connect4.ENGINES[req.engine](board, req.player)
    elapsed = round((time.time() - t0) * 1000, 1)
    state = connect4._state(connect4.apply_move(board, result["move"], req.player))
    thinking = result["thinking"]
    thinking["elapsed_ms"] = elapsed
    return {"move": result["move"], **state, "thinking": thinking}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=9001, reload=False)
