# Reinforcement Learning Lab

Two reinforcement-learning workbenches in one application — the merge of the
RL Agent Playground and Game AI Lab projects.

## Workbenches

### Control Tasks
A DQN agent learning Gymnasium control environments (CartPole, Acrobot) from
scratch. Per-episode reward, epsilon and loss stream live over WebSocket while
the agent trains — replay buffer, target network, epsilon-greedy exploration.

### Game Play
Connect-4 against three game-AI engines:
- **Alpha-Beta Minimax** — depth-limited search with a positional heuristic.
- **Monte Carlo Tree Search** — UCB1 selection over heavy playouts.
- **Neural MCTS** — AlphaZero-style PUCT search guided by a policy/value
  network trained by self-play (`model.pt`).

## Stack

- Backend: FastAPI (port 9001) — PyTorch, Gymnasium
- Frontend: Next.js 15 (port 9000)

## Run

```bash
python3 api.py
cd web && npm install && npm run build && npm start
```

Open http://localhost:9000

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/envs` | Control environments |
| POST | `/api/train/start` | Start a DQN training session |
| GET | `/api/train/{id}/status` | Training status |
| WS | `/ws/train/{id}` | Live per-episode metrics |
| GET | `/api/engines` | Connect-4 engine catalogue |
| POST | `/api/move` | Apply a player move |
| POST | `/api/ai-move` | Engine move + search breakdown |
