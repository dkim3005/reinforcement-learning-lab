"""
Game AI Lab — Connect-4 played by three engines.
FastAPI on port 18001.

  1. Alpha-beta minimax — depth-limited search with a window heuristic.
  2. Monte Carlo Tree Search — UCB1 selection with heavy (win/block) playouts.
  3. Neural MCTS — AlphaZero-style PUCT search guided by a policy/value net.

The API is stateless: the client holds the board and asks for moves.
"""

from __future__ import annotations

import math
import os
import random
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROWS, COLS = 6, 7
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pt")

app = FastAPI(title="Game AI Lab", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Connect-4 core ────────────────────────────────────────────────────────────


def _idx(r: int, c: int) -> int:
    return r * COLS + c


# precompute every 4-in-a-row line as index tuples
WIN_LINES: list[tuple[int, int, int, int]] = []
for r in range(ROWS):
    for c in range(COLS):
        if c + 3 < COLS:
            WIN_LINES.append(tuple(_idx(r, c + i) for i in range(4)))
        if r + 3 < ROWS:
            WIN_LINES.append(tuple(_idx(r + i, c) for i in range(4)))
        if r + 3 < ROWS and c + 3 < COLS:
            WIN_LINES.append(tuple(_idx(r + i, c + i) for i in range(4)))
        if r + 3 < ROWS and c - 3 >= 0:
            WIN_LINES.append(tuple(_idx(r + i, c - i) for i in range(4)))

# column search order: centre first (better alpha-beta pruning)
COL_ORDER = sorted(range(COLS), key=lambda c: abs(c - COLS // 2))


def legal_moves(board: tuple) -> list[int]:
    return [c for c in range(COLS) if board[c] == 0]


def apply_move(board: tuple, col: int, player: int) -> tuple:
    b = list(board)
    for r in range(ROWS - 1, -1, -1):
        if b[_idx(r, col)] == 0:
            b[_idx(r, col)] = player
            return tuple(b)
    raise ValueError("column full")


def check_winner(board: tuple) -> int:
    for a, b, c, d in WIN_LINES:
        v = board[a]
        if v != 0 and board[b] == v and board[c] == v and board[d] == v:
            return v
    return 0


def is_draw(board: tuple) -> bool:
    return all(cell != 0 for cell in board) and check_winner(board) == 0


def _winning_move(board: tuple, player: int):
    """Return a column that immediately wins for `player`, else None."""
    for col in legal_moves(board):
        if check_winner(apply_move(board, col, player)) == player:
            return col
    return None


# ── Engine 1 — alpha-beta minimax ─────────────────────────────────────────────


def _heuristic(board: tuple, me: int) -> float:
    opp = 3 - me
    score = 0.0
    for line in WIN_LINES:
        vals = [board[i] for i in line]
        p, o, e = vals.count(me), vals.count(opp), vals.count(0)
        if p == 3 and e == 1:
            score += 12
        elif p == 2 and e == 2:
            score += 3
        if o == 3 and e == 1:
            score -= 16          # weight defence a touch higher
        elif o == 2 and e == 2:
            score -= 3
    for r in range(ROWS):                       # centre column control
        cell = board[_idx(r, COLS // 2)]
        score += 3 if cell == me else (-3 if cell == opp else 0)
    return score


class _Counter:
    __slots__ = ("n",)

    def __init__(self):
        self.n = 0


def _minimax(board, depth, alpha, beta, maximizing, me, ctr):
    ctr.n += 1
    winner = check_winner(board)
    if winner == me:
        return 100000.0 + depth
    if winner == 3 - me:
        return -100000.0 - depth
    moves = legal_moves(board)
    if not moves:
        return 0.0
    if depth == 0:
        return _heuristic(board, me)

    current = me if maximizing else 3 - me
    ordered = sorted(moves, key=lambda c: abs(c - COLS // 2))
    if maximizing:
        value = -math.inf
        for col in ordered:
            value = max(value, _minimax(apply_move(board, col, current),
                                        depth - 1, alpha, beta, False, me, ctr))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    value = math.inf
    for col in ordered:
        value = min(value, _minimax(apply_move(board, col, current),
                                    depth - 1, alpha, beta, True, me, ctr))
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value


def engine_minimax(board: tuple, me: int, depth: int = 7) -> dict:
    ctr = _Counter()
    col_scores: dict[int, float] = {}
    best_col, best_val = None, -math.inf
    for col in legal_moves(board):
        child = apply_move(board, col, me)
        val = _minimax(child, depth - 1, -math.inf, math.inf, False, me, ctr)
        col_scores[col] = val
        if val > best_val:
            best_val, best_col = val, col

    def to_prob(v: float) -> float:
        if v >= 100000:
            return 0.99
        if v <= -100000:
            return 0.01
        return max(0.02, min(0.98, 0.5 + v / 800.0))

    return {
        "move": best_col,
        "thinking": {
            "engine": "minimax",
            "search_count": ctr.n,
            "search_label": "nodes evaluated",
            "win_prob": round(to_prob(best_val), 3),
            "column_scores": [
                round(to_prob(col_scores[c]), 3) if c in col_scores else None
                for c in range(COLS)
            ],
            "evaluation": (
                "forced win found" if best_val >= 100000
                else "losing — best defence" if best_val <= -100000
                else f"heuristic advantage {best_val:+.0f}"
            ),
        },
    }


# ── Engine 2 — Monte Carlo Tree Search ────────────────────────────────────────


class _MctsNode:
    __slots__ = ("board", "to_move", "parent", "move", "children",
                 "untried", "visits", "wins")

    def __init__(self, board, to_move, parent=None, move=None):
        self.board = board
        self.to_move = to_move
        self.parent = parent
        self.move = move
        self.children: list[_MctsNode] = []
        self.untried = legal_moves(board)
        self.visits = 0
        self.wins = 0.0


def _rollout(board: tuple, to_move: int, me: int) -> float:
    """Heavy playout: take wins, block losses, else random. Returns me's result."""
    cur = to_move
    while True:
        w = check_winner(board)
        if w != 0:
            return 1.0 if w == me else 0.0
        moves = legal_moves(board)
        if not moves:
            return 0.5
        col = _winning_move(board, cur)
        if col is None:
            col = _winning_move(board, 3 - cur)        # block opponent
        if col is None:
            col = random.choice(moves)
        board = apply_move(board, col, cur)
        cur = 3 - cur


def engine_mcts(board: tuple, me: int, sims: int = 1500) -> dict:
    root = _MctsNode(board, me)
    for _ in range(sims):
        node = root
        # selection
        while not node.untried and node.children:
            logn = math.log(node.visits + 1)
            node = max(node.children,
                       key=lambda ch: ch.wins / (ch.visits + 1e-9)
                       + 1.41 * math.sqrt(logn / (ch.visits + 1e-9)))
        # expansion
        if node.untried and check_winner(node.board) == 0:
            col = node.untried.pop(random.randrange(len(node.untried)))
            child_board = apply_move(node.board, col, node.to_move)
            child = _MctsNode(child_board, 3 - node.to_move, node, col)
            node.children.append(child)
            node = child
        # simulation
        result = _rollout(node.board, node.to_move, me)
        # backprop
        while node is not None:
            node.visits += 1
            # wins stored from the mover's perspective at the parent
            node.wins += result if node.to_move != me else (1.0 - result)
            node = node.parent

    if not root.children:
        return engine_minimax(board, me, depth=5)

    best = max(root.children, key=lambda ch: ch.visits)
    col_visits = {ch.move: ch.visits for ch in root.children}
    total = sum(col_visits.values()) or 1
    best_q = 1.0 - best.wins / (best.visits + 1e-9)
    return {
        "move": best.move,
        "thinking": {
            "engine": "mcts",
            "search_count": sims,
            "search_label": "playouts simulated",
            "win_prob": round(best_q, 3),
            "column_scores": [
                round(col_visits.get(c, 0) / total, 3) if c in col_visits else None
                for c in range(COLS)
            ],
            "evaluation": f"{best.visits:,} of {total:,} playouts on column {best.move + 1}",
        },
    }


# ── Engine 3 — neural MCTS (AlphaZero-style PUCT) ─────────────────────────────

_net = None
_torch = None
_net_trained = False


def _load_net():
    global _net, _torch, _net_trained
    if _net is not None:
        return
    import torch
    from net import Connect4Net
    _torch = torch
    _net = Connect4Net()
    if os.path.exists(MODEL_PATH):
        try:
            _net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
            _net_trained = True
        except Exception as e:                       # pragma: no cover
            print(f"[neural] could not load weights: {e}")
    _net.eval()


def _net_eval(board: tuple, player: int):
    """Return (policy[7] over legal moves, value in [-1,1]) for player to move."""
    import numpy as np
    from net import encode
    x = _torch.from_numpy(encode(board, player)).unsqueeze(0)
    with _torch.no_grad():
        logits, value = _net(x)
    logits = logits[0].numpy()
    legal = legal_moves(board)
    mask = np.full(COLS, -1e9, dtype=np.float32)
    for c in legal:
        mask[c] = logits[c]
    mask -= mask.max()
    exp = np.exp(mask)
    policy = exp / exp.sum()
    return policy, float(value[0, 0])


class _PuctNode:
    __slots__ = ("to_move", "children", "N", "W", "P")

    def __init__(self, to_move, prior=0.0):
        self.to_move = to_move
        self.children: dict[int, _PuctNode] = {}
        self.N = 0
        self.W = 0.0
        self.P = prior

    def q(self):
        return self.W / self.N if self.N else 0.0


def engine_neural(board: tuple, me: int, sims: int = 220) -> dict:
    _load_net()
    root = _PuctNode(me)
    root_policy, root_value = _net_eval(board, me)

    def expand(node, b):
        pol, val = _net_eval(b, node.to_move)
        for c in legal_moves(b):
            node.children[c] = _PuctNode(3 - node.to_move, prior=float(pol[c]))
        return val

    expand(root, board)
    c_puct = 1.4

    for _ in range(sims):
        node, b = root, board
        path = [root]
        # selection
        while node.children:
            total_n = sum(ch.N for ch in node.children.values())
            sqrt_n = math.sqrt(total_n + 1)
            best_c, best_score = None, -math.inf
            for col, ch in node.children.items():
                u = c_puct * ch.P * sqrt_n / (1 + ch.N)
                score = -ch.q() + u          # child q is from child's mover view
                if score > best_score:
                    best_score, best_c = score, col
            b = apply_move(b, best_c, node.to_move)
            node = node.children[best_c]
            path.append(node)
            w = check_winner(b)
            if w != 0 or not legal_moves(b):
                break
        # evaluation
        w = check_winner(b)
        if w != 0:
            value = 1.0 if w == path[-2].to_move else -1.0
        elif not legal_moves(b):
            value = 0.0
        elif not node.children:
            value = expand(node, b)
        else:
            value = node.q()
        # backprop (flip sign each ply)
        for nd in reversed(path):
            nd.N += 1
            nd.W += value
            value = -value

    visits = {c: ch.N for c, ch in root.children.items()}
    total = sum(visits.values()) or 1
    best_col = max(visits, key=visits.get)
    return {
        "move": best_col,
        "thinking": {
            "engine": "neural",
            "search_count": sims,
            "search_label": "PUCT simulations",
            "win_prob": round((root_value + 1) / 2, 3),
            "column_scores": [
                round(visits.get(c, 0) / total, 3) if c in visits else None
                for c in range(COLS)
            ],
            "net_value": round(root_value, 3),
            "net_policy": [round(float(p), 3) for p in root_policy],
            "weights": "trained" if _net_trained else "untrained",
            "evaluation": (
                f"net value {root_value:+.2f} · "
                f"{'trained self-play weights' if _net_trained else 'untrained net'}"
            ),
        },
    }


ENGINES = {
    "minimax": engine_minimax,
    "mcts": engine_mcts,
    "neural": engine_neural,
}


# ── Request models ────────────────────────────────────────────────────────────


class MoveRequest(BaseModel):
    board: list[int]
    col: int
    player: int


class AiRequest(BaseModel):
    board: list[int]
    player: int
    engine: str = "neural"


def _state(board: tuple) -> dict:
    winner = check_winner(board)
    return {
        "board": list(board),
        "winner": winner,
        "draw": is_draw(board),
        "legal_moves": legal_moves(board) if winner == 0 else [],
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "game-ai-lab"}


@app.get("/api/engines")
def engines():
    return [
        {"id": "minimax", "name": "Alpha-Beta Minimax",
         "blurb": "Depth-7 exhaustive search with a 4-window heuristic and "
                  "centre-first move ordering for pruning."},
        {"id": "mcts", "name": "Monte Carlo Tree Search",
         "blurb": "UCB1 selection over thousands of heavy playouts that take "
                  "immediate wins and blocks."},
        {"id": "neural", "name": "Neural MCTS (AlphaZero-style)",
         "blurb": "PUCT search guided by a convolutional policy/value network "
                  "trained by self-play."},
    ]


@app.post("/api/new")
def new_game():
    return _state(tuple([0] * (ROWS * COLS)))


@app.post("/api/move")
def move(req: MoveRequest):
    board = tuple(req.board)
    if len(board) != ROWS * COLS:
        raise HTTPException(status_code=400, detail="bad board")
    if req.col not in legal_moves(board):
        raise HTTPException(status_code=400, detail="illegal move")
    return _state(apply_move(board, req.col, req.player))


@app.post("/api/ai-move")
def ai_move(req: AiRequest):
    board = tuple(req.board)
    if len(board) != ROWS * COLS:
        raise HTTPException(status_code=400, detail="bad board")
    if req.engine not in ENGINES:
        raise HTTPException(status_code=400, detail="unknown engine")
    if check_winner(board) != 0 or not legal_moves(board):
        raise HTTPException(status_code=400, detail="game already over")

    t0 = time.time()
    result = ENGINES[req.engine](board, req.player)
    elapsed = round((time.time() - t0) * 1000, 1)

    new_board = apply_move(board, result["move"], req.player)
    state = _state(new_board)
    thinking = result["thinking"]
    thinking["elapsed_ms"] = elapsed
    return {"move": result["move"], **state, "thinking": thinking}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=18001, reload=False)
