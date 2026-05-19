"use client";

import { useCallback, useEffect, useState } from "react";
import s from "./game.module.css";

interface Engine {
  id: string;
  name: string;
  blurb: string;
}

interface Thinking {
  engine: string;
  search_count: number;
  search_label: string;
  win_prob: number;
  column_scores: (number | null)[];
  evaluation: string;
  elapsed_ms: number;
  net_value?: number;
  weights?: string;
}

interface ApiState {
  board: number[];
  winner: number;
  draw: boolean;
  legal_moves: number[];
  move?: number;
  thinking?: Thinking;
}

const ROWS = 6;
const COLS = 7;
const EMPTY = Array(ROWS * COLS).fill(0);

function lowestEmpty(b: number[], col: number): number {
  for (let r = ROWS - 1; r >= 0; r--) {
    if (b[r * COLS + col] === 0) return r * COLS + col;
  }
  return -1;
}

export default function GamePage() {
  const [engines, setEngines] = useState<Engine[]>([]);
  const [engine, setEngine] = useState("neural");
  const [board, setBoard] = useState<number[]>(EMPTY);
  const [winner, setWinner] = useState(0);
  const [draw, setDraw] = useState(false);
  const [lastMove, setLastMove] = useState<number | null>(null);
  const [thinking, setThinking] = useState<Thinking | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/engines")
      .then((r) => r.json())
      .then(setEngines)
      .catch(() => setError("Could not reach the RL Lab API"));
  }, []);

  const reset = useCallback(() => {
    setBoard(EMPTY);
    setWinner(0);
    setDraw(false);
    setLastMove(null);
    setThinking(null);
    setError(null);
  }, []);

  const drop = useCallback(
    async (col: number) => {
      if (aiBusy || winner !== 0 || draw) return;
      setError(null);
      const playerCell = lowestEmpty(board, col);
      try {
        const mv = await fetch("/api/move", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ board, col, player: 1 }),
        });
        if (!mv.ok) throw new Error(`HTTP ${mv.status}`);
        const s1: ApiState = await mv.json();
        setBoard(s1.board);
        setLastMove(playerCell);
        if (s1.winner !== 0 || s1.draw) {
          setWinner(s1.winner);
          setDraw(s1.draw);
          return;
        }
        setAiBusy(true);
        const ai = await fetch("/api/ai-move", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ board: s1.board, player: 2, engine }),
        });
        if (!ai.ok) throw new Error(`HTTP ${ai.status}`);
        const s2: ApiState = await ai.json();
        setBoard(s2.board);
        setWinner(s2.winner);
        setDraw(s2.draw);
        setThinking(s2.thinking ?? null);
        if (s2.move !== undefined) setLastMove(lowestEmpty(s1.board, s2.move));
      } catch (e) {
        setError(e instanceof Error ? e.message : "Move failed");
      } finally {
        setAiBusy(false);
      }
    },
    [board, engine, aiBusy, winner, draw]
  );

  let status = "Your move — drop a disc";
  let statusCls = "";
  if (winner === 1) { status = "You win"; statusCls = s.win; }
  else if (winner === 2) { status = "AI wins"; statusCls = s.lose; }
  else if (draw) { status = "Draw — board full"; statusCls = s.draw; }
  else if (aiBusy) status = "AI is searching…";

  const scores = thinking?.column_scores ?? [];
  const maxScore = Math.max(0.0001, ...scores.map((x) => x ?? 0));

  return (
    <div className={s.wrap}>
      <div className={s.header}>
        <span className={s.eyebrow}>Workbench · Game Play</span>
        <h1 className={s.title}>Connect-4 Arena</h1>
        <p className={s.sub}>
          Play against three game-AI engines — alpha-beta minimax, Monte Carlo
          Tree Search, and an AlphaZero-style self-play network.
        </p>
      </div>

      {error && <div className={s.errorStrip}>{error}</div>}

      <div className={s.engineRow}>
        {engines.map((e) => (
          <div key={e.id}
            className={`${s.engineCard} ${engine === e.id ? s.engineCardActive : ""}`}
            onClick={() => setEngine(e.id)}>
            <div className={s.engineName}>{e.name}</div>
            <div className={s.engineBlurb}>{e.blurb}</div>
          </div>
        ))}
      </div>

      <div className={s.layout}>
        <div className={s.boardPanel}>
          <div className={s.statusBar}>
            <span className={`${s.statusText} ${statusCls}`}>
              {aiBusy && <span className={s.spinner} />}
              {status}
            </span>
            <button className={s.newBtn} onClick={reset}>New Game</button>
          </div>
          <div className={s.board}>
            {Array.from({ length: COLS }, (_, c) => {
              const colFull = board[c] !== 0;
              const disabled = aiBusy || winner !== 0 || draw || colFull;
              return (
                <div key={c}
                  className={`${s.col} ${disabled ? s.colDisabled : ""}`}
                  onClick={() => !disabled && drop(c)}>
                  {Array.from({ length: ROWS }, (_, r) => {
                    const i = r * COLS + c;
                    const v = board[i];
                    return (
                      <div key={r}
                        className={`${s.cell} ${v === 1 ? s.cellP1 : v === 2 ? s.cellP2 : ""} ${i === lastMove ? s.cellLast : ""}`} />
                    );
                  })}
                </div>
              );
            })}
          </div>
          <div className={s.legend}>
            <span><span className={s.legendDot} style={{ background: "#f87171" }} />You</span>
            <span><span className={s.legendDot} style={{ background: "#fbbf24" }} />AI ({engine})</span>
          </div>
        </div>

        <div className={s.thinkPanel}>
          <div className={s.thinkTitle}>AI Analysis</div>
          {!thinking ? (
            <div className={s.thinkEmpty}>
              Make a move — the engine&apos;s search will be broken down here.
            </div>
          ) : (
            <>
              <div className={s.scoreTitle}>Estimated win probability (AI)</div>
              <div className={s.winTrack}>
                <div className={s.winFill} style={{ width: `${thinking.win_prob * 100}%` }} />
                <span className={s.winLabel}>{(thinking.win_prob * 100).toFixed(1)}%</span>
              </div>
              <div className={s.thinkStat}>
                <span className={s.k}>Engine</span><span className={s.v}>{thinking.engine}</span>
              </div>
              <div className={s.thinkStat}>
                <span className={s.k}>{thinking.search_label}</span>
                <span className={s.v}>{thinking.search_count.toLocaleString()}</span>
              </div>
              <div className={s.thinkStat}>
                <span className={s.k}>Compute time</span>
                <span className={s.v}>{thinking.elapsed_ms} ms</span>
              </div>
              {thinking.net_value !== undefined && (
                <div className={s.thinkStat}>
                  <span className={s.k}>Network value</span>
                  <span className={s.v}>
                    {thinking.net_value >= 0 ? "+" : ""}{thinking.net_value.toFixed(2)} ({thinking.weights})
                  </span>
                </div>
              )}
              <div className={s.scoreTitle}>Column preference</div>
              <div className={s.colbars}>
                {scores.map((sc, c) => (
                  <div className={s.colbarWrap} key={c}>
                    <div className={`${s.colbar} ${sc !== null && sc === maxScore ? s.colbarBest : ""}`}
                      style={{ height: `${sc === null ? 0 : (sc / maxScore) * 100}%` }} />
                    <span className={s.colbarLabel}>{c + 1}</span>
                  </div>
                ))}
              </div>
              <div className={s.evalLine}>{thinking.evaluation}</div>
            </>
          )}
        </div>
      </div>

      <div className={s.footer}>
        <span>Reinforcement Learning Lab · Game Play</span>
        <span>FastAPI · PyTorch · Next.js · djkimlab.com</span>
      </div>
    </div>
  );
}
