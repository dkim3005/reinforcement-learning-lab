"use client";

import { useState, useRef, useCallback, useEffect, useMemo } from "react";

// ── Types ─────────────────────────────────────────────────────────────────────

interface EpisodeMetric {
  episode: number;
  reward: number;
  epsilon: number;
  loss: number;
  frames: number[][];
}

interface EnvMeta {
  name: string;
  obs_dim: number;
  act_dim: number;
  goal: string;
  reward_meaning: string;
  max_reward: number;
  solved_at: number;
  obs_labels: string[];
  action_labels: string[];
  description: string;
}

type AppStatus = "idle" | "training" | "done" | "error";

// ── InfoTip — hover/focus tooltip that explains a term ────────────────────────

function InfoTip({ children }: { children: React.ReactNode }) {
  return (
    <span className="infotip" tabIndex={0} role="note">
      <span className="infotip-icon" aria-hidden="true">
        ?
      </span>
      <span className="infotip-pop">{children}</span>
    </span>
  );
}

// ── SVG Chart ─────────────────────────────────────────────────────────────────

const PAD = { top: 22, right: 64, bottom: 38, left: 54 };

function toPoints(
  data: number[],
  min: number,
  max: number,
  W: number,
  H: number
): string {
  if (data.length < 2) return "";
  const range = max - min || 1;
  return data
    .map((v, i) => {
      const x = PAD.left + (i / (data.length - 1)) * (W - PAD.left - PAD.right);
      const y = PAD.top + (1 - (v - min) / range) * (H - PAD.top - PAD.bottom);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function GridLines({
  W,
  H,
  minVal,
  maxVal,
  tickCount = 6,
  color = "rgba(96,165,250,0.08)",
  labelColor = "#4a6070",
}: {
  W: number;
  H: number;
  minVal: number;
  maxVal: number;
  tickCount?: number;
  color?: string;
  labelColor?: string;
}) {
  const innerH = H - PAD.top - PAD.bottom;
  const innerW = W - PAD.left - PAD.right;
  const ticks = Array.from({ length: tickCount }, (_, i) => i / (tickCount - 1));

  return (
    <g>
      {ticks.map((t) => {
        const y = PAD.top + (1 - t) * innerH;
        const val = minVal + t * (maxVal - minVal);
        return (
          <g key={t}>
            <line
              x1={PAD.left}
              y1={y}
              x2={PAD.left + innerW}
              y2={y}
              stroke={color}
              strokeWidth={1}
            />
            <text
              x={PAD.left - 6}
              y={y + 4}
              fill={labelColor}
              fontSize={9}
              textAnchor="end"
              fontFamily="IBM Plex Mono, monospace"
            >
              {val.toFixed(0)}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function RewardChart({
  data,
  envMeta,
}: {
  data: EpisodeMetric[];
  envMeta: EnvMeta | null;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [dims, setDims] = useState({ W: 800, H: 300 });

  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const e = entries[0];
      if (e) setDims({ W: e.contentRect.width, H: 300 });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { W, H } = dims;

  if (data.length === 0) {
    return (
      <div className="chart-empty">
        <div className="chart-empty-title">AWAITING TRAINING DATA</div>
        <div className="chart-empty-sub">
          Press Start — each completed episode plots one point here.
        </div>
      </div>
    );
  }

  const rewards = data.map((d) => d.reward);
  const epsilons = data.map((d) => d.epsilon);
  const solvedAt = envMeta?.solved_at ?? null;

  // Reward axis includes the target line so the goal is always visible.
  const candidates = solvedAt !== null ? [...rewards, solvedAt] : rewards;
  let lo = Math.min(...candidates);
  let hi = Math.max(...candidates);
  if (lo === hi) {
    lo -= 1;
    hi += 1;
  }
  const pad = (hi - lo) * 0.12;
  const rMin = lo - pad;
  const rMax = hi + pad;

  const rewardPts = toPoints(rewards, rMin, rMax, W, H);
  const epsilonPts = toPoints(epsilons, 0, 1, W, H);

  const innerW = W - PAD.left - PAD.right;
  const innerH = H - PAD.top - PAD.bottom;
  const xTicks = 6;
  const xTickVals = Array.from({ length: xTicks }, (_, i) =>
    Math.round((i / (xTicks - 1)) * Math.max(1, data.length - 1))
  );

  const targetY =
    solvedAt !== null
      ? PAD.top + (1 - (solvedAt - rMin) / (rMax - rMin)) * innerH
      : null;

  return (
    <svg
      ref={svgRef}
      className="chart-svg"
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      preserveAspectRatio="none"
    >
      <GridLines W={W} H={H} minVal={rMin} maxVal={rMax} tickCount={6} />

      {/* X-axis episode ticks */}
      {xTickVals.map((ep) => {
        const x =
          data.length <= 1
            ? PAD.left
            : PAD.left + (ep / (data.length - 1)) * innerW;
        return (
          <g key={ep}>
            <line
              x1={x}
              y1={H - PAD.bottom}
              x2={x}
              y2={H - PAD.bottom + 4}
              stroke="rgba(96,165,250,0.25)"
              strokeWidth={1}
            />
            <text
              x={x}
              y={H - PAD.bottom + 14}
              fill="#4a6070"
              fontSize={9}
              textAnchor="middle"
              fontFamily="IBM Plex Mono, monospace"
            >
              {ep + 1}
            </text>
          </g>
        );
      })}

      <text
        x={PAD.left + innerW / 2}
        y={H - 2}
        fill="#4a6070"
        fontSize={9}
        textAnchor="middle"
        fontFamily="IBM Plex Mono, monospace"
      >
        EPISODE (one full attempt)
      </text>

      {/* Right axis = epsilon scale 0–1 */}
      {[0, 0.5, 1].map((t) => (
        <text
          key={t}
          x={W - PAD.right + 8}
          y={PAD.top + (1 - t) * innerH + 4}
          fill="#5a4a2a"
          fontSize={9}
          textAnchor="start"
          fontFamily="IBM Plex Mono, monospace"
        >
          {t.toFixed(1)}
        </text>
      ))}

      {/* Target / "solved" line */}
      {targetY !== null && (
        <g>
          <line
            x1={PAD.left}
            y1={targetY}
            x2={PAD.left + innerW}
            y2={targetY}
            stroke="#e2eaf4"
            strokeWidth={1}
            strokeOpacity={0.55}
            strokeDasharray="2 4"
          />
          <text
            x={PAD.left + innerW}
            y={Math.max(targetY - 5, PAD.top + 8)}
            fill="#9fb3c8"
            fontSize={9}
            textAnchor="end"
            fontFamily="IBM Plex Mono, monospace"
          >
            TARGET {solvedAt}
          </text>
        </g>
      )}

      {/* Epsilon polyline (amber, dashed) */}
      {epsilonPts && (
        <polyline
          points={epsilonPts}
          fill="none"
          stroke="#fbbf24"
          strokeWidth={1.5}
          strokeOpacity={0.65}
          strokeDasharray="4 3"
        />
      )}

      {/* Reward polyline (cyan) */}
      {rewardPts && (
        <>
          <defs>
            <linearGradient id="rFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.14" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
            </linearGradient>
          </defs>
          <polyline
            points={`${rewardPts} ${PAD.left + innerW},${H - PAD.bottom} ${PAD.left},${H - PAD.bottom}`}
            fill="url(#rFill)"
            stroke="none"
          />
          <polyline
            points={rewardPts}
            fill="none"
            stroke="#38bdf8"
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        </>
      )}

      {/* Latest data-point dot */}
      {(() => {
        const last = data[data.length - 1];
        const range = rMax - rMin || 1;
        const x = PAD.left + innerW;
        const y = PAD.top + (1 - (last.reward - rMin) / range) * innerH;
        return <circle cx={x} cy={y} r={4} fill="#38bdf8" opacity={0.9} />;
      })()}
    </svg>
  );
}

// ── Training-phase interpretation ─────────────────────────────────────────────

interface Phase {
  label: string;
  tone: string;
  headline: string;
  detail: string;
}

function computePhase(
  status: AppStatus,
  metrics: EpisodeMetric[],
  envMeta: EnvMeta | null
): Phase {
  if (status === "idle") {
    return {
      label: "Ready",
      tone: "idle",
      headline: "The agent knows nothing yet.",
      detail:
        "Choose an environment and hyperparameters, then press Start. The neural network begins with random weights — its very first moves are pure guesswork.",
    };
  }

  if (status === "error") {
    return {
      label: "Error",
      tone: "poor",
      headline: "Training could not run.",
      detail:
        "The browser could not reach the training backend. Make sure the Python API is running on port 9001.",
    };
  }

  const last = metrics[metrics.length - 1];
  const eps = last?.epsilon ?? 1;

  if (status === "training") {
    if (eps > 0.55) {
      return {
        label: "Exploring",
        tone: "explore",
        headline: "Mostly acting at random to map out the environment.",
        detail:
          "Epsilon is high, so the agent deliberately picks random actions instead of trusting its own predictions. Scores look low and noisy right now — that is expected: the agent cannot learn from situations it has never tried.",
      };
    }
    if (eps > 0.2) {
      return {
        label: "Learning",
        tone: "learn",
        headline: "Shifting from random exploration to its own policy.",
        detail:
          "Epsilon is decaying, so the agent increasingly acts on what the network has learned rather than guessing. This is usually where the reward curve starts to climb.",
      };
    }
    return {
      label: "Exploiting",
      tone: "exploit",
      headline: "Mostly following the strategy it has learned.",
      detail:
        "Epsilon is low — the agent now trusts its Q-value estimates. The reward curve from here reflects how good the learned policy actually is.",
    };
  }

  // status === "done"
  if (metrics.length === 0) {
    return {
      label: "Stopped",
      tone: "idle",
      headline: "Training ended before any episode finished.",
      detail: "Press Start to run a new session.",
    };
  }

  const recent = metrics.slice(-10);
  const avg = recent.reduce((s, m) => s + m.reward, 0) / recent.length;
  const best = metrics.reduce((m, x) => Math.max(m, x.reward), -Infinity);
  const early = metrics.slice(0, 10);
  const earlyAvg = early.reduce((s, m) => s + m.reward, 0) / early.length;
  const target = envMeta?.solved_at ?? null;

  if (target !== null && avg >= target) {
    return {
      label: "Solved",
      tone: "good",
      headline: "The agent consistently reaches the target.",
      detail: `Its last 10 episodes averaged ${avg.toFixed(0)}, at or above the target of ${target}. The network learned a policy that reliably controls the environment.`,
    };
  }
  if (target !== null && best >= target) {
    return {
      label: "Almost",
      tone: "ok",
      headline: "The agent reached the target — but not consistently.",
      detail: `Its best episode hit ${best.toFixed(0)} (target ${target}), yet the last-10 average is only ${avg.toFixed(0)}. Try more episodes, or a lower learning rate for steadier results.`,
    };
  }
  if (avg > earlyAvg + Math.abs(earlyAvg) * 0.15 + 1) {
    return {
      label: "Improved",
      tone: "ok",
      headline: "Clear learning progress, though the task is not solved.",
      detail: `Average score rose from ${earlyAvg.toFixed(0)} (first 10 episodes) to ${avg.toFixed(0)} (last 10). More episodes or a larger network may push it further.`,
    };
  }
  return {
    label: "Struggled",
    tone: "poor",
    headline: "The agent did not learn much this run.",
    detail:
      "Scores stayed flat. Reinforcement learning is sensitive to hyperparameters — try a different learning rate, a larger hidden size, or more episodes.",
  };
}

// ── How-it-works content ──────────────────────────────────────────────────────

const CONCEPTS = [
  {
    n: "01",
    title: "The trial-and-error loop",
    body: "At each step the agent observes the environment's state, chooses an action, and receives a reward plus the next state. RL is the search for an action-picking rule — a policy — that maximises total reward. There are no labelled answers, only this feedback.",
  },
  {
    n: "02",
    title: "Q-values — scoring each action",
    body: "A neural network maps the current state to one number per action: the Q-value, its estimate of the total future reward that action leads to. The agent simply picks the action with the highest Q-value.",
  },
  {
    n: "03",
    title: "Exploration vs. exploitation",
    body: "An agent that always picks its current best guess never discovers anything better. Epsilon (ε) is the chance of acting randomly — it starts at 1.0 (fully random) and decays to 0.05, so the agent explores early and exploits later.",
  },
  {
    n: "04",
    title: "Experience replay",
    body: "Every transition (state, action, reward, next state) is saved to a 20,000-slot memory buffer. Training samples random batches from it, which breaks the correlation between consecutive steps and lets each experience teach the network many times.",
  },
  {
    n: "05",
    title: "Target network",
    body: "Learning targets come from a frozen copy of the network, re-synced only every 10 episodes. Without it the network would chase a target that shifts every step — like aiming at your own reflection — and training would diverge.",
  },
  {
    n: "06",
    title: "The Bellman update",
    body: "Each step nudges the prediction toward reward + γ × (best Q-value of the next state), where γ = 0.99 discounts future reward. Repeated across millions of steps, this temporal-difference update flows reward back onto the actions that earned it.",
  },
];

const PIPELINE = [
  {
    stage: "Browser",
    tech: "Next.js · React",
    desc: "Renders the controls and the live SVG chart, and opens one WebSocket per run.",
  },
  {
    stage: "API",
    tech: "FastAPI",
    desc: "Takes the run config, starts a training session, and streams every episode's metrics.",
  },
  {
    stage: "Trainer",
    tech: "PyTorch",
    desc: "A background thread runs the DQN training loop episode by episode.",
  },
  {
    stage: "Environment",
    tech: "Gymnasium",
    desc: "Simulates the physics and returns a reward + next state on every step.",
  },
];

function HowItWorks() {
  return (
    <section className="panel learn-panel">
      <div className="panel-head">
        <h2>How This Agent Learns</h2>
        <span className="panel-head-note">Deep Q-Network (DQN)</span>
      </div>
      <div className="panel-body">
        <p className="learn-intro">
          Deep Q-Networks were introduced by DeepMind in 2015 to play Atari
          games from raw pixels. This project applies the same algorithm to
          classic control tasks. Six ideas make it work:
        </p>

        <div className="concept-grid">
          {CONCEPTS.map((c) => (
            <article key={c.n} className="concept-card">
              <div className="concept-n">{c.n}</div>
              <h3>{c.title}</h3>
              <p>{c.body}</p>
            </article>
          ))}
        </div>

        <div className="pipeline-head">
          <h3>System architecture</h3>
          <span>
            metrics stream back the other way — Trainer → API → WebSocket →
            Browser
          </span>
        </div>
        <div className="pipeline">
          {PIPELINE.map((p, i) => (
            <div key={p.stage} className="pipeline-stage">
              <div className="pipeline-card">
                <div className="pipeline-stage-name">{p.stage}</div>
                <div className="pipeline-tech">{p.tech}</div>
                <p>{p.desc}</p>
              </div>
              {i < PIPELINE.length - 1 && (
                <div className="pipeline-arrow" aria-hidden="true">
                  →
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

// ── Agent viewport — draws the live environment state ────────────────────────

function CartPoleScene({ frame }: { frame: number[] }) {
  const x = frame[0] ?? 0;
  const theta = frame[2] ?? 0;
  const W = 480;
  const H = 280;
  const groundY = 222;
  const cx = 240 + Math.max(-1.3, Math.min(1.3, x / 2.6)) * 198;
  const pivotY = groundY - 30;
  const L = 100;
  const tipX = cx + L * Math.sin(theta);
  const tipY = pivotY - L * Math.cos(theta);
  const tilt = Math.abs(theta) * (180 / Math.PI);
  const danger = Math.abs(theta) > 0.2095 || Math.abs(x) > 2.4;
  const poleColor = danger ? "#f87171" : "#fbbf24";

  return (
    <svg className="agent-svg" viewBox={`0 0 ${W} ${H}`}>
      <line
        x1={28}
        y1={groundY}
        x2={W - 28}
        y2={groundY}
        stroke="rgba(96,165,250,0.3)"
        strokeWidth={2}
      />
      {[-2.4, 2.4].map((lx) => {
        const px = 240 + (lx / 2.6) * 198;
        return (
          <line
            key={lx}
            x1={px}
            y1={groundY - 9}
            x2={px}
            y2={groundY + 9}
            stroke="rgba(248,113,113,0.55)"
            strokeWidth={2}
          />
        );
      })}
      <rect
        x={cx - 30}
        y={groundY - 30}
        width={60}
        height={28}
        rx={4}
        fill="#1f3347"
        stroke="#38bdf8"
        strokeWidth={1.5}
      />
      <circle cx={cx - 16} cy={groundY} r={5} fill="#38bdf8" />
      <circle cx={cx + 16} cy={groundY} r={5} fill="#38bdf8" />
      <line
        x1={cx}
        y1={pivotY}
        x2={tipX}
        y2={tipY}
        stroke={poleColor}
        strokeWidth={8}
        strokeLinecap="round"
      />
      <circle cx={cx} cy={pivotY} r={5} fill="#e2eaf4" />
      <circle cx={tipX} cy={tipY} r={6} fill={poleColor} />
      <text
        x={W - 16}
        y={26}
        fill={danger ? "#f87171" : "#6b8499"}
        fontSize={11}
        textAnchor="end"
        fontFamily="IBM Plex Mono, monospace"
      >
        tilt {tilt.toFixed(1)}° {danger ? "· falling" : ""}
      </text>
    </svg>
  );
}

function AcrobotScene({ frame }: { frame: number[] }) {
  const c1 = frame[0] ?? 1;
  const s1 = frame[1] ?? 0;
  const c2 = frame[2] ?? 1;
  const s2 = frame[3] ?? 0;
  const t1 = Math.atan2(s1, c1);
  const t2 = Math.atan2(s2, c2);
  const W = 320;
  const H = 320;
  const px = 160;
  const py = 162;
  const L = 60;
  const ex = px + L * Math.sin(t1);
  const ey = py + L * Math.cos(t1);
  const tx = ex + L * Math.sin(t1 + t2);
  const ty = ey + L * Math.cos(t1 + t2);
  const reached = -Math.cos(t1) - Math.cos(t1 + t2) > 1.0;
  const goalY = py - L;
  const linkColor = reached ? "#22c55e" : "#38bdf8";

  return (
    <svg className="agent-svg" viewBox={`0 0 ${W} ${H}`}>
      <line
        x1={26}
        y1={goalY}
        x2={W - 26}
        y2={goalY}
        stroke={reached ? "#22c55e" : "rgba(226,234,244,0.38)"}
        strokeWidth={1.5}
        strokeDasharray="4 4"
      />
      <text
        x={W - 26}
        y={goalY - 6}
        fill={reached ? "#22c55e" : "#6b8499"}
        fontSize={10}
        textAnchor="end"
        fontFamily="IBM Plex Mono, monospace"
      >
        {reached ? "GOAL REACHED" : "GOAL HEIGHT"}
      </text>
      <line
        x1={px}
        y1={py}
        x2={ex}
        y2={ey}
        stroke={linkColor}
        strokeWidth={7}
        strokeLinecap="round"
      />
      <line
        x1={ex}
        y1={ey}
        x2={tx}
        y2={ty}
        stroke={linkColor}
        strokeWidth={7}
        strokeLinecap="round"
        strokeOpacity={0.82}
      />
      <circle cx={px} cy={py} r={6} fill="#e2eaf4" />
      <circle cx={ex} cy={ey} r={5} fill="#9fb3c8" />
      <circle cx={tx} cy={ty} r={6} fill={linkColor} />
    </svg>
  );
}

function AgentPanel({
  metrics,
  env,
}: {
  metrics: EpisodeMetric[];
  env: string;
}) {
  const [selEp, setSelEp] = useState(1);
  const [follow, setFollow] = useState(true);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [frameIdx, setFrameIdx] = useState(0);

  const total = metrics.length;

  // Reset playback state whenever a fresh run clears the metrics.
  useEffect(() => {
    if (total === 0) {
      setFollow(true);
      setSelEp(1);
    }
  }, [total]);

  // Follow the newest episode until the user scrubs the slider.
  useEffect(() => {
    if (follow && total > 0) setSelEp(total);
  }, [follow, total]);

  const epData = metrics[selEp - 1];
  const frames = epData?.frames ?? [];

  // Restart the clip when the selected episode changes.
  useEffect(() => {
    setFrameIdx(0);
  }, [selEp]);

  // Animation clock — loops the selected episode's frames.
  useEffect(() => {
    if (!playing || frames.length < 2) return;
    const id = setInterval(
      () => setFrameIdx((i) => (i + 1) % frames.length),
      44 / speed
    );
    return () => clearInterval(id);
  }, [playing, frames.length, speed]);

  const hasData = total > 0 && frames.length > 0;
  const frame = hasData
    ? frames[Math.min(frameIdx, frames.length - 1)]
    : null;

  return (
    <section className="panel agent-panel">
      <div className="panel-head">
        <h2>Agent View — {env}</h2>
        <span className="panel-head-note">
          {hasData
            ? `episode ${selEp} of ${total}`
            : "press Start to record a run"}
        </span>
      </div>
      <div className="panel-body">
        <div className="agent-stage">
          {hasData && frame ? (
            env === "Acrobot-v1" ? (
              <AcrobotScene frame={frame} />
            ) : (
              <CartPoleScene frame={frame} />
            )
          ) : (
            <div className="agent-empty">
              <div className="agent-empty-title">NO EPISODE TO REPLAY YET</div>
              <div className="agent-empty-sub">
                Once an episode finishes, replay it here and watch the agent
                act step by step — exactly what it sees turned into motion.
              </div>
            </div>
          )}
        </div>

        {hasData && (
          <>
            <div className="agent-readout">
              <span>
                Episode <strong>{selEp}</strong>
              </span>
              <span>
                Scored{" "}
                <strong className="agent-score">
                  {epData ? epData.reward.toFixed(0) : "—"}
                </strong>
              </span>
              <span className="agent-step">
                step {Math.min(frameIdx + 1, frames.length)} / {frames.length}
              </span>
            </div>

            <div className="agent-progress">
              <div
                className="agent-progress-fill"
                style={{
                  width: `${
                    frames.length > 1
                      ? (frameIdx / (frames.length - 1)) * 100
                      : 0
                  }%`,
                }}
              />
            </div>

            <div className="agent-controls">
              <button
                className="agent-btn"
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? "Pause" : "Play"}
              </button>
              <div className="agent-scrub">
                <label htmlFor="ep-scrub">Episode</label>
                <input
                  id="ep-scrub"
                  type="range"
                  min={1}
                  max={total}
                  value={selEp}
                  onChange={(e) => {
                    setFollow(false);
                    setSelEp(Number(e.target.value));
                  }}
                  className="ctrl-range"
                />
              </div>
              <button
                className={`agent-btn ${follow ? "active" : ""}`}
                onClick={() => setFollow(true)}
                disabled={follow}
                title="Jump back to the most recent episode"
              >
                Latest
              </button>
              <select
                className="agent-speed"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                aria-label="Playback speed"
              >
                <option value={0.5}>0.5×</option>
                <option value={1}>1×</option>
                <option value={2}>2×</option>
              </select>
            </div>

            <p className="agent-caption">
              Drag the <strong>Episode</strong> slider to compare a clumsy
              early attempt with a confident later one — the same network,
              thousands of gradient steps apart.
            </p>
          </>
        )}
      </div>
    </section>
  );
}

// ── Main Page ─────────────────────────────────────────────────────────────────

export default function Home() {
  // Config state
  const [env, setEnv] = useState("CartPole-v1");
  const [episodes, setEpisodes] = useState(300);
  const [hidden, setHidden] = useState(128);
  const [lr, setLr] = useState("0.001");

  // Runtime state
  const [status, setStatus] = useState<AppStatus>("idle");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<EpisodeMetric[]>([]);
  const [errorMsg, setErrorMsg] = useState("");
  const [envList, setEnvList] = useState<EnvMeta[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const stopRequestedRef = useRef(false);

  // Load environment metadata once.
  useEffect(() => {
    fetch("/api/envs")
      .then((r) => r.json())
      .then((d: EnvMeta[]) => setEnvList(d))
      .catch(() => {
        /* metadata is optional; UI degrades gracefully */
      });
  }, []);

  // Cleanup WebSocket on unmount.
  useEffect(() => {
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const envMeta = useMemo(
    () => envList.find((e) => e.name === env) ?? null,
    [envList, env]
  );

  // Derived live metrics.
  const last = metrics[metrics.length - 1];
  const currentEp = last?.episode ?? 0;
  const currentEpsilon = last?.epsilon ?? 1;
  const currentLoss = last?.loss ?? 0;
  const bestReward = useMemo(
    () =>
      metrics.length
        ? metrics.reduce((m, x) => Math.max(m, x.reward), -Infinity)
        : null,
    [metrics]
  );

  const phase = useMemo(
    () => computePhase(status, metrics, envMeta),
    [status, metrics, envMeta]
  );

  const connectWs = useCallback((sid: string) => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/train/${sid}`);
    wsRef.current = ws;

    ws.onmessage = (evt) => {
      try {
        const msg: EpisodeMetric = JSON.parse(evt.data);
        setMetrics((prev) => [...prev, msg]);
      } catch {
        // ignore malformed
      }
    };

    ws.onclose = () => {
      if (!stopRequestedRef.current) {
        setStatus("done");
      }
    };

    ws.onerror = () => {
      setStatus("error");
      setErrorMsg("WebSocket connection failed");
    };
  }, []);

  const handleStart = useCallback(async () => {
    stopRequestedRef.current = false;
    setMetrics([]);
    setErrorMsg("");
    setStatus("training");

    try {
      const params = new URLSearchParams({
        episodes: String(episodes),
        lr,
        hidden: String(hidden),
        env,
      });
      const res = await fetch(`/api/train/start?${params}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const sid: string = data.session_id;
      setSessionId(sid);
      connectWs(sid);
    } catch (err) {
      setStatus("error");
      setErrorMsg(err instanceof Error ? err.message : "Failed to start");
    }
  }, [env, episodes, hidden, lr, connectWs]);

  const handleStop = useCallback(async () => {
    stopRequestedRef.current = true;
    wsRef.current?.close();
    if (sessionId) {
      try {
        await fetch(`/api/train/${sessionId}/stop`, { method: "POST" });
      } catch {
        // best-effort
      }
    }
    setStatus("idle");
  }, [sessionId]);

  const isTraining = status === "training";
  const progressPct =
    isTraining && episodes > 0
      ? Math.min(100, (currentEp / episodes) * 100)
      : 0;

  return (
    <>
      {/* ── Header ── */}
      <header className="app-header">
        <div className="app-header-title">
          <div>
            <div className="eyebrow">Deep Reinforcement Learning · Portfolio</div>
            <h1>RL Agent Playground</h1>
          </div>
        </div>
        <div className="header-badge">DQN · PyTorch · Live WebSocket stream</div>
      </header>

      <main className="app-shell">
        {/* ── Intro ── */}
        <section className="intro">
          <p>
            <strong>Watch a neural network learn from scratch.</strong> The
            agent below starts knowing nothing — it controls a physics
            simulation by trial and error and, episode after episode, discovers
            a strategy on its own. No demonstrations, no labelled data, only
            reward.
          </p>
          <p className="intro-hint">
            Hover any <span className="infotip-inline">?</span> icon for a plain
            definition. Press <strong>Start</strong>, then use the{" "}
            <strong>Agent View</strong> to replay any episode and watch a clumsy
            first try turn into a confident one.
          </p>
        </section>

        <div className="workspace">
          {/* ── Control Panel ── */}
          <aside className="panel">
            <div className="panel-head">
              <h2>Control Panel</h2>
              <span className={`status-badge ${status}`}>
                <span className={`pulse-dot ${isTraining ? "active" : ""}`} />
                {status.toUpperCase()}
              </span>
            </div>
            <div className="panel-body">
              <div className="ctrl-stack">
                {/* Environment */}
                <div className="ctrl-row">
                  <label htmlFor="env-select">
                    Environment
                    <InfoTip>
                      The simulated world the agent learns to control. Each one
                      defines what the agent can see, what it can do, and how
                      reward is earned.
                    </InfoTip>
                  </label>
                  <select
                    id="env-select"
                    className="ctrl-select"
                    value={env}
                    onChange={(e) => setEnv(e.target.value)}
                    disabled={isTraining}
                  >
                    <option value="CartPole-v1">CartPole-v1</option>
                    <option value="Acrobot-v1">Acrobot-v1</option>
                  </select>
                </div>

                {/* Episodes */}
                <div className="ctrl-row">
                  <label htmlFor="ep-range">
                    Episodes
                    <InfoTip>
                      One episode is a full attempt — from reset until the agent
                      fails or the task ends. More episodes mean more practice,
                      but a longer run.
                    </InfoTip>
                  </label>
                  <div className="ctrl-range-row">
                    <input
                      id="ep-range"
                      type="range"
                      min={100}
                      max={500}
                      step={50}
                      value={episodes}
                      onChange={(e) => setEpisodes(Number(e.target.value))}
                      disabled={isTraining}
                      className="ctrl-range"
                    />
                    <span className="ctrl-range-val">{episodes}</span>
                  </div>
                </div>

                {/* Hidden size */}
                <div className="ctrl-row">
                  <label htmlFor="hidden-select">
                    Hidden Size
                    <InfoTip>
                      The width of the neural network's hidden layers. Larger
                      networks can represent more complex strategies, but train
                      slower and can overfit.
                    </InfoTip>
                  </label>
                  <select
                    id="hidden-select"
                    className="ctrl-select"
                    value={hidden}
                    onChange={(e) => setHidden(Number(e.target.value))}
                    disabled={isTraining}
                  >
                    <option value={64}>64</option>
                    <option value={128}>128</option>
                    <option value={256}>256</option>
                  </select>
                </div>

                {/* Learning Rate */}
                <div className="ctrl-row">
                  <label htmlFor="lr-select">
                    Learning Rate
                    <InfoTip>
                      How big a step the network takes when correcting its
                      predictions. Too high overshoots and destabilises; too low
                      learns very slowly.
                    </InfoTip>
                  </label>
                  <select
                    id="lr-select"
                    className="ctrl-select"
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    disabled={isTraining}
                  >
                    <option value="0.0001">0.0001 — cautious</option>
                    <option value="0.001">0.001 — balanced</option>
                    <option value="0.01">0.01 — aggressive</option>
                  </select>
                </div>

                <div className="divider" />

                {/* Buttons */}
                <div className="btn-row">
                  <button
                    className="btn btn-primary"
                    onClick={handleStart}
                    disabled={isTraining}
                  >
                    {isTraining ? "Training…" : "Start"}
                  </button>
                  <button
                    className="btn btn-danger"
                    onClick={handleStop}
                    disabled={!isTraining}
                  >
                    Stop
                  </button>
                </div>

                {/* Error */}
                {status === "error" && (
                  <div className="ctrl-error">ERROR: {errorMsg}</div>
                )}

                {/* Objective */}
                {envMeta && (
                  <>
                    <div className="divider" />
                    <div className="objective">
                      <div className="objective-head">
                        Objective
                        <InfoTip>
                          What the agent is trying to achieve in this
                          environment, and how its score is calculated.
                        </InfoTip>
                      </div>
                      <p className="objective-goal">{envMeta.goal}</p>
                      <p className="objective-reward">
                        {envMeta.reward_meaning}
                      </p>
                      <div className="objective-io">
                        <div>
                          <span className="io-key">Agent sees</span>
                          <span className="io-val">
                            {envMeta.obs_dim} numbers —{" "}
                            {envMeta.obs_labels.join(", ").toLowerCase()}
                          </span>
                        </div>
                        <div>
                          <span className="io-key">Agent can</span>
                          <span className="io-val">
                            {envMeta.action_labels.join(" · ")}
                          </span>
                        </div>
                      </div>
                    </div>
                  </>
                )}

                {/* Session info */}
                {sessionId && (
                  <>
                    <div className="divider" />
                    <div className="session-info">
                      <span className="session-key">SESSION</span>
                      <br />
                      {sessionId}
                    </div>
                  </>
                )}
              </div>
            </div>
          </aside>

          <div className="main-col">
            {/* ── Agent View ── */}
            <AgentPanel metrics={metrics} env={env} />

            {/* ── Live Chart ── */}
            <section className="panel chart-panel">
            <div className="panel-head">
              <h2>Live Training — {env}</h2>
              {isTraining && (
                <span className="streaming-tag">
                  <span className="pulse-dot active" />
                  STREAMING
                </span>
              )}
            </div>

            <div className="panel-body chart-panel-body">
              {/* Phase interpretation banner */}
              <div className={`phase-banner ${phase.tone}`}>
                <div className="phase-label">{phase.label}</div>
                <div className="phase-text">
                  <strong>{phase.headline}</strong>
                  <span>{phase.detail}</span>
                </div>
              </div>

              {/* Progress bar while training */}
              {isTraining && (
                <div className="progress-wrap">
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                  <span className="progress-label">
                    {currentEp} / {episodes} episodes
                  </span>
                </div>
              )}

              {/* Metric strip */}
              <div className="metric-strip">
                <div className="metric-card">
                  <div className="label">
                    Episode
                    <InfoTip>
                      How many full attempts the agent has completed in this
                      run.
                    </InfoTip>
                  </div>
                  <span className="value cyan">
                    {currentEp > 0 ? currentEp : "—"}
                  </span>
                </div>
                <div className="metric-card">
                  <div className="label">
                    Best Reward
                    <InfoTip>
                      The highest score reached in any single episode — the
                      agent's personal best so far.
                    </InfoTip>
                  </div>
                  <span className="value green">
                    {bestReward !== null ? bestReward.toFixed(0) : "—"}
                  </span>
                </div>
                <div className="metric-card">
                  <div className="label">
                    Epsilon (ε)
                    <InfoTip>
                      The probability the agent acts randomly instead of using
                      what it learned. Starts at 1.0 (fully random) and decays
                      toward 0.05.
                    </InfoTip>
                  </div>
                  <span className="value amber">
                    {currentEpsilon.toFixed(3)}
                  </span>
                </div>
                <div className="metric-card">
                  <div className="label">
                    Loss
                    <InfoTip>
                      How wrong the network's reward predictions were this
                      episode. It often rises before it falls — normal as the
                      agent meets new situations.
                    </InfoTip>
                  </div>
                  <span className="value">
                    {currentLoss > 0 ? currentLoss.toFixed(4) : "—"}
                  </span>
                </div>
              </div>

              {/* Chart */}
              <div className="chart-wrap">
                <RewardChart data={metrics} envMeta={envMeta} />
              </div>
              <div className="chart-legend">
                <span>
                  <span className="legend-dot cyan" />
                  Reward — score per episode
                </span>
                <span>
                  <span className="legend-dot amber" />
                  Epsilon — random-action rate (0–1)
                </span>
                <span>
                  <span className="legend-line" />
                  Target — counts as solved
                </span>
                {metrics.length > 0 && (
                  <span className="legend-count">
                    {metrics.length} episodes recorded
                  </span>
                )}
              </div>
              <p className="chart-caption">
                A healthy run shows the cyan reward line climbing toward the
                target as the amber epsilon line falls — the agent earns more
                while relying less on random luck.
              </p>
            </div>
            </section>
          </div>
        </div>

        {/* ── How it works ── */}
        <HowItWorks />

        {/* ── Footer ── */}
        <footer className="app-footer">
          <span>
            RL Agent Playground — a real-time deep reinforcement learning demo.
          </span>
          <span className="footer-stack">
            PyTorch · Gymnasium · FastAPI · WebSockets · Next.js · TypeScript
          </span>
        </footer>
      </main>
    </>
  );
}
