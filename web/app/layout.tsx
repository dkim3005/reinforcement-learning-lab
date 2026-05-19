import type { Metadata } from "next";
import "./globals.css";
import Nav from "../components/Nav";

export const metadata: Metadata = {
  title: "Reinforcement Learning Lab",
  description:
    "Two reinforcement-learning workbenches — a DQN agent learning Gymnasium control tasks, and a Connect-4 arena of minimax, MCTS and AlphaZero-style engines.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <head />
      <body>
        <Nav />
        {children}
      </body>
    </html>
  );
}
