"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Nav() {
  const path = usePathname();
  return (
    <div className="lab-nav">
      <span className="lab-brand">◗ Reinforcement Learning Lab</span>
      <Link href="/" className={path === "/" ? "active" : ""}>
        Control Tasks
      </Link>
      <Link href="/game" className={path === "/game" ? "active" : ""}>
        Game Play
      </Link>
    </div>
  );
}
