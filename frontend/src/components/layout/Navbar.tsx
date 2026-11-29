"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, X } from "lucide-react";
import { useState } from "react";
import { cn } from "@/lib/utils";

const NAV_LINKS = [
  { href: "/", label: "Overview" },
  { href: "/predict", label: "Predict" },
  { href: "/models", label: "Models" },
  { href: "/compare", label: "Compare" },
  { href: "/research", label: "Research" },
  { href: "/methodology", label: "Methodology" },
  { href: "/about", label: "About" },
];

export function Navbar() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);

  return (
    <header className="sticky top-0 z-40 border-b border-[#1e314d] bg-[#060d18]/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-3 focus-visible:outline-2 focus-visible:outline-[#2dd4bf]">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <rect x="1.5" y="1.5" width="21" height="21" rx="3" stroke="#1e314d" strokeWidth="1.5" />
            <path d="M4 13h3.5l2-5 3 9 2.2-4H20" stroke="#14b8a6" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <div>
            <span className="text-sm font-semibold tracking-tight text-[#edf2f7]">CardioLens AI</span>
            <span className="ml-2 hidden sm:inline font-mono-num text-[11px] text-[#6c829f]">RESEARCH v2.0</span>
          </div>
        </Link>

        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1">
          {NAV_LINKS.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "px-3 py-1.5 text-xs font-medium rounded transition-colors",
                  active
                    ? "bg-[#122035] text-[#2dd4bf] border border-[#2d466b]"
                    : "text-[#9fb0c7] hover:text-[#edf2f7] hover:bg-[#0c1626]"
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          aria-label="Toggle navigation menu"
          className="md:hidden p-2 rounded border border-[#1e314d] text-[#9fb0c7] hover:text-[#edf2f7]"
        >
          {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
        </button>
      </div>

      {open ? (
        <nav aria-label="Mobile navigation" className="md:hidden border-t border-[#1e314d] bg-[#081221] px-4 py-3 space-y-1">
          {NAV_LINKS.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setOpen(false)}
                className={cn(
                  "block px-3 py-2 text-sm rounded",
                  active ? "bg-[#122035] text-[#2dd4bf]" : "text-[#9fb0c7] hover:text-[#edf2f7]"
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
      ) : null}
    </header>
  );
}
