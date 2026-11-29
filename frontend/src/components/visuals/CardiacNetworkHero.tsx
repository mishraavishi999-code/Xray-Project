"use client";

import { useEffect, useRef } from "react";
import gsap from "gsap";
import { useReducedMotion } from "@/lib/use-reduced-motion";

const NETWORK_NODES = [
  { id: "age", label: "age / sex", x: 76, y: 78, r: 5 },
  { id: "cp", label: "cp", x: 168, y: 58, r: 6 },
  { id: "bp", label: "trestbps", x: 64, y: 158, r: 5 },
  { id: "chol", label: "chol", x: 112, y: 238, r: 5 },
  { id: "thalach", label: "thalach", x: 256, y: 82, r: 6 },
  { id: "oldpeak", label: "oldpeak", x: 292, y: 174, r: 6 },
  { id: "ca", label: "ca (fluoroscopy)", x: 214, y: 258, r: 7 },
  { id: "thal", label: "thal (perfusion)", x: 184, y: 158, r: 8 },
];

const NETWORK_EDGES: Array<[number, number]> = [
  [0, 1], [0, 2], [1, 4], [1, 7], [2, 3], [2, 7],
  [3, 6], [4, 5], [4, 7], [5, 6], [5, 7], [6, 7],
];

export function CardiacNetworkHero() {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    if (reducedMotion || !svgRef.current) return;
    const ctx = gsap.context(() => {
      gsap.from(".cardiac-edge", {
        strokeDashoffset: 120,
        opacity: 0.15,
        duration: 1.4,
        stagger: 0.06,
        ease: "power2.out",
      });
      gsap.to(".cardiac-core-pulse", {
        scale: 1.08,
        transformOrigin: "center",
        duration: 2.2,
        repeat: -1,
        yoyo: true,
        ease: "sine.inOut",
      });
    }, svgRef);

    return () => ctx.revert();
  }, [reducedMotion]);

  return (
    <div className="border border-[#1e314d] bg-[#091425] rounded-md p-5 space-y-4">
      <div className="flex items-center justify-between text-[11px] font-mono-num text-[#6c829f]">
        <span>FEATURE INTERACTION TOPOLOGY · UCI 13-PREDICTOR GRAPH</span>
        <span className="text-[#14b8a6]">CLEVELAND N=303</span>
      </div>

      <svg
        ref={svgRef}
        viewBox="0 0 360 310"
        className="w-full h-auto"
        role="img"
        aria-label="Stylized cardiac clinical feature interaction network and decorative waveform"
      >
        <defs>
          <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#14b8a6" stopOpacity="0.24" />
            <stop offset="100%" stopColor="#060d18" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Subtle Swiss coordinate grid */}
        {[60, 120, 180, 240, 300].map((x) => (
          <line key={`vx-${x}`} x1={x} y1="12" x2={x} y2="278" stroke="#11223a" strokeWidth="1" />
        ))}
        {[60, 120, 180, 240].map((y) => (
          <line key={`hy-${y}`} x1="16" y1={y} x2="344" y2={y} stroke="#11223a" strokeWidth="1" />
        ))}

        {/* Stylized anatomical chamber contour */}
        <path
          d="M180 42 C242 28, 304 80, 294 148 C286 206, 238 250, 180 274 C122 250, 74 206, 66 148 C56 80, 118 28, 180 42 Z"
          fill="url(#coreGlow)"
          stroke="#1e314d"
          strokeWidth="1.25"
        />

        {/* Vascular / predictor graph edges */}
        {NETWORK_EDGES.map(([a, b], idx) => {
          const n1 = NETWORK_NODES[a];
          const n2 = NETWORK_NODES[b];
          return (
            <line
              key={`edge-${idx}`}
              className="cardiac-edge"
              x1={n1.x}
              y1={n1.y}
              x2={n2.x}
              y2={n2.y}
              stroke={a === 6 || b === 6 || a === 7 || b === 7 ? "#14b8a6" : "#2d466b"}
              strokeOpacity={a === 7 || b === 7 ? 0.65 : 0.45}
              strokeWidth={a === 7 || b === 7 ? 1.5 : 1}
              strokeDasharray="120"
            />
          );
        })}

        {/* Feature nodes */}
        {NETWORK_NODES.map((node) => {
          const isMissingProne = node.id === "ca" || node.id === "thal";
          return (
            <g key={node.id}>
              <circle
                cx={node.x}
                cy={node.y}
                r={node.r + 4}
                fill={isMissingProne ? "rgba(224,108,100,0.14)" : "rgba(20,184,166,0.12)"}
                className={node.id === "thal" ? "cardiac-core-pulse" : undefined}
              />
              <circle
                cx={node.x}
                cy={node.y}
                r={node.r}
                fill={isMissingProne ? "#e06c64" : "#14b8a6"}
                stroke="#060d18"
                strokeWidth="1.5"
              />
              <text
                x={node.x + 10}
                y={node.y + 3}
                fill="#c6d3e3"
                fontSize="9.5"
                fontFamily="var(--font-mono), monospace"
              >
                {node.label}
              </text>
            </g>
          );
        })}

        {/* Decorative ECG-inspired signal strip at bottom */}
        <path
          className="ecg-trace-path"
          d="M 18 294 L 92 294 L 106 286 L 116 298 L 128 270 L 140 306 L 152 288 L 168 294 L 245 294 L 258 286 L 268 298 L 280 272 L 292 305 L 304 289 L 320 294 L 344 294"
          fill="none"
          stroke="#14b8a6"
          strokeWidth="1.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#1e314d] text-[11px] text-[#6c829f]">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#14b8a6]" /> Core clinical feature
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[#e06c64]" /> High external missingness
          </span>
        </div>
        <span className="italic">Decorative ECG-inspired motif — not patient ECG data</span>
      </div>
    </div>
  );
}
