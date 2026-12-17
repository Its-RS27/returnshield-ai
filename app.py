import csv
import html
import io
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_advisor import (
    estimate_custom_scenario,
    generate_floor_brief,
    triage_return_note,
)
from ie_engine import (
    DATA_FILE as DEFAULT_CSV_PATH,
    DEFAULT_PILOT_ASSUMPTIONS,
    DEFAULT_WORKERS,
    STATIONS,
    calculate_arrival_rate,
    load_returns_data,
    minimum_staffing_for_pressure,
    optimize_staffing,
    simulate_returnshield_interventions,
)


DISPOSITIONS = ("Restock", "Refurbish", "Liquidate", "Scrap")
MIN_VOLUME_MULTIPLIER = 1.0
MAX_VOLUME_MULTIPLIER = 10.0
VOLUME_MULTIPLIER_STEP = 0.1
WORKER_SLIDER_KEYS = {
    station: f"workers_{station.lower()}" for station in STATIONS
}
SCENARIO_PRESETS = {
    "Normal Day (1.0x)": {
        "volume_multiplier": 1.0,
        "workers": dict(DEFAULT_WORKERS),
    },
    "Diwali Mega Sale (5.5x)": {
        "volume_multiplier": 5.5,
        "workers": dict(DEFAULT_WORKERS),
    },
    "COD Fashion Wave (3.8x)": {
        "volume_multiplier": 3.8,
        "workers": {
            "Receiving": 2,
            "Inspection": 3,
            "Refurbish": 3,
            "Dispatch": 2,
        },
    },
    "Staff Shortage (-30%)": {
        "volume_multiplier": 2.5,
        "workers": {station: 2 for station in STATIONS},
    },
}
PILLAR_STATE_KEYS = {
    1: "pillar_1_zero_3d",
    2: "pillar_2_upi_lock",
    3: "pillar_3_festive_lock",
    4: "pillar_4_dark_store",
    5: "pillar_5_b2b_transfer",
}

WAREHOUSE_SIMULATION_HTML = """
<div class="telemetry-shell">
  <div class="telemetry-header">
    <div class="telemetry-title-group">
      <div class="telemetry-title">Live Floor Telemetry</div>
      <div class="telemetry-subtitle">Pixel-art digital twin of the return flow</div>
    </div>
    <div class="live-pill">
      <span class="live-dot"></span>
      <span>LIVE</span>
      <span class="live-sep">&middot;</span>
      <span id="live-rate-readout">0.00 boxes/hr</span>
    </div>
  </div>
  <div class="telemetry-stage">
    <canvas
      id="warehouse-floor-canvas"
      width="1120"
      height="360"
      role="img"
      aria-label="Animated pixel-art return flow across four warehouse stations."
    ></canvas>
  </div>
  <div class="telemetry-legend">
    <span class="legend-item">
      <span class="swatch swatch-red"></span>
      <span>Overload &ge; 85%</span>
    </span>
    <span class="legend-item">
      <span class="swatch swatch-green"></span>
      <span>Pillar 4 fast-track</span>
    </span>
    <span class="legend-item">
      <span class="swatch swatch-amber"></span>
      <span>Queued box</span>
    </span>
  </div>
</div>
"""

WAREHOUSE_SIMULATION_CSS = """
.telemetry-shell {
  width: 100%;
  box-sizing: border-box;
  background: #11151C;
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 14px;
  padding: 14px 16px 12px 16px;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
  color: #F8FAFC;
}
.telemetry-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 10px;
  flex-wrap: wrap;
}
.telemetry-title {
  font-size: 15px;
  font-weight: 650;
  letter-spacing: -0.015em;
  color: #F8FAFC;
  line-height: 1.25;
}
.telemetry-subtitle {
  font-size: 12px;
  color: #8B95A5;
  margin-top: 2px;
}
.live-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(16, 185, 129, 0.10);
  border: 1px solid rgba(16, 185, 129, 0.28);
  color: #34D399;
  font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, monospace;
  font-size: 11px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.live-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #10B981;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
  animation: rsPulseDot 1.6s ease-in-out infinite;
}
.live-sep { opacity: 0.5; }
@keyframes rsPulseDot {
  0%, 100% { opacity: 0.4; transform: scale(0.9); }
  50% { opacity: 1; transform: scale(1.1); }
}
@media (prefers-reduced-motion: reduce) {
  .live-dot { animation: none; opacity: 1; }
}
.telemetry-stage {
  width: 100%;
  overflow: hidden;
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.06);
  background: #0A0D12;
}
#warehouse-floor-canvas {
  display: block;
  width: 100%;
  height: auto;
  aspect-ratio: 1120 / 320;
}
.telemetry-legend {
  display: flex;
  align-items: center;
  gap: 18px;
  margin-top: 10px;
  flex-wrap: wrap;
  font-size: 11px;
  color: #8B95A5;
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.swatch {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  display: inline-block;
}
.swatch-red { background: #FF4B4B; }
.swatch-green { background: #10B981; }
.swatch-amber { background: #F59E0B; }
"""

WAREHOUSE_SIMULATION_JS = """
const simulations = new WeakMap();
const CANVAS_W = 1120;
const CANVAS_H = 320;
const ZONE_Y = 16;
const ZONE_H = 212;
const ZONE_W = 254;
const ZONE_GAP = 18;
const BELT_Y = 278;
const BELT_H = 18;
const MAX_QUEUE_SLOTS = 12; // 6 cols x 2 clean rows inside docking bay
const MAX_BELT_PARKED = 4;  // smooth spaced line braking on belt if bay fills

const ZONES = [
  { label: "RECEIVING DOCK", x: 25 },
  { label: "INSPECTION & GRADING", x: 25 + (ZONE_W + ZONE_GAP) * 1 },
  { label: "REFURBISH & REPACK", x: 25 + (ZONE_W + ZONE_GAP) * 2 },
  { label: "RESTOCK / DISPATCH", x: 25 + (ZONE_W + ZONE_GAP) * 3 },
];
const SHIRT_COLORS = ["#38BDF8", "#A78BFA", "#F59E0B", "#34D399"];

const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
const easeInOutCubic = (t) =>
  t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

function prefersReducedMotion() {
  return (
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function getEntryX(s) { return ZONES[s].x + 30; }
function getExitX(s) { return ZONES[s].x + ZONE_W - 26; }

function getWorkerHome(s, idx) {
  return {
    x: ZONES[s].x + 20 + idx * 24,
    y: ZONE_Y + 66,
  };
}

function getPadPos(s, workerIdx) {
  const home = getWorkerHome(s, workerIdx);
  return { x: home.x + 6, y: ZONE_Y + 114 };
}

function getQueueSlotPos(s, slotIdx) {
  const clamped = Math.min(slotIdx, MAX_QUEUE_SLOTS - 1);
  const col = clamped % 6;
  const row = Math.floor(clamped / 6);
  return {
    x: ZONES[s].x + 28 + col * 24,
    y: ZONE_Y + 190 - row * 17,
  };
}

function evalBypassArc(t) {
  // Sleek emerald bypass arc peaking 56px above belt from Inspection -> Dispatch
  const x0 = getExitX(1);
  const y0 = BELT_Y;
  const x2 = getEntryX(3);
  const y2 = BELT_Y;
  const cx = (x0 + x2) / 2;
  const cy = BELT_Y - 112;
  const u = 1 - t;
  return {
    x: u * u * x0 + 2 * u * t * cx + t * t * x2,
    y: u * u * y0 + 2 * u * t * cy + t * t * y2,
  };
}

function roundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawParcel(ctx, x, y, variant) {
  // Sleek rounded minimal parcel (variant: "standard" | "queued" | "fasttrack")
  const w = 14;
  const h = 10;
  const left = x - w / 2;
  const top = y - h / 2;

  const palette =
    variant === "fasttrack"
      ? { fill: "#10B981", stroke: "#065F46", tape: "rgba(209, 250, 229, 0.75)", glow: "rgba(16, 185, 129, 0.35)" }
      : variant === "queued"
      ? { fill: "#D97706", stroke: "#451A03", tape: "rgba(254, 243, 199, 0.65)", glow: null }
      : { fill: "#C48A5A", stroke: "#2D1E13", tape: "rgba(248, 226, 196, 0.65)", glow: null };

  if (palette.glow) {
    ctx.save();
    ctx.shadowColor = palette.glow;
    ctx.shadowBlur = 8;
    roundedRect(ctx, left, top, w, h, 2.5);
    ctx.fillStyle = palette.fill;
    ctx.fill();
    ctx.restore();
  } else {
    roundedRect(ctx, left, top, w, h, 2.5);
    ctx.fillStyle = palette.fill;
    ctx.fill();
  }

  // Subtle top tape accent
  ctx.fillStyle = palette.tape;
  ctx.fillRect(left + w / 2 - 1, top + 0.5, 2, h - 1);

  roundedRect(ctx, left, top, w, h, 2.5);
  ctx.strokeStyle = palette.stroke;
  ctx.lineWidth = 1;
  ctx.stroke();
}

function drawWorkerSprite(ctx, x, y, shirtColor) {
  // Clean crisp minimalist pixel-art operator
  const lx = Math.round(x);
  const ly = Math.round(y);
  ctx.fillStyle = "#1F2937";
  ctx.fillRect(lx + 3, ly, 7, 2);        // hair
  ctx.fillStyle = "#E5B890";
  ctx.fillRect(lx + 3, ly + 2, 7, 6);    // head
  ctx.fillStyle = shirtColor;
  ctx.fillRect(lx + 1, ly + 8, 11, 8);   // torso + sleeves
  ctx.fillStyle = "#334155";
  ctx.fillRect(lx + 2, ly + 16, 3, 5);   // left leg
  ctx.fillRect(lx + 8, ly + 16, 3, 5);   // right leg
}

function syncWorkers(sim, counts) {
  for (let s = 0; s < ZONES.length; s += 1) {
    const desired = Math.min(8, Math.max(1, Number(counts[s]) || 1));
    const pool = sim.workers[s];

    while (pool.length < desired) {
      const idx = pool.length;
      const home = getWorkerHome(s, idx);
      pool.push({
        id: idx,
        homeX: home.x,
        homeY: home.y,
        yOffset: 0,
        state: "idle", // idle | busy
        boxId: null,
        start: 0,
        dur: 700,
      });
    }

    while (pool.length > desired) {
      const removed = pool.pop();
      if (removed.boxId !== null) {
        const box = sim.boxes.find((b) => b.id === removed.boxId);
        if (box) {
          box.state = "IN_QUEUE";
          box.workerId = null;
          sim.queues[s].unshift(box.id);
        }
      }
    }
  }
}

function makeBox(sim, bypassActive, startX = -10) {
  const id = sim.nextBoxId;
  sim.nextBoxId += 1;
  return {
    id,
    x: startX,
    y: BELT_Y,
    stationIdx: 0,
    state: "ON_BELT", // ON_BELT | BRAKING | ENTER_STATION | IN_QUEUE | TO_PAD | PROCESSING | EXIT_STATION | BYPASS_ARC | EXITING
    fastTrack: bypassActive && id % 10 < 7,
    startX,
    startY: BELT_Y,
    targetX: startX,
    targetY: BELT_Y,
    animStart: 0,
    animDur: 280,
    workerId: null,
    trail: [],
  };
}

function seedFloor(sim, rawUtil, bypassActive) {
  for (let s = 0; s < ZONES.length; s += 1) {
    const util = rawUtil[s] === null ? 130 : Number(rawUtil[s]) || 0;
    const seedCount =
      util >= 95 ? 6 : util >= 85 ? 4 : util >= 60 ? 2 : util >= 30 ? 1 : 0;
    for (let q = 0; q < seedCount; q += 1) {
      const slot = getQueueSlotPos(s, sim.queues[s].length);
      const box = makeBox(sim, bypassActive, slot.x);
      box.stationIdx = s;
      box.state = "IN_QUEUE";
      box.x = slot.x;
      box.y = slot.y;
      sim.boxes.push(box);
      sim.queues[s].push(box.id);
    }
  }
  const lead = makeBox(sim, bypassActive, 16);
  sim.boxes.push(lead);
}

function drawFrame(sim, timestamp) {
  const ctx = sim.context;
  const data = sim.data || {};
  const reduced = prefersReducedMotion();
  const workerCounts = data.worker_counts || [3, 3, 3, 3];
  const rawUtil = data.utilization_pct || [0, 0, 0, 0];
  const arrivalRate = Math.max(0, Number(data.effective_arrival_rate) || 0);
  const bypassActive = Boolean(data.dark_store_rerouting_active);

  syncWorkers(sim, workerCounts);

  const deltaMs = sim.lastFrame
    ? Math.min(40, Math.max(4, timestamp - sim.lastFrame))
    : 16;
  const dt = deltaMs / 1000;
  sim.lastFrame = timestamp;

  // Smooth, cinematic pacing across all scenarios (1.0x calm -> 10.0x intense yet readable)
  const visualRate =
    arrivalRate <= 0
      ? 0
      : Math.min(1.85, Math.max(0.55, 0.32 + 0.28 * Math.sqrt(arrivalRate)));
  const beltSpeed =
    arrivalRate <= 0
      ? 0
      : Math.min(165, Math.max(62, 46 + 19 * Math.sqrt(arrivalRate)));

  // Smooth 350ms utilization counter easing
  const uProg = reduced
    ? 1
    : Math.min(1, (timestamp - sim.utilAnimStart) / 350);
  const uEase = easeOutCubic(uProg);
  const currentUtil = ZONES.map((_, i) => {
    const target = rawUtil[i] === null ? Infinity : Number(rawUtil[i]) || 0;
    const start = sim.startUtil[i];
    if (!Number.isFinite(target)) {
      sim.displayedUtil[i] = Infinity;
      return Infinity;
    }
    const base = Number.isFinite(start) ? start : target;
    const val = base + (target - base) * uEase;
    sim.displayedUtil[i] = val;
    return val;
  });

  // --- PHYSICS & FLOW UPDATE ---
  if (!reduced) {
    if (beltSpeed > 0) {
      sim.beltOffset = (sim.beltOffset + beltSpeed * dt) % 24;
    }

    // Spawn incoming boxes steadily at Receiving
    if (visualRate > 0) {
      const spawnEveryMs = 1000 / visualRate;
      const dockedAtRec = sim.boxes.filter(
        (b) => b.stationIdx === 0 && b.state === "BRAKING"
      ).length;
      if (timestamp - sim.lastSpawn >= spawnEveryMs) {
        if (dockedAtRec < MAX_BELT_PARKED) {
          sim.boxes.push(makeBox(sim, bypassActive, -8));
        } else {
          sim.overflow[0] = Math.min(99, sim.overflow[0] + 1);
        }
        sim.lastSpawn = timestamp;
      }
    }

    // Pull overflow back into station tray when space opens
    for (let s = 0; s < ZONES.length; s += 1) {
      if (sim.overflow[s] > 0 && sim.queues[s].length < MAX_QUEUE_SLOTS) {
        const slot = getQueueSlotPos(s, sim.queues[s].length);
        const box = makeBox(sim, bypassActive, getEntryX(s));
        box.stationIdx = s;
        box.state = "ENTER_STATION";
        box.startX = getEntryX(s);
        box.startY = BELT_Y;
        box.targetX = slot.x;
        box.targetY = slot.y;
        box.animStart = timestamp;
        box.animDur = 280;
        sim.boxes.push(box);
        sim.queues[s].push(box.id);
        sim.overflow[s] -= 1;
      }
    }

    const boxMap = new Map(sim.boxes.map((b) => [b.id, b]));

    for (const box of sim.boxes) {
      if (box.state === "ON_BELT") {
        const entryX = getEntryX(box.stationIdx);
        const parkedCount = sim.boxes.filter(
          (o) =>
            o.id !== box.id &&
            o.stationIdx === box.stationIdx &&
            o.state === "BRAKING"
        ).length;
        const stopX = entryX - parkedCount * 20;

        box.x += beltSpeed * dt;
        box.y = BELT_Y;

        if (box.x >= stopX) {
          if (sim.queues[box.stationIdx].length < MAX_QUEUE_SLOTS && parkedCount === 0) {
            const slot = getQueueSlotPos(
              box.stationIdx,
              sim.queues[box.stationIdx].length
            );
            box.x = entryX;
            box.state = "ENTER_STATION";
            box.startX = entryX;
            box.startY = BELT_Y;
            box.targetX = slot.x;
            box.targetY = slot.y;
            box.animStart = timestamp;
            box.animDur = 280;
            sim.queues[box.stationIdx].push(box.id);
          } else if (parkedCount < MAX_BELT_PARKED) {
            box.x = stopX;
            box.state = "BRAKING";
          } else {
            sim.overflow[box.stationIdx] = Math.min(
              99,
              sim.overflow[box.stationIdx] + 1
            );
            box.state = "REMOVED";
          }
        }
      } else if (box.state === "BRAKING") {
        const line = sim.boxes
          .filter(
            (b) => b.stationIdx === box.stationIdx && b.state === "BRAKING"
          )
          .sort((a, b) => b.x - a.x);
        const rank = line.findIndex((b) => b.id === box.id);
        const targetX = getEntryX(box.stationIdx) - rank * 20;
        // Smooth damped crawl forward
        box.x += (targetX - box.x) * Math.min(1, dt * 6);
        box.y = BELT_Y;

        if (rank === 0 && sim.queues[box.stationIdx].length < MAX_QUEUE_SLOTS) {
          const slot = getQueueSlotPos(
            box.stationIdx,
            sim.queues[box.stationIdx].length
          );
          box.state = "ENTER_STATION";
          box.startX = box.x;
          box.startY = BELT_Y;
          box.targetX = slot.x;
          box.targetY = slot.y;
          box.animStart = timestamp;
          box.animDur = 280;
          sim.queues[box.stationIdx].push(box.id);
        }
      } else if (box.state === "ENTER_STATION") {
        // Clean, damped slide into tray (no high ping-pong bounce)
        const t = Math.min(1, (timestamp - box.animStart) / box.animDur);
        const e = easeOutCubic(t);
        box.x = box.startX + (box.targetX - box.startX) * e;
        box.y = box.startY + (box.targetY - box.startY) * e;
        if (t >= 1) {
          box.x = box.targetX;
          box.y = box.targetY;
          box.state = "IN_QUEUE";
        }
      } else if (box.state === "TO_PAD") {
        const t = Math.min(1, (timestamp - box.animStart) / box.animDur);
        const e = easeOutCubic(t);
        box.x = box.startX + (box.targetX - box.startX) * e;
        box.y = box.startY + (box.targetY - box.startY) * e;
        if (t >= 1) {
          box.x = box.targetX;
          box.y = box.targetY;
          box.state = "PROCESSING";
        }
      } else if (box.state === "EXIT_STATION") {
        // Clean damped merge back onto conveyor belt
        const t = Math.min(1, (timestamp - box.animStart) / box.animDur);
        const e = easeInOutCubic(t);
        box.x = box.startX + (box.targetX - box.startX) * e;
        box.y = box.startY + (box.targetY - box.startY) * e;
        if (t >= 1) {
          box.x = box.targetX;
          box.y = BELT_Y;
          if (box.stationIdx >= ZONES.length - 1) {
            box.state = "EXITING";
          } else {
            box.stationIdx += 1;
            box.state = "ON_BELT";
          }
        }
      } else if (box.state === "BYPASS_ARC") {
        const t = Math.min(1, (timestamp - box.animStart) / 700);
        const e = easeInOutCubic(t);
        const pos = evalBypassArc(e);
        box.trail.push({ x: pos.x, y: pos.y });
        if (box.trail.length > 10) box.trail.shift();
        box.x = pos.x;
        box.y = pos.y;
        if (t >= 1) {
          box.stationIdx = 3;
          box.x = getEntryX(3) - 2;
          box.y = BELT_Y;
          box.trail = [];
          box.state = "ON_BELT";
        }
      } else if (box.state === "EXITING") {
        box.x += beltSpeed * dt;
        box.y = BELT_Y;
        if (box.x > CANVAS_W + 24) {
          box.state = "REMOVED";
        }
      }
    }

    // Smoothly slide queued boxes left to close gaps
    for (let s = 0; s < ZONES.length; s += 1) {
      sim.queues[s] = sim.queues[s].filter((id) => {
        const b = boxMap.get(id);
        return b && (b.state === "IN_QUEUE" || b.state === "ENTER_STATION");
      });
      sim.queues[s].forEach((id, slotIdx) => {
        const b = boxMap.get(id);
        if (b && b.state === "IN_QUEUE") {
          const slot = getQueueSlotPos(s, slotIdx);
          b.x += (slot.x - b.x) * Math.min(1, dt * 8);
          b.y += (slot.y - b.y) * Math.min(1, dt * 8);
        }
      });
    }

    // Calm worker processing cycles tied directly to Erlang-C utilization
    for (let s = 0; s < ZONES.length; s += 1) {
      const pool = sim.workers[s];
      const targetUtil = rawUtil[s] === null ? 150 : Number(rawUtil[s]) || 0;
      const rho = Math.max(0.12, Math.min(1.85, targetUtil / 100));
      const flow =
        s === 2 && bypassActive
          ? Math.max(0.22, visualRate * 0.35)
          : Math.max(0.45, visualRate);
      const baseHandleMs = Math.max(
        650,
        Math.min(4800, ((rho * pool.length) / flow) * 1000)
      );

      for (const worker of pool) {
        const targetOffset = worker.state === "busy" ? 12 : 0;
        worker.yOffset += (targetOffset - worker.yOffset) * Math.min(1, dt * 9);

        if (worker.state === "idle") {
          const readyIdx = sim.queues[s].findIndex((id) => {
            const b = boxMap.get(id);
            return b && b.state === "IN_QUEUE";
          });
          if (readyIdx !== -1) {
            const boxId = sim.queues[s].splice(readyIdx, 1)[0];
            const box = boxMap.get(boxId);
            if (box) {
              const jitter = 0.88 + ((box.id * 29) % 25) / 100;
              const dur = baseHandleMs * jitter;
              const pad = getPadPos(s, worker.id);
              box.state = "TO_PAD";
              box.startX = box.x;
              box.startY = box.y;
              box.targetX = pad.x;
              box.targetY = pad.y;
              box.animStart = timestamp;
              box.animDur = 200;
              box.workerId = worker.id;

              worker.state = "busy";
              worker.boxId = box.id;
              worker.start = timestamp;
              worker.dur = dur;
            }
          }
        } else if (worker.state === "busy") {
          if (timestamp - worker.start >= worker.dur) {
            const box = boxMap.get(worker.boxId);
            if (box) {
              box.workerId = null;
              if (s === 1 && bypassActive && box.fastTrack) {
                box.state = "BYPASS_ARC";
                box.animStart = timestamp;
                box.trail = [];
              } else {
                box.state = "EXIT_STATION";
                box.startX = box.x;
                box.startY = box.y;
                box.targetX = getExitX(s);
                box.targetY = BELT_Y;
                box.animStart = timestamp;
                box.animDur = 260;
              }
            }
            worker.boxId = null;
            worker.state = "idle";
          }
        }
      }
    }

    sim.boxes = sim.boxes.filter((b) => b.state !== "REMOVED");
  }

  // --- SLEEK HIDPI RENDER ---
  ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
  ctx.fillStyle = "#0A0D12";
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  // Subtle ambient glow under the floor
  const bgGrad = ctx.createRadialGradient(
    CANVAS_W / 2,
    130,
    60,
    CANVAS_W / 2,
    150,
    560
  );
  bgGrad.addColorStop(0, "rgba(79, 125, 243, 0.035)");
  bgGrad.addColorStop(1, "rgba(10, 13, 18, 0)");
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  // 1. Draw the 4 clean station cards
  ZONES.forEach((zone, s) => {
    const val = currentUtil[s];
    const targetVal = rawUtil[s] === null ? Infinity : Number(rawUtil[s]) || 0;
    const overloaded = targetVal >= 85;
    const stationWorkers = Math.max(0, Number(workerCounts[s]) || 0);
    const queuedTotal = sim.queues[s].length + sim.overflow[s];

    // Smooth overload pulse: 0.35 -> 1.0 alpha over 1.2s
    const pulseAlpha = overloaded
      ? reduced
        ? 0.9
        : 0.35 + 0.65 * (0.5 + 0.5 * Math.sin((timestamp / 1200) * Math.PI * 2))
      : 1;

    ctx.save();
    if (overloaded) {
      ctx.shadowColor = `rgba(255, 75, 75, ${(pulseAlpha * 0.28).toFixed(3)})`;
      ctx.shadowBlur = 16;
    }
    roundedRect(ctx, zone.x, ZONE_Y, ZONE_W, ZONE_H, 10);
    ctx.fillStyle = overloaded ? "rgba(255, 75, 75, 0.04)" : "#11151E";
    ctx.fill();
    ctx.restore();

    roundedRect(ctx, zone.x + 0.5, ZONE_Y + 0.5, ZONE_W - 1, ZONE_H - 1, 10);
    ctx.strokeStyle = overloaded
      ? `rgba(255, 75, 75, ${pulseAlpha.toFixed(3)})`
      : "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = overloaded ? 1.5 : 1;
    ctx.stroke();

    // Header text
    ctx.fillStyle = "#E2E8F0";
    ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(zone.label, zone.x + 14, ZONE_Y + 22);

    const utilText = Number.isFinite(val) ? val.toFixed(1) + "%" : "INF%";
    ctx.fillStyle = overloaded ? "#FF6B6B" : "#8B95A5";
    ctx.font = "500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("UTIL " + utilText, zone.x + 14, ZONE_Y + 38);

    // Sleek hairline utilization bar
    const barX = zone.x + 14;
    const barY = ZONE_Y + 46;
    const barW = ZONE_W - 28;
    roundedRect(ctx, barX, barY, barW, 3, 1.5);
    ctx.fillStyle = "rgba(255, 255, 255, 0.06)";
    ctx.fill();
    const fillRatio = Number.isFinite(val)
      ? Math.min(1, Math.max(0, val / 100))
      : 1;
    if (fillRatio > 0) {
      roundedRect(ctx, barX, barY, Math.max(4, barW * fillRatio), 3, 1.5);
      ctx.fillStyle = overloaded ? "#FF4B4B" : val >= 70 ? "#F59E0B" : "#4F7DF3";
      ctx.fill();
    }

    // Subtle workbench divider line
    const benchY = ZONE_Y + 104;
    ctx.fillStyle = "rgba(255, 255, 255, 0.05)";
    ctx.fillRect(zone.x + 14, benchY, ZONE_W - 28, 1);

    // Draw workers + subtle progress shimmer when handling
    const idleBob = reduced ? 0 : Math.floor(timestamp / 600) % 2;
    for (const worker of sim.workers[s]) {
      const bob = worker.state === "idle" ? idleBob : 0;
      drawWorkerSprite(
        ctx,
        worker.homeX,
        worker.homeY + worker.yOffset + bob,
        SHIRT_COLORS[s]
      );
      if (!reduced && worker.state === "busy") {
        const prog = Math.min(1, (timestamp - worker.start) / worker.dur);
        roundedRect(ctx, worker.homeX, benchY + 22, 14, 2, 1);
        ctx.fillStyle = "rgba(255, 255, 255, 0.07)";
        ctx.fill();
        roundedRect(ctx, worker.homeX, benchY + 22, 14 * prog, 2, 1);
        ctx.fillStyle = "#10B981";
        ctx.fill();
      }
    }

    // Sleek +N worker badge (subtle 700ms scale pop when overloaded)
    if (stationWorkers > 8) {
      const extra = stationWorkers - 8;
      const pop =
        !reduced && overloaded
          ? 1 + 0.08 * Math.sin(((timestamp % 700) / 700) * Math.PI)
          : 1;
      const cx = zone.x + ZONE_W - 26;
      const cy = ZONE_Y + 25;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.scale(pop, pop);
      roundedRect(ctx, -16, -9, 32, 18, 9);
      ctx.fillStyle = overloaded ? "rgba(255, 75, 75, 0.16)" : "rgba(255, 255, 255, 0.06)";
      ctx.fill();
      ctx.strokeStyle = overloaded ? "rgba(255, 75, 75, 0.55)" : "rgba(255, 255, 255, 0.14)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = overloaded ? "#FCA5A5" : "#E2E8F0";
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillText("+" + extra, 0, 3.2);
      ctx.restore();
      ctx.textAlign = "left";
    }

    // Clean recessed docking bay for queued boxes
    const bayX = zone.x + 14;
    const bayY = ZONE_Y + 158;
    const bayW = ZONE_W - 28;
    const bayH = 44;
    roundedRect(ctx, bayX, bayY, bayW, bayH, 7);
    ctx.fillStyle = "rgba(10, 13, 18, 0.65)";
    ctx.fill();
    ctx.strokeStyle =
      queuedTotal >= 8
        ? "rgba(255, 75, 75, 0.30)"
        : "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Minimal right-aligned queue status readout
    ctx.fillStyle =
      queuedTotal >= 8 ? "#FCA5A5" : queuedTotal > 0 ? "#F59E0B" : "#475569";
    ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    const qText =
      sim.overflow[s] > 0
        ? `QUEUE ${sim.queues[s].length}+${sim.overflow[s]}`
        : queuedTotal > 0
        ? `QUEUE ${queuedTotal}`
        : "IDLE";
    ctx.fillText(qText, zone.x + ZONE_W - 16, ZONE_Y + 152);
    ctx.textAlign = "left";
  });

  // 2. Sleek Pillar 4 dashed emerald guide curve
  if (bypassActive) {
    const x0 = getExitX(1);
    const y0 = BELT_Y;
    const x2 = getEntryX(3);
    const y2 = BELT_Y;
    const cx = (x0 + x2) / 2;
    const cy = BELT_Y - 112;

    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.lineDashOffset = reduced ? 0 : -(timestamp * 0.025);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo(cx, cy, x2, y2);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "rgba(52, 211, 153, 0.85)";
    ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText("PILLAR 4 FAST-TRACK", cx, BELT_Y - 62);
    ctx.textAlign = "left";
  }

  // 3. Sleek horizontal conveyor track (dashes glide smoothly LEFT -> RIGHT)
  roundedRect(ctx, 12, BELT_Y - BELT_H / 2, CANVAS_W - 24, BELT_H, 9);
  ctx.fillStyle = "#11161F";
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.save();
  roundedRect(ctx, 13, BELT_Y - BELT_H / 2 + 1, CANVAS_W - 26, BELT_H - 2, 8);
  ctx.clip();
  ctx.fillStyle = "rgba(148, 163, 184, 0.28)";
  for (let x = -24; x < CANVAS_W + 24; x += 24) {
    roundedRect(ctx, x + sim.beltOffset, BELT_Y - 1.5, 9, 3, 1.5);
    ctx.fill();
  }
  ctx.restore();

  // 4. Draw all boxes + silky emerald trail on bypass
  for (const box of sim.boxes) {
    if (box.state === "BYPASS_ARC" && box.trail.length > 1) {
      box.trail.forEach((pt, idx) => {
        const frac = (idx + 1) / box.trail.length;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 1.4 + frac * 1.8, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(16, 185, 129, ${(frac * 0.55).toFixed(2)})`;
        ctx.fill();
      });
    }

    const variant =
      box.state === "BYPASS_ARC" || (box.fastTrack && box.stationIdx >= 3)
        ? "fasttrack"
        : box.state === "IN_QUEUE" || box.state === "BRAKING"
        ? "queued"
        : "standard";
    drawParcel(ctx, box.x, box.y, variant);
  }

  if (!reduced) {
    sim.frameId = requestAnimationFrame((next) => drawFrame(sim, next));
  } else {
    sim.frameId = 0;
  }
}

export default function (component) {
  const { data, parentElement } = component;
  const canvas = parentElement.querySelector("#warehouse-floor-canvas");
  if (!canvas) return;

  const rateEl = parentElement.querySelector("#live-rate-readout");
  const effectiveRate = Math.max(0, Number(data.effective_arrival_rate) || 0);
  if (rateEl) {
    rateEl.textContent = effectiveRate.toFixed(2) + " boxes/hr";
  }

  const workers = data.worker_counts || [3, 3, 3, 3];
  const utilization = data.utilization_pct || [0, 0, 0, 0];
  const hotCount = utilization.filter(
    (value) => value === null || Number(value) >= 85
  ).length;
  canvas.setAttribute(
    "aria-label",
    "Live floor telemetry across four stations. Worker counts: " +
      workers.join(", ") +
      ". " +
      hotCount +
      " stations overloaded at or above 85 percent utilization. Effective arrival rate: " +
      effectiveRate.toFixed(2) +
      " boxes per hour."
  );

  let sim = simulations.get(canvas);
  const now = performance.now();
  if (!sim) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = CANVAS_W * dpr;
    canvas.height = CANVAS_H * dpr;
    const context = canvas.getContext("2d");
    context.setTransform(dpr, 0, 0, dpr, 0, 0);

    const initialUtil = ZONES.map((_, i) =>
      utilization[i] === null ? Infinity : Number(utilization[i]) || 0
    );
    sim = {
      context,
      canvas,
      data,
      boxes: [],
      queues: [[], [], [], []],
      overflow: [0, 0, 0, 0],
      workers: [[], [], [], []],
      beltOffset: 0,
      frameId: 0,
      lastFrame: 0,
      lastSpawn: now,
      nextBoxId: 1,
      displayedUtil: [...initialUtil],
      startUtil: [...initialUtil],
      utilAnimStart: now,
    };
    syncWorkers(sim, workers);
    seedFloor(sim, utilization, Boolean(data.dark_store_rerouting_active));
    simulations.set(canvas, sim);
  } else {
    sim.startUtil = [...sim.displayedUtil];
    sim.utilAnimStart = now;
    sim.data = data;
    syncWorkers(sim, workers);
  }

  if (sim.frameId) {
    cancelAnimationFrame(sim.frameId);
  }
  sim.frameId = requestAnimationFrame((timestamp) => drawFrame(sim, timestamp));

  return () => {
    if (sim.frameId) {
      cancelAnimationFrame(sim.frameId);
      sim.frameId = 0;
    }
    if (!canvas.isConnected) {
      simulations.delete(canvas);
    }
  };
}
"""


@st.cache_resource
def register_warehouse_simulation(html_src, css_src, js_src):
    return st.components.v2.component(
        "returnshield_pixel_warehouse_floor_v4",
        html=html_src,
        css=css_src,
        js=js_src,
    )


WAREHOUSE_SIMULATION = register_warehouse_simulation(
    WAREHOUSE_SIMULATION_HTML,
    WAREHOUSE_SIMULATION_CSS,
    WAREHOUSE_SIMULATION_JS,
)

STORYBOARD_GUIDE_HTML = """
<div class="storyboard-shell">
  <div class="storyboard-toolbar">
    <div class="storyboard-steps" role="tablist" aria-label="Live floor steps">
      <button class="storyboard-step" type="button" role="tab" data-step="0" aria-selected="true" tabindex="0">1. Arrive</button>
      <button class="storyboard-step" type="button" role="tab" data-step="1" aria-selected="false" tabindex="-1">2. Wait in Line</button>
      <button class="storyboard-step" type="button" role="tab" data-step="2" aria-selected="false" tabindex="-1">3. Jam Alert</button>
      <button class="storyboard-step" type="button" role="tab" data-step="3" aria-selected="false" tabindex="-1">4. Fast-Track</button>
    </div>
    <div class="storyboard-nav" aria-label="Step navigation">
      <button class="storyboard-nav-button" type="button" data-action="previous">Prev</button>
      <button class="storyboard-nav-button" type="button" data-action="next">Next</button>
    </div>
  </div>
  <div class="storyboard-stage">
    <canvas
      class="storyboard-canvas"
      width="780"
      height="150"
      role="img"
      aria-label="Returns arrive at a warehouse station."
    ></canvas>
  </div>
  <div class="storyboard-copy" aria-live="polite">
    <div class="storyboard-title">Returns Arrive</div>
    <div class="storyboard-caption">Packages roll in from the left. Workers check them and send them down the line.</div>
  </div>
</div>
"""

STORYBOARD_GUIDE_CSS = """
:host {
  display: block;
  width: 100%;
  height: 100%;
  color: #F8FAFC;
  color-scheme: dark;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
}
.storyboard-shell {
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
  height: 100%;
  min-height: 0;
  padding: 9px 10px;
  overflow: hidden;
  color: #F8FAFC;
  background: #11151C;
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 12px;
}
.storyboard-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-height: 32px;
}
.storyboard-steps,
.storyboard-nav {
  display: flex;
  align-items: center;
  gap: 5px;
}
.storyboard-steps {
  flex: 1 1 auto;
  min-width: 0;
}
.storyboard-step,
.storyboard-nav-button {
  box-sizing: border-box;
  min-height: 28px;
  padding: 5px 8px;
  color: #CBD5E1;
  background: #0A0D12;
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 999px;
  font: 600 10px/1.1 -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
  white-space: nowrap;
  cursor: pointer;
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}
.storyboard-step[data-step="0"] { --step-accent: #4F7DF3; }
.storyboard-step[data-step="1"] { --step-accent: #F59E0B; }
.storyboard-step[data-step="2"] { --step-accent: #FF4B4B; }
.storyboard-step[data-step="3"] { --step-accent: #10B981; }
.storyboard-step:hover,
.storyboard-nav-button:hover {
  color: #FFFFFF;
  background: #1E2530;
}
.storyboard-step[aria-selected="true"] {
  color: #FFFFFF;
  background: #1E2530;
  border-color: var(--step-accent);
  box-shadow: inset 0 0 0 1px var(--step-accent);
}
.storyboard-nav-button {
  min-width: 45px;
  color: #F8FAFC;
  background: #161C26;
  border-color: rgba(255, 255, 255, 0.16);
}
.storyboard-step:focus-visible,
.storyboard-nav-button:focus-visible {
  outline: 2px solid #4F7DF3;
  outline-offset: 2px;
}
.storyboard-stage {
  flex: 1 1 auto;
  min-height: 0;
  width: 100%;
  overflow: hidden;
  background: #0A0D12;
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 8px;
}
.storyboard-canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.storyboard-copy {
  flex: 0 0 auto;
  min-height: 36px;
  overflow: hidden;
}
.storyboard-title {
  margin-bottom: 2px;
  color: #F8FAFC;
  font-size: 12px;
  font-weight: 700;
  line-height: 1.25;
}
.storyboard-caption {
  color: #AEB8C5;
  font-size: 10.5px;
  line-height: 1.35;
}
@media (max-width: 640px) {
  .storyboard-shell { gap: 6px; padding: 7px; }
  .storyboard-toolbar { gap: 5px; }
  .storyboard-steps,
  .storyboard-nav { gap: 3px; }
  .storyboard-step,
  .storyboard-nav-button { padding: 5px 6px; font-size: 9px; }
  .storyboard-nav-button { min-width: 40px; }
}
@media (prefers-reduced-motion: reduce) {
  .storyboard-step,
  .storyboard-nav-button { transition: none; }
}
"""

STORYBOARD_GUIDE_JS = """
const instances = new WeakMap();
const LOGICAL_WIDTH = 780;
const LOGICAL_HEIGHT = 150;
const COLORS = {
  canvas: "#0A0D12",
  card: "#11151C",
  nested: "#161C26",
  hover: "#1E2530",
  red: "#FF4B4B",
  green: "#10B981",
  amber: "#F59E0B",
  blue: "#4F7DF3",
  white: "#F8FAFC",
  muted: "#94A3B8",
  box: "#8B5E34",
  boxTop: "#A8794A",
  tape: "#F6C453",
};
const STEPS = [
  {
    title: "Returns Arrive",
    caption: "Packages roll in from the left. Workers check them and send them down the line.",
    image: "Packages arrive, get checked by a worker, and roll onward.",
  },
  {
    title: "Waiting in Line",
    caption: "When a team gets busy, packages stack neatly in the tray—and extra ones pause on the belt.",
    image: "Packages wait in an amber tray while two extra packages pause on the belt.",
  },
  {
    title: "Bottleneck Alert",
    caption: "A glowing red box means this team is overloaded. Add workers or hit Auto-Optimize to clear it.",
    image: "An overloaded team is highlighted with a red border, bar, and helper badge.",
  },
  {
    title: "Fast-Track Shortcut",
    caption: "Turn on Dark-Store Rerouting (Phase B) to send ready-to-resell items over the green bridge—skipping Refurbish.",
    image: "A green package takes a curved shortcut from Inspection to Dispatch, past Refurbish.",
  },
];

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function easeOutCubic(value) {
  const t = clamp(value, 0, 1);
  return 1 - Math.pow(1 - t, 3);
}

function easeInOutCubic(value) {
  const t = clamp(value, 0, 1);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function roundedRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + width - r, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + r);
  ctx.lineTo(x + width, y + height - r);
  ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  ctx.lineTo(x + r, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawPackage(ctx, x, y, color = COLORS.box, glowing = false) {
  ctx.save();
  if (glowing) {
    ctx.shadowColor = COLORS.green;
    ctx.shadowBlur = 12;
  }
  ctx.fillStyle = color;
  ctx.fillRect(x, y, 22, 16);
  ctx.fillStyle = COLORS.boxTop;
  ctx.fillRect(x + 2, y + 2, 18, 3);
  ctx.fillStyle = COLORS.tape;
  ctx.fillRect(x + 9, y, 4, 16);
  ctx.strokeStyle = glowing ? "#6EE7B7" : "#D6A46C";
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, 21, 15);
  ctx.restore();
}

function drawWorker(ctx, x, y, elapsed, checking = false) {
  const bob = Math.floor(elapsed / 600) % 2;
  const arm = checking ? Math.sin(elapsed / 120) * 2 : 0;
  ctx.save();
  ctx.fillStyle = "#F2C9A5";
  ctx.fillRect(x + 5, y + bob, 9, 8);
  ctx.fillStyle = COLORS.blue;
  ctx.fillRect(x + 3, y + 8 + bob, 13, 12);
  ctx.fillRect(x + 1, y + 10 + bob, 4, 8);
  ctx.fillRect(x + 14, y + 10 + bob + arm, 5, 4);
  ctx.fillStyle = "#CBD5E1";
  ctx.fillRect(x + 4, y + 20 + bob, 4, 6);
  ctx.fillRect(x + 11, y + 20 + bob, 4, 6);
  ctx.fillStyle = "#1E293B";
  ctx.fillRect(x + 3, y + 25 + bob, 6, 2);
  ctx.fillRect(x + 10, y + 25 + bob, 6, 2);
  ctx.restore();
}

function drawBelt(ctx, elapsed, y) {
  roundedRect(ctx, 34, y, 712, 18, 6);
  ctx.fillStyle = COLORS.nested;
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.save();
  roundedRect(ctx, 36, y + 2, 708, 14, 5);
  ctx.clip();
  ctx.fillStyle = "rgba(148, 163, 184, 0.48)";
  const offset = (elapsed * 0.035) % 28;
  for (let x = -24; x < 780; x += 28) {
    ctx.fillRect(x + offset, y + 8, 10, 2);
  }
  ctx.restore();
}

function drawStation(ctx, x, y, width, height, label, borderColor = "rgba(255, 255, 255, 0.12)", alpha = 1) {
  ctx.save();
  ctx.globalAlpha = alpha;
  roundedRect(ctx, x, y, width, height, 9);
  ctx.fillStyle = COLORS.card;
  ctx.fill();
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = COLORS.white;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillText(label, x + 12, y + 17);
  ctx.restore();
}

function drawArrive(ctx, elapsed) {
  const beltY = 116;
  const cycle = 4600;
  const phase = (elapsed % cycle) / cycle;
  drawBelt(ctx, elapsed, beltY);
  drawStation(ctx, 316, 17, 190, 83, "RECEIVING", COLORS.blue);
  ctx.fillStyle = "#64748B";
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("CHECKING", 348, 49);
  ctx.fillStyle = "#253247";
  roundedRect(ctx, 348, 55, 66, 5, 2);
  ctx.fill();
  let packageX;
  let packageY;
  let progress = 0;
  if (phase < 0.32) {
    packageX = 46 + easeOutCubic(phase / 0.32) * 302;
    packageY = beltY - 17;
  } else if (phase < 0.38) {
    const step = easeOutCubic((phase - 0.32) / 0.06);
    packageX = 348 + step * 6;
    packageY = beltY - 17 - step * 22;
  } else if (phase < 0.64) {
    packageX = 354;
    packageY = beltY - 39;
    progress = (phase - 0.38) / 0.26;
  } else if (phase < 0.71) {
    const step = easeInOutCubic((phase - 0.64) / 0.07);
    packageX = 354 + step * 23;
    packageY = beltY - 39 + step * 22;
  } else {
    packageX = 377 + ((phase - 0.71) / 0.29) * 330;
    packageY = beltY - 17;
  }
  if (progress > 0) {
    roundedRect(ctx, 348, 55, 66, 5, 2);
    ctx.fillStyle = "#253247";
    ctx.fill();
    roundedRect(ctx, 348, 55, 66 * clamp(progress, 0, 1), 5, 2);
    ctx.fillStyle = COLORS.green;
    ctx.fill();
  }
  drawWorker(ctx, 435, 53, elapsed, phase >= 0.38 && phase < 0.64);
  drawPackage(ctx, packageX, packageY);
}

function drawWaiting(ctx, elapsed) {
  const beltY = 116;
  const cycle = 5200;
  const phase = (elapsed % cycle) / cycle;
  drawBelt(ctx, elapsed, beltY);
  drawStation(ctx, 276, 12, 340, 96, "INSPECTION TEAM", COLORS.amber);
  roundedRect(ctx, 294, 37, 304, 48, 6);
  ctx.fillStyle = "#0B1118";
  ctx.fill();
  ctx.strokeStyle = "rgba(245, 158, 11, 0.7)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = COLORS.amber;
  ctx.font = "500 7px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("WAITING TRAY", 300, 33);
  const slotStartX = 302;
  const slotY = 49;
  const slotGap = 48;
  const openSlot = phase >= 0.56 && phase < 0.82;
  for (let index = 0; index < 6; index += 1) {
    const slotX = slotStartX + index * slotGap;
    roundedRect(ctx, slotX, slotY, 42, 24, 4);
    ctx.fillStyle = "#111923";
    ctx.fill();
    ctx.strokeStyle = "rgba(245, 158, 11, 0.22)";
    ctx.lineWidth = 1;
    ctx.stroke();
    if (!(openSlot && index === 0)) {
      drawPackage(ctx, slotX + 10, slotY + 4);
    }
  }
  const brake = easeOutCubic(phase / 0.2);
  const firstX = 118 + 99 * brake;
  const secondX = 63 + 99 * brake;
  if (phase < 0.66) {
    drawPackage(ctx, firstX, beltY - 17);
  } else if (phase < 0.82) {
    const progress = easeInOutCubic((phase - 0.66) / 0.16);
    drawPackage(
      ctx,
      firstX + (slotStartX + 10 - firstX) * progress,
      beltY - 17 + (slotY + 4 - (beltY - 17)) * progress
    );
  }
  drawPackage(ctx, secondX, beltY - 17);
}

function drawJamAlert(ctx, elapsed) {
  const pulse = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin((elapsed / 1200) * Math.PI * 2));
  const badgeScale = 1 + 0.08 * Math.sin(((elapsed % 700) / 700) * Math.PI);
  const x = 278;
  const y = 16;
  const width = 224;
  const height = 112;
  drawBelt(ctx, elapsed, 119);
  ctx.save();
  roundedRect(ctx, x, y, width, height, 10);
  ctx.fillStyle = COLORS.card;
  ctx.fill();
  ctx.strokeStyle = `rgba(255, 75, 75, ${pulse.toFixed(3)})`;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = COLORS.white;
  ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("INSPECTION", x + 14, y + 20);
  ctx.fillStyle = "#FCA5A5";
  ctx.font = "600 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("TEAM LOAD", x + 14, y + 44);
  roundedRect(ctx, x + 14, y + 53, 144, 9, 4);
  ctx.fillStyle = "#3A2025";
  ctx.fill();
  roundedRect(ctx, x + 14, y + 53, 136, 9, 4);
  ctx.fillStyle = COLORS.red;
  ctx.fill();
  drawWorker(ctx, x + 28, y + 72, elapsed, false);
  drawWorker(ctx, x + 70, y + 72, elapsed + 280, false);
  ctx.restore();
  ctx.save();
  const badgeX = x + width - 18;
  const badgeY = y + 12;
  ctx.translate(badgeX, badgeY);
  ctx.scale(badgeScale, badgeScale);
  roundedRect(ctx, -17, -10, 34, 20, 9);
  ctx.fillStyle = "rgba(255, 75, 75, 0.18)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 75, 75, 0.8)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = "#FCA5A5";
  ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("+2", 0, 3.5);
  ctx.restore();
}

function arcPoint(progress) {
  const t = clamp(progress, 0, 1);
  const inverse = 1 - t;
  const start = { x: 208, y: 101 };
  const control = { x: 390, y: 2 };
  const end = { x: 572, y: 101 };
  return {
    x: inverse * inverse * start.x + 2 * inverse * t * control.x + t * t * end.x,
    y: inverse * inverse * start.y + 2 * inverse * t * control.y + t * t * end.y,
  };
}

function drawFastTrack(ctx, elapsed) {
  const cycle = 4200;
  const phase = (elapsed % cycle) / cycle;
  const moveStart = 0.08;
  const moveEnd = 0.76;
  const moving = phase >= moveStart && phase <= moveEnd;
  const progress = moving ? easeInOutCubic((phase - moveStart) / (moveEnd - moveStart)) : (phase < moveStart ? 0 : 1);
  drawStation(ctx, 28, 91, 178, 48, "INSPECTION", COLORS.blue);
  drawStation(ctx, 301, 91, 178, 48, "REFURBISH", "rgba(148, 163, 184, 0.2)", 0.34);
  drawStation(ctx, 574, 91, 178, 48, "DISPATCH", COLORS.green);
  ctx.save();
  ctx.setLineDash([6, 6]);
  ctx.lineDashOffset = -(elapsed * 0.025);
  ctx.strokeStyle = "rgba(16, 185, 129, 0.56)";
  ctx.lineWidth = 2;
  ctx.shadowColor = COLORS.green;
  ctx.shadowBlur = 7;
  ctx.beginPath();
  ctx.moveTo(208, 101);
  ctx.quadraticCurveTo(390, 2, 572, 101);
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = "rgba(110, 231, 183, 0.9)";
  ctx.font = "600 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("GREEN BRIDGE", 390, 50);
  ctx.textAlign = "left";
  if (moving) {
    for (let index = 9; index >= 0; index -= 1) {
      const trailProgress = Math.max(0, progress - index * 0.035);
      const point = arcPoint(trailProgress);
      const alpha = (1 - index / 10) * 0.48;
      ctx.beginPath();
      ctx.arc(point.x, point.y, 1.6 + (1 - index / 10), 0, Math.PI * 2);
      ctx.fillStyle = `rgba(16, 185, 129, ${alpha.toFixed(2)})`;
      ctx.fill();
    }
  }
  const packagePosition = arcPoint(progress);
  drawPackage(
    ctx,
    packagePosition.x - 11,
    packagePosition.y - 8,
    "#0E9F6E",
    true
  );
}

function draw(instance, timestamp) {
  const elapsed = instance.reduced ? 1600 : Math.max(0, timestamp - instance.startedAt);
  const ctx = instance.ctx;
  ctx.clearRect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT);
  ctx.fillStyle = COLORS.canvas;
  ctx.fillRect(0, 0, LOGICAL_WIDTH, LOGICAL_HEIGHT);
  if (instance.step === 0) {
    drawArrive(ctx, elapsed);
  } else if (instance.step === 1) {
    drawWaiting(ctx, elapsed);
  } else if (instance.step === 2) {
    drawJamAlert(ctx, elapsed);
  } else {
    drawFastTrack(ctx, elapsed);
  }
}

function resizeCanvas(instance) {
  const rect = instance.canvas.getBoundingClientRect();
  const cssWidth = Math.max(1, rect.width || LOGICAL_WIDTH);
  const cssHeight = Math.max(1, rect.height || LOGICAL_HEIGHT);
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const pixelWidth = Math.round(cssWidth * dpr);
  const pixelHeight = Math.round(cssHeight * dpr);
  if (instance.canvas.width !== pixelWidth || instance.canvas.height !== pixelHeight) {
    instance.canvas.width = pixelWidth;
    instance.canvas.height = pixelHeight;
  }
  instance.ctx.setTransform(
    instance.canvas.width / LOGICAL_WIDTH,
    0,
    0,
    instance.canvas.height / LOGICAL_HEIGHT,
    0,
    0
  );
  instance.ctx.imageSmoothingEnabled = false;
  draw(instance, performance.now());
}

function stopAnimation(instance) {
  if (instance.frameId) {
    cancelAnimationFrame(instance.frameId);
    instance.frameId = 0;
  }
}

function startAnimation(instance) {
  stopAnimation(instance);
  instance.startedAt = performance.now();
  draw(instance, instance.startedAt);
  if (!instance.reduced) {
    instance.frameId = requestAnimationFrame((timestamp) => animate(instance, timestamp));
  }
}

function animate(instance, timestamp) {
  draw(instance, timestamp);
  if (!instance.reduced) {
    instance.frameId = requestAnimationFrame((nextTimestamp) => animate(instance, nextTimestamp));
  } else {
    instance.frameId = 0;
  }
}

function mount(parentElement) {
  const root = parentElement.querySelector(".storyboard-shell");
  const canvas = root?.querySelector(".storyboard-canvas");
  const ctx = canvas?.getContext("2d", { alpha: false });
  if (!root || !canvas || !ctx) {
    throw new Error("The storyboard guide could not initialize its canvas.");
  }
  const instance = {
    root,
    canvas,
    ctx,
    step: 0,
    startedAt: performance.now(),
    frameId: 0,
    reduced: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    listeners: [],
    resizeObserver: null,
    motionQuery: window.matchMedia("(prefers-reduced-motion: reduce)"),
    motionChange: null,
    resize: null,
  };
  const stepButtons = [...root.querySelectorAll(".storyboard-step")];
  const previousButton = root.querySelector('[data-action="previous"]');
  const nextButton = root.querySelector('[data-action="next"]');
  const title = root.querySelector(".storyboard-title");
  const caption = root.querySelector(".storyboard-caption");
  const tabList = root.querySelector(".storyboard-steps");
  if (!previousButton || !nextButton || !title || !caption || !tabList || stepButtons.length !== STEPS.length) {
    throw new Error("The storyboard guide controls could not be initialized.");
  }

  function selectStep(index) {
    instance.step = (index + STEPS.length) % STEPS.length;
    stepButtons.forEach((button, buttonIndex) => {
      const selected = buttonIndex === instance.step;
      button.setAttribute("aria-selected", selected ? "true" : "false");
      button.tabIndex = selected ? 0 : -1;
    });
    title.textContent = STEPS[instance.step].title;
    caption.textContent = STEPS[instance.step].caption;
    canvas.setAttribute("aria-label", STEPS[instance.step].image);
    startAnimation(instance);
  }

  stepButtons.forEach((button, index) => {
    const onClick = () => selectStep(index);
    button.addEventListener("click", onClick);
    instance.listeners.push(() => button.removeEventListener("click", onClick));
  });
  const onPrevious = () => selectStep(instance.step - 1);
  const onNext = () => selectStep(instance.step + 1);
  previousButton.addEventListener("click", onPrevious);
  nextButton.addEventListener("click", onNext);
  instance.listeners.push(
    () => previousButton.removeEventListener("click", onPrevious),
    () => nextButton.removeEventListener("click", onNext)
  );
  const onTabKeyDown = (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      const direction = event.key === "ArrowRight" ? 1 : -1;
      const nextIndex = (instance.step + direction + STEPS.length) % STEPS.length;
      selectStep(nextIndex);
      stepButtons[nextIndex].focus();
    }
  };
  tabList.addEventListener("keydown", onTabKeyDown);
  instance.listeners.push(() => tabList.removeEventListener("keydown", onTabKeyDown));

  instance.resize = () => resizeCanvas(instance);
  instance.resizeObserver = new ResizeObserver(instance.resize);
  instance.resizeObserver.observe(canvas);
  window.addEventListener("resize", instance.resize);
  instance.listeners.push(() => window.removeEventListener("resize", instance.resize));

  instance.motionChange = (event) => {
    instance.reduced = event.matches;
    startAnimation(instance);
  };
  if (instance.motionQuery.addEventListener) {
    instance.motionQuery.addEventListener("change", instance.motionChange);
    instance.listeners.push(() => instance.motionQuery.removeEventListener("change", instance.motionChange));
  } else if (instance.motionQuery.addListener) {
    instance.motionQuery.addListener(instance.motionChange);
    instance.listeners.push(() => instance.motionQuery.removeListener(instance.motionChange));
  }

  resizeCanvas(instance);
  startAnimation(instance);
  return {
    dispose() {
      stopAnimation(instance);
      instance.listeners.forEach((removeListener) => removeListener());
      instance.resizeObserver.disconnect();
    },
  };
}

export default function ({ parentElement }) {
  let instance = instances.get(parentElement);
  if (!instance) {
    instance = mount(parentElement);
    instances.set(parentElement, instance);
  }
  return () => {
    const mounted = instances.get(parentElement);
    if (mounted) {
      mounted.dispose();
      instances.delete(parentElement);
    }
  };
}
"""

@st.cache_resource
def register_storyboard_guide():
    return st.components.v2.component(
        "returnshield_storyboard_guide_v1",
        html=STORYBOARD_GUIDE_HTML,
        css=STORYBOARD_GUIDE_CSS,
        js=STORYBOARD_GUIDE_JS,
    )


STORYBOARD_GUIDE = register_storyboard_guide()


@st.cache_data
def load_cached_returns_data(csv_mtime):
    return load_returns_data(DEFAULT_CSV_PATH)


def get_returns_data():
    return load_cached_returns_data(os.path.getmtime(DEFAULT_CSV_PATH))


def invalidate_pending_surge():
    st.session_state["surge_request"] = None
    st.session_state["surge_decision"] = None
    st.session_state["surge_unavailable"] = None


def apply_scenario_preset():
    invalidate_pending_surge()
    selected_preset = st.session_state["scenario_preset"]
    preset = SCENARIO_PRESETS.get(selected_preset)
    if preset is None:
        st.session_state["custom_scenario_result"] = None
        st.session_state["custom_scenario_error"] = None
        return
    st.session_state["volume_multiplier"] = preset["volume_multiplier"]
    for station in STATIONS:
        st.session_state[WORKER_SLIDER_KEYS[station]] = preset["workers"][station]


def generate_custom_scenario():
    description = st.session_state.get("custom_scenario_description", "").strip()
    st.session_state["custom_scenario_result"] = None
    st.session_state["custom_scenario_error"] = None
    if not description:
        st.session_state["custom_scenario_error"] = (
            "Describe the custom scenario before generating it."
        )
        return

    try:
        baseline_arrival_rate = calculate_arrival_rate(get_returns_data())
        result = estimate_custom_scenario(
            description=description,
            baseline_arrival_rate=baseline_arrival_rate,
            min_mult=MIN_VOLUME_MULTIPLIER,
            max_mult=MAX_VOLUME_MULTIPLIER,
        )
    except Exception as error:
        st.session_state["custom_scenario_error"] = (
            f"AI scenario estimation failed ({type(error).__name__}): {error}"
        )
        return

    multiplier = round(
        min(
            max(result["volume_multiplier"], MIN_VOLUME_MULTIPLIER),
            MAX_VOLUME_MULTIPLIER,
        ),
        1,
    )
    is_festive = result["is_festive"]
    st.session_state["custom_scenario_volume_multiplier"] = multiplier
    st.session_state["custom_scenario_is_festive"] = is_festive
    st.session_state["custom_scenario_rationale"] = result["rationale"]
    st.session_state["custom_scenario_result"] = {
        "volume_multiplier": multiplier,
        "is_festive": is_festive,
        "rationale": result["rationale"],
    }
    st.session_state["volume_multiplier"] = multiplier
    st.session_state[PILLAR_STATE_KEYS[3]] = is_festive
    invalidate_pending_surge()


def get_pilot_assumptions():
    return {
        "pillar_1_mismatch_drop_pct": st.session_state.get(
            "pillar_1_mismatch_drop_pct",
            DEFAULT_PILOT_ASSUMPTIONS["pillar_1_mismatch_drop_pct"],
        ),
        "pillar_2_cod_rto_cut_pct": st.session_state.get(
            "pillar_2_cod_rto_cut_pct",
            DEFAULT_PILOT_ASSUMPTIONS["pillar_2_cod_rto_cut_pct"],
        ),
        "pillar_4_dark_store_cost_target_inr": st.session_state.get(
            "pillar_4_dark_store_cost_target_inr",
            DEFAULT_PILOT_ASSUMPTIONS["pillar_4_dark_store_cost_target_inr"],
        ),
        "pillar_5_cost_per_km_inr": st.session_state.get(
            "pillar_5_cost_per_km_inr",
            DEFAULT_PILOT_ASSUMPTIONS["pillar_5_cost_per_km_inr"],
        ),
    }


def get_pillar_flags():
    festive_preset = (
        st.session_state.get("scenario_preset") == "Diwali Mega Sale (5.5x)"
    )
    return {
        pillar: (
            bool(st.session_state.get(key, False))
            or (pillar == 3 and festive_preset)
        )
        for pillar, key in PILLAR_STATE_KEYS.items()
    }


def build_scenario_signature(volume_multiplier, pillar_flags, assumptions):
    return {
        "preset": st.session_state["scenario_preset"],
        "volume_multiplier": volume_multiplier,
        "pillars": tuple(pillar_flags[pillar] for pillar in range(1, 6)),
        "pilot_assumptions": tuple(sorted(assumptions.items())),
    }


def calculate_intervention_comparison(
    rows,
    workers,
    volume_multiplier,
    pillar_flags,
    pilot_assumptions,
):
    comparison = simulate_returnshield_interventions(
        rows,
        workers,
        volume_multiplier=volume_multiplier,
        pillar_flags=pillar_flags,
        pilot_assumptions=pilot_assumptions,
    )
    before_cost = sum(row["base_cycle_cost_inr"] for row in rows) / len(rows)
    if comparison["rows_after"]:
        after_cost_total = sum(
            min(
                row["base_cycle_cost_inr"],
                pilot_assumptions["pillar_4_dark_store_cost_target_inr"],
            )
            if (pillar_flags[4] and row["is_compact_eligible"])
            else row["base_cycle_cost_inr"]
            for row in comparison["rows_after"]
        )
        after_cost = after_cost_total / len(comparison["rows_after"])
    else:
        after_cost = 0.0

    comparison.update(
        {
            "before_unit_cycle_cost": before_cost,
            "after_unit_cycle_cost": after_cost,
            "boxes_stopped_before_dispatch": (
                comparison["before_arrival_rate"]
                - comparison["after_arrival_rate"]
            ),
            "after_arrival_factor": (
                comparison["after_arrival_rate"]
                / comparison["before_arrival_rate"]
                if comparison["before_arrival_rate"]
                else 1.0
            ),
            "festive_lock_enabled": pillar_flags[3],
            "b2b_transfer_enabled": pillar_flags[5],
        }
    )
    return comparison


def format_peak_utilization(metrics):
    station = metrics["primary_bottleneck_station"]
    utilization = metrics["stations"][station]["utilization_pct"]
    value = "∞%" if utilization == float("inf") else f"{utilization:.1f}%"
    return f"{value} · {station}"


def format_utilization_pct(value):
    return "∞%" if value == float("inf") else f"{value:.1f}%"


def build_bottleneck_playbook(
    metrics, effective_arrival_rate, workers, pillar_flags
):
    bn_station = metrics["primary_bottleneck_station"]
    station_metrics = metrics["stations"][bn_station]
    bn_util = station_metrics["utilization_pct"]
    bn_cap = station_metrics["capacity_boxes_per_hour"]
    bn_queue = station_metrics["queue_boxes"]
    bn_bpi = station_metrics["bottleneck_pressure_index"]
    station_arrival_rate = station_metrics["arrival_rate_boxes_per_hour"]
    station_workers = workers[bn_station]
    bpi_display = "∞" if bn_bpi == float("inf") else f"{bn_bpi:.0f}"
    queue_display = (
        "Unstable" if bn_queue == float("inf") else f"{bn_queue:.2f}"
    )
    live_metrics = (
        f"{bn_station} receives {station_arrival_rate:.2f} boxes/hr against "
        f"{bn_cap:.2f} boxes/hr capacity with {station_workers} workers "
        f"({format_utilization_pct(bn_util)} utilization, BPI "
        f"{bpi_display}/100, {queue_display} queued)."
    )

    if bn_util >= 100:
        status_label = "Overloaded"
        status_tone = "overloaded"
        throughput_deficit = effective_arrival_rate - bn_cap
        diagnosis = (
            f"{live_metrics} WIP is growing because effective arrivals exceed "
            f"capacity by {throughput_deficit:.2f} boxes/hr."
        )
    elif bn_util >= 85:
        status_label = "Strained"
        status_tone = "strained"
        remaining_capacity = max(0.0, bn_cap - station_arrival_rate)
        diagnosis = (
            f"{live_metrics} Queues are beginning to build, with only "
            f"{remaining_capacity:.2f} boxes/hr before capacity."
        )
    else:
        status_label = "Healthy"
        status_tone = "healthy"
        spare_capacity = max(
            0.0, 0.85 * bn_cap - effective_arrival_rate
        )
        if bn_util > 0:
            surge_multiplier = 85.0 / bn_util
            headroom = (
                f"The floor is not jammed today: {spare_capacity:.2f} "
                f"boxes/hr remain before 85%, and {bn_station} is first to "
                f"bottleneck at {surge_multiplier:.1f}x current volume."
            )
        else:
            headroom = (
                f"The floor is not jammed today: {spare_capacity:.2f} "
                f"boxes/hr remain before 85%; at 0.0% utilization, no finite "
                "current-volume multiplier is defined."
            )
        diagnosis = f"{live_metrics} {headroom}"

    if station_workers == 1 and bn_queue >= 0.5:
            diagnosis += (
                f" Low-headcount server-pooling risk: the waiting queue is "
                f"{queue_display} with only one worker."
            )

    donor_stations = [
        (
            station,
            metrics["stations"][station]["utilization_pct"],
        )
        for station in STATIONS
        if station != bn_station and workers[station] > 1
    ]
    all_stations_strained = all(
        metrics["stations"][station]["utilization_pct"] >= 85
        for station in STATIONS
    )
    if not donor_stations or all_stations_strained:
        staffing_solution = (
            "Use ⚡ Auto-Optimize Staffing, then approve the proposed "
            "temporary surge workers."
        )
    else:
        donor_station, donor_util = min(donor_stations, key=lambda item: item[1])
        staffing_solution = (
            f"Use ⚡ Auto-Optimize Staffing to shift a worker from "
            f"{donor_station} ({format_utilization_pct(donor_util)} "
            f"utilization) to {bn_station}."
        )

    pillar_actions = {
        "Receiving": {
            1: "Pillar 1 (Zero-3D Pre-Check) to block fit-mismatch returns before dock arrival",
            2: "Pillar 2 (UPI Lock & Pay) to reduce avoidable COD RTOs",
        },
        "Inspection": {
            1: "Pillar 1 (Zero-3D Pre-Check) to cut fit-mismatch arrivals",
            2: "Pillar 2 (UPI Lock & Pay) to reduce avoidable COD RTOs",
        },
        "Refurbish": {
            4: "Pillar 4 (Dark-Store Rerouting) to bypass compact sealed items",
            3: "Pillar 3 (Festive Lock & Retain) to retain occasion-wear as exchanges",
        },
        "Dispatch": {
            4: "Pillar 4 (Dark-Store Rerouting) to restock compact items hyperlocally",
            5: "Pillar 5 (Seller-to-Seller B2B Transfer) to avoid long-haul return shipping",
        },
    }
    relevant_pillars = pillar_actions[bn_station]
    off_pillar_actions = [
        action
        for pillar, action in relevant_pillars.items()
        if not pillar_flags.get(pillar, False)
    ]
    if off_pillar_actions:
        pillar_solution = "Turn on " + "; ".join(off_pillar_actions) + "."
        if bn_station == "Inspection":
            pillar_solution += (
                " Use Live AI Return Triage to pre-classify notes and cut "
                "grading time."
            )
    else:
        pillar_solution = (
            "Relevant pillars are already absorbing load; tune Pilot "
            "Assumptions or add headcount."
        )

    process_fixes = {
        "Receiving": (
            "Separate unopened RTOs from customer returns at dock scan so "
            "sealed boxes skip deep handling."
        ),
        "Inspection": (
            "Use barcode-linked AI note pre-triage and a 3-point fast grading "
            "checklist to reduce minutes per box."
        ),
        "Refurbish": (
            "Pre-kit standard packaging supplies at benches and route unopened "
            "Grade-A units straight to Dispatch."
        ),
        "Dispatch": (
            "Batch outbound restock by hyperlocal pin-code zone to cut "
            "per-box handoff time."
        ),
    }

    return {
        "status_label": status_label,
        "status_tone": status_tone,
        "diagnosis": diagnosis,
        "solutions": [
            {"title": "Staffing", "text": staffing_solution},
            {"title": "ReturnShield Pillar", "text": pillar_solution},
            {"title": "Floor Process", "text": process_fixes[bn_station]},
        ],
    }


def render_bottleneck_playbook(playbook):
    status_label = html.escape(playbook["status_label"])
    status_tone = html.escape(playbook["status_tone"])
    diagnosis = html.escape(playbook["diagnosis"])
    solution_tiles = "".join(
        (
            '<div class="rs-solution-tile">'
            f'<div class="rs-solution-title">{html.escape(solution["title"])}</div>'
            f'<p class="rs-solution-text">{html.escape(solution["text"])}</p>'
            "</div>"
        )
        for solution in playbook["solutions"]
    )
    st.markdown(
        f"""
        <section class="rs-bn-card">
          <div class="rs-bn-header">
            <div class="rs-bn-title">Bottleneck Diagnosis &amp; Solutions</div>
            <span class="rs-bn-status rs-pill-{status_tone}">{status_label}</span>
          </div>
          <p class="rs-bn-diagnosis">{diagnosis}</p>
          <div class="rs-solutions-grid">{solution_tiles}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def format_hours(value):
    return "Unstable" if value == float("inf") else f"{value:.2f}"


def format_bpi(value):
    return "∞" if value == float("inf") else f"{value:.0f}/100"


def build_what_changed_summary(comparison, financials, pillar_flags):
    sentences = []
    boxes_stopped = comparison["boxes_stopped_before_dispatch"]
    if boxes_stopped > 0:
        sentences.append(
            f"About {boxes_stopped:.2f} boxes/hr are avoided upstream before "
            "entering reverse logistics."
        )
    else:
        sentences.append(
            "Active pillars focus on recovery rather than cutting arrival volume."
        )

    before_peak = max(
        station["utilization_pct"]
        for station in comparison["before"]["stations"].values()
    )
    after_peak = max(
        station["utilization_pct"]
        for station in comparison["after"]["stations"].values()
    )
    if before_peak >= 100 and after_peak < 100:
        sentences.append(
            "Peak station is now below capacity, so the modeled queue no longer grows."
        )
    elif after_peak >= 100:
        sentences.append(
            f"Warehouse remains overloaded at {format_peak_utilization(comparison['after'])}."
        )
    else:
        sentences.append(
            f"{comparison['after']['primary_bottleneck_station']} is busiest at "
            f"{format_peak_utilization(comparison['after'])}."
        )

    pillars = comparison["audit_summary"]["pillars"]
    if pillar_flags[4]:
        pillar_4 = pillars["pillar_4"]
        sentences.append(
            f"Dark-Store Rerouting applies to {pillar_4['actioned_rows']} compact rows "
            f"(₹{pillar_4['savings']['target_cost_inr']:.0f} target)."
        )
    if pillar_flags[3]:
        pillar_3 = pillars["pillar_3"]
        sentences.append(
            f"Pillar 3 retains ₹{pillar_3['savings']['gmv_retained_inr']:,.0f} GMV "
            f"across {pillar_3['actioned_rows']} festive returns."
        )
    if pillar_flags[5]:
        pillar_5 = pillars["pillar_5"]
        sentences.append(
            f"Pillar 5 nets ₹{pillar_5['savings']['net_b2b_savings_inr']:,.0f} "
            f"across {pillar_5['actioned_rows']} interstate Grade-A rows."
        )

    annual_savings_crore = financials["annualized_savings_inr"] / 10_000_000
    sentences.append(
        f"Estimated seller benefit: ₹{financials['hourly_savings']:,.0f}/hr "
        f"(₹{annual_savings_crore:.2f} Cr/yr annualized)."
    )
    return " ".join(sentences)


def build_simulation_report_csv(metrics):
    report = io.StringIO(newline="")
    writer = csv.writer(report)
    writer.writerow(
        [
            "Station",
            "Workers",
            "Capacity/hr",
            "Utilization %",
            "WIP",
            "Lead Time (hrs)",
            "Queue (Lq)",
            "BPI (0-100)",
        ]
    )
    for station in STATIONS:
        station_metrics = metrics["stations"][station]
        utilization = station_metrics["utilization_pct"]
        writer.writerow(
            [
                station,
                station_metrics["workers"],
                f"{station_metrics['capacity_boxes_per_hour']:.2f}",
                "Unstable"
                if utilization == float("inf")
                else f"{utilization:.2f}",
                format_hours(station_metrics["wip_boxes"]),
                format_hours(station_metrics["lead_time_hours"]),
                (
                    "Unstable"
                    if station_metrics["queue_boxes"] == float("inf")
                    else f"{station_metrics['queue_boxes']:.2f}"
                ),
                (
                    "Unstable"
                    if station_metrics["bottleneck_pressure_index"]
                    == float("inf")
                    else f"{station_metrics['bottleneck_pressure_index']:.2f}"
                ),
            ]
        )
    return report.getvalue()


def optimize_staffing_sliders():
    invalidate_pending_surge()
    current_workers = {
        station: st.session_state[WORKER_SLIDER_KEYS[station]]
        for station in STATIONS
    }
    total_workers = sum(current_workers.values())
    volume_multiplier = st.session_state["volume_multiplier"]
    rows = get_returns_data()
    pillar_flags = get_pillar_flags()
    pilot_assumptions = get_pilot_assumptions()
    before_comparison = calculate_intervention_comparison(
        rows, current_workers, volume_multiplier, pillar_flags, pilot_assumptions
    )
    recommendation = optimize_staffing(
        total_workers=total_workers,
        rows=before_comparison["rows_after"],
        arrival_rate_boxes_per_hour=before_comparison["after_arrival_rate"],
    )
    for station in STATIONS:
        st.session_state[WORKER_SLIDER_KEYS[station]] = recommendation[station]
    st.session_state["optimized_staffing"] = recommendation
    balanced_comparison = calculate_intervention_comparison(
        rows, recommendation, volume_multiplier, pillar_flags, pilot_assumptions
    )
    balanced_metrics = balanced_comparison["after"]
    signature = build_scenario_signature(
        volume_multiplier, pillar_flags, pilot_assumptions
    )
    before_metrics = before_comparison["after"]
    before_utilization_pct = max(
        station["utilization_pct"]
        for station in before_metrics["stations"].values()
    )
    after_utilization_pct = max(
        station["utilization_pct"]
        for station in balanced_metrics["stations"].values()
    )
    before_bpi = before_metrics["peak_bottleneck_pressure_index"]
    after_bpi = balanced_metrics["peak_bottleneck_pressure_index"]
    st.session_state["optimization_comparison"] = {
        "before_utilization_pct": before_utilization_pct,
        "after_utilization_pct": after_utilization_pct,
        "before_bpi": before_bpi,
        "after_bpi": after_bpi,
        "before_lead_time_hours": before_metrics["total_lead_time_hours"],
        "after_lead_time_hours": balanced_metrics["total_lead_time_hours"],
        "extra_workers": 0,
        "total_workers": total_workers,
        "workers": dict(recommendation),
        "scenario_signature": signature,
    }

    peak_after_balancing = max(
        station["utilization_pct"]
        for station in balanced_metrics["stations"].values()
    )
    if peak_after_balancing < 85 and after_bpi < 65:
        return

    try:
        surge_workers = minimum_staffing_for_pressure(
            target_utilization_pct=85.0,
            target_bpi=65.0,
            rows=balanced_comparison["rows_after"],
            arrival_rate_boxes_per_hour=balanced_comparison[
                "after_arrival_rate"
            ],
        )
    except ValueError as error:
        st.session_state["surge_unavailable"] = str(error)
        return

    surge_total = sum(surge_workers.values())
    additional_workers = surge_total - total_workers
    if additional_workers <= 0:
        st.session_state["surge_unavailable"] = (
            "The pressure-based staffing targets do not require additional "
            "workers, but the balanced split still crosses a trigger threshold."
        )
        return

    surge_comparison = calculate_intervention_comparison(
        rows, surge_workers, volume_multiplier, pillar_flags, pilot_assumptions
    )
    surge_metrics = surge_comparison["after"]
    st.session_state["surge_request"] = {
        "current_total": total_workers,
        "additional_workers": additional_workers,
        "total_workers": surge_total,
        "workers": surge_workers,
        "after_utilization_pct": max(
            station["utilization_pct"]
            for station in surge_metrics["stations"].values()
        ),
        "after_bpi": surge_metrics["peak_bottleneck_pressure_index"],
        "after_lead_time_hours": surge_metrics["total_lead_time_hours"],
        "scenario_signature": signature,
    }


def approve_surge_hiring():
    request = st.session_state.get("surge_request")
    if not request:
        raise RuntimeError("There is no pending temporary staffing request.")

    for station in STATIONS:
        st.session_state[WORKER_SLIDER_KEYS[station]] = request["workers"][
            station
        ]
    st.session_state["optimized_staffing"] = dict(request["workers"])

    snapshot = st.session_state.get("optimization_comparison")
    if (
        not snapshot
        or snapshot["scenario_signature"] != request["scenario_signature"]
    ):
        raise RuntimeError("The staffing request no longer matches this scenario.")
    snapshot.update(
        {
            "after_utilization_pct": request["after_utilization_pct"],
            "after_bpi": request["after_bpi"],
            "after_lead_time_hours": request["after_lead_time_hours"],
            "extra_workers": request["additional_workers"],
            "total_workers": request["total_workers"],
            "workers": dict(request["workers"]),
        }
    )
    st.session_state["optimization_comparison"] = snapshot
    st.session_state["surge_request"] = None
    st.session_state["surge_decision"] = {
        "status": "approved",
        "additional_workers": request["additional_workers"],
        "total_workers": request["total_workers"],
    }


def keep_current_headcount():
    request = st.session_state.get("surge_request")
    if not request:
        raise RuntimeError("There is no pending temporary staffing request.")
    st.session_state["surge_request"] = None
    st.session_state["surge_decision"] = {
        "status": "kept",
        "current_total": request["current_total"],
    }


def render_impact_panel(comparison, financial_metrics, pillar_flags):
    before_station = comparison["before"]["primary_bottleneck_station"]
    after_station = comparison["after"]["primary_bottleneck_station"]
    before_peak = comparison["before"]["stations"][before_station][
        "utilization_pct"
    ]
    after_peak = comparison["after"]["stations"][after_station][
        "utilization_pct"
    ]
    summary_text = html.escape(
        build_what_changed_summary(comparison, financial_metrics, pillar_flags)
    )
    station_shift = html.escape(f"{before_station} → {after_station}")

    st.markdown(
        f"""
        <div class="rs-impact-card">
          <div class="rs-impact-head">
            <div class="rs-impact-title">ReturnShield Impact</div>
            <div class="rs-impact-sub">Before → After, active pillars</div>
          </div>
          <div class="rs-impact-grid">
            <div class="rs-tile">
              <div class="rs-tile-label">Arrivals/hr</div>
              <div class="rs-tile-val">
                <span class="rs-before">{comparison['before_arrival_rate']:.2f}</span>
                <span class="rs-arrow">→</span>
                <span class="rs-after">{comparison['after_arrival_rate']:.2f}</span>
              </div>
            </div>
            <div class="rs-tile">
              <div class="rs-tile-label">Peak Util.</div>
              <div class="rs-tile-val">
                <span class="rs-before">{format_utilization_pct(before_peak)}</span>
                <span class="rs-arrow">→</span>
                <span class="rs-after">{format_utilization_pct(after_peak)}</span>
              </div>
              <div class="rs-tile-meta">{station_shift}</div>
            </div>
            <div class="rs-tile">
              <div class="rs-tile-label">Unit Cycle Cost</div>
              <div class="rs-tile-val">
                <span class="rs-before">₹{comparison['before_unit_cycle_cost']:.0f}</span>
                <span class="rs-arrow">→</span>
                <span class="rs-after">₹{comparison['after_unit_cycle_cost']:.0f}</span>
              </div>
            </div>
            <div class="rs-tile">
              <div class="rs-tile-label">Est. Hourly Savings</div>
              <div class="rs-tile-val">
                <span class="rs-after">₹{financial_metrics['hourly_savings']:,.2f}</span>
              </div>
            </div>
          </div>
          <div class="rs-story">
            <div class="rs-story-title">What just changed?</div>
            <div class="rs-story-body">{summary_text}</div>
          </div>
          <div class="rs-impact-foot">
            Before uses all current-scenario CSV rows. After removes only
            deterministically selected eligible rows.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="ReturnShield | Operations",
    page_icon="📦",
    layout="wide",
)

theme_css_path = Path(__file__).parent / "ui_theme.css"
if theme_css_path.exists():
    st.markdown(
        "<style>" + theme_css_path.read_text(encoding="utf-8") + "</style>",
        unsafe_allow_html=True,
    )

st.session_state.setdefault("scenario_preset", "Normal Day (1.0x)")
st.session_state.setdefault("volume_multiplier", 1.0)
st.session_state.setdefault("surge_request", None)
st.session_state.setdefault("surge_decision", None)
st.session_state.setdefault("surge_unavailable", None)
for assumption_key, assumption_value in DEFAULT_PILOT_ASSUMPTIONS.items():
    st.session_state.setdefault(assumption_key, assumption_value)
for station in STATIONS:
    worker_key = WORKER_SLIDER_KEYS[station]
    st.session_state.setdefault(worker_key, DEFAULT_WORKERS[station])
    st.session_state[worker_key] = min(max(st.session_state[worker_key], 1), 20)

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("#### Scenario")
    st.selectbox(
        "Scenario Preset",
        options=[*SCENARIO_PRESETS, "Custom Scenario (AI)"],
        key="scenario_preset",
        on_change=apply_scenario_preset,
    )
    if st.session_state["scenario_preset"] == "Custom Scenario (AI)":
        st.text_area(
            "Describe the scenario",
            placeholder=(
                "e.g., Heavy Bengaluru monsoon delaying deliveries + "
                "weekend ethnic-wear flash sale"
            ),
            key="custom_scenario_description",
        )
        if st.button(
            "Generate Scenario",
            type="primary",
            width="stretch",
            key="generate_custom_scenario",
        ):
            generate_custom_scenario()
            st.rerun()

        scenario_error = st.session_state.get("custom_scenario_error")
        if scenario_error:
            st.error(scenario_error)
        custom_result = st.session_state.get("custom_scenario_result")
        if custom_result:
            festive_status = (
                "Triggered" if custom_result["is_festive"] else "Not triggered"
            )
            st.info(
                "**AI-estimated scenario input (not a historical benchmark)**  \n"
                f"**Multiplier:** {custom_result['volume_multiplier']:.1f}x · "
                f"**Festive Mode (Pillar 3):** {festive_status}  \n"
                f"**Rationale:** {custom_result['rationale']}"
            )

    volume_multiplier = st.slider(
        "Return Volume Multiplier",
        min_value=MIN_VOLUME_MULTIPLIER,
        max_value=MAX_VOLUME_MULTIPLIER,
        step=VOLUME_MULTIPLIER_STEP,
        format="%.1fx",
        key="volume_multiplier",
        on_change=invalidate_pending_surge,
    )

    st.divider()
    st.markdown("#### Staffing · workers per station")
    workers = {
        station: st.slider(
            station,
            min_value=1,
            max_value=20,
            step=1,
            key=WORKER_SLIDER_KEYS[station],
            on_change=invalidate_pending_surge,
        )
        for station in STATIONS
    }
    st.caption(f"Total headcount: {sum(workers.values())}")

    st.divider()
    prevention_tab, recovery_tab, pilot_tab = st.tabs(
        ["Phase A", "Phase B", "Pilot"]
    )
    with prevention_tab:
        st.caption("Phase A · Prevention")
        zero_3d_enabled = st.toggle(
            "Pillar 1: Zero-3D Pre-Check",
            help="Reduces only rows marked Fit / Size Mismatch; editable in the Pilot tab.",
            key=PILLAR_STATE_KEYS[1],
            on_change=invalidate_pending_surge,
        )
        upi_lock_enabled = st.toggle(
            "Pillar 2: UPI Lock & Pay",
            help="Reduces only COD RTO rows at or below the ₹10,000 Reserve Pay limit.",
            key=PILLAR_STATE_KEYS[2],
            on_change=invalidate_pending_surge,
        )
        festive_lock_enabled = st.toggle(
            "Pillar 3: Festive Lock & Retain",
            help="Retains eligible Fashion/Footwear customer-return GMV via exchange or credit. "
            "Auto-active in the Diwali preset.",
            key=PILLAR_STATE_KEYS[3],
            on_change=invalidate_pending_surge,
        )

    with recovery_tab:
        st.caption("Phase B · Hyperlocal Recovery")
        dark_store_enabled = st.toggle(
            "Pillar 4: Dark-Store Rerouting",
            help="Applies the editable cycle-cost target only to compact-eligible rows.",
            key=PILLAR_STATE_KEYS[4],
            on_change=invalidate_pending_surge,
        )
        b2b_transfer_enabled = st.toggle(
            "Pillar 5: Seller-to-Seller B2B Transfer",
            help="Applies the editable per-km rate only to Grade-A interstate rows >= 500 km.",
            key=PILLAR_STATE_KEYS[5],
            on_change=invalidate_pending_surge,
        )

    with pilot_tab:
        st.caption("Pilot Assumptions (Editable)")
        st.slider(
            "Pillar 1 mismatch drop (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="pillar_1_mismatch_drop_pct",
            on_change=invalidate_pending_surge,
        )
        st.slider(
            "Pillar 2 eligible COD-RTO cut (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="pillar_2_cod_rto_cut_pct",
            on_change=invalidate_pending_surge,
        )
        st.number_input(
            "Pillar 4 dark-store cost target (₹/row)",
            min_value=0.0,
            max_value=350.0,
            step=10.0,
            key="pillar_4_dark_store_cost_target_inr",
            on_change=invalidate_pending_surge,
        )
        st.number_input(
            "Pillar 5 transfer value (₹/km)",
            min_value=0.0,
            max_value=10.0,
            step=0.01,
            format="%.2f",
            key="pillar_5_cost_per_km_inr",
            on_change=invalidate_pending_surge,
        )


# --- Zone 1: Command Header & Surge Approval ---
title_column, optimize_column = st.columns(
    (2.8, 1.2), vertical_alignment="center"
)
with title_column:
    st.title("Returns Operations")
    st.caption("Reverse-logistics performance and staffing overview")
with optimize_column:
    st.button(
        "⚡ Auto-Optimize Staffing",
        type="primary",
        width="stretch",
        on_click=optimize_staffing_sliders,
        key="auto_optimize_staffing",
    )

surge_request = st.session_state.get("surge_request")
if surge_request:
    with st.container(border=True):
        st.warning(
            f"Surge exceeds current headcount ({surge_request['current_total']} "
            f"workers). Approve hiring +{surge_request['additional_workers']} "
            f"temporary workers (total {surge_request['total_workers']}) to "
            "clear the bottleneck?"
        )
        proposed_split = " · ".join(
            f"{station} {surge_request['workers'][station]}"
            for station in STATIONS
        )
        st.caption(
            f"Proposed split: {proposed_split} · Peak util: "
            f"{format_utilization_pct(surge_request['after_utilization_pct'])} "
            f"· Peak BPI: {format_bpi(surge_request['after_bpi'])}"
        )
        approve_col, keep_col, _ = st.columns((1.1, 1.1, 2.0))
        with approve_col:
            st.button(
                "Approve & Add Workers",
                type="primary",
                width="stretch",
                on_click=approve_surge_hiring,
                key="approve_surge_hiring",
            )
        with keep_col:
            st.button(
                "Keep Current Headcount",
                type="secondary",
                width="stretch",
                on_click=keep_current_headcount,
                key="keep_current_headcount",
            )
elif st.session_state.get("surge_unavailable"):
    st.warning(
        "No feasible surge plan under the 20-worker-per-station limit: "
        f"{st.session_state['surge_unavailable']}"
    )
elif st.session_state.get("surge_decision"):
    decision = st.session_state["surge_decision"]
    if decision["status"] == "approved":
        st.success(
            f"Approved +{decision['additional_workers']} temporary workers "
            f"(total {decision['total_workers']})."
        )
    else:
        st.info(
            "Kept current headcount. The rebalanced staffing split remains active."
        )


# --- Core Simulation ---
rows = get_returns_data()
pilot_assumptions = get_pilot_assumptions()
pillar_flags = get_pillar_flags()
comparison = calculate_intervention_comparison(
    rows, workers, volume_multiplier, pillar_flags, pilot_assumptions
)
rate = comparison["before_arrival_rate"]
effective_arrival_rate = comparison["after_arrival_rate"]
metrics = comparison["after"]
floor_metrics = comparison["after"]
financial_metrics = comparison["financial_metrics"]
audit_summary = comparison["audit_summary"]
pillars_active = any(pillar_flags.values())
overloaded = any(
    metrics["stations"][station]["utilization_pct"] >= 100
    for station in STATIONS
)

optimization_snapshot = st.session_state.get("optimization_comparison")
current_scenario_signature = build_scenario_signature(
    volume_multiplier, pillar_flags, pilot_assumptions
)
if (
    optimization_snapshot
    and optimization_snapshot["scenario_signature"] == current_scenario_signature
    and optimization_snapshot["workers"] == workers
):
    extra_workers = optimization_snapshot.get("extra_workers", 0)
    total_workers_after_optimize = optimization_snapshot.get(
        "total_workers", sum(workers.values())
    )
    headcount_change = (
        f"· +{extra_workers} temporary workers approved "
        f"(total {total_workers_after_optimize})"
        if extra_workers
        else "· 0 extra headcount"
    )
    before_util = optimization_snapshot["before_utilization_pct"]
    after_util = optimization_snapshot["after_utilization_pct"]
    before_bpi = optimization_snapshot["before_bpi"]
    after_bpi = optimization_snapshot["after_bpi"]
    before_lt = optimization_snapshot["before_lead_time_hours"]
    after_lt = optimization_snapshot["after_lead_time_hours"]
    st.markdown(
        f'<div class="rs-opt-bar">'
        f"Peak BPI {format_bpi(before_bpi)} → {format_bpi(after_bpi)} · "
        f"Util {format_utilization_pct(before_util)} → "
        f"{format_utilization_pct(after_util)} · Lead time "
        f"{format_hours(before_lt)} → {format_hours(after_lt)} hrs "
        f"{headcount_change}</div>",
        unsafe_allow_html=True,
    )


# --- Zone 2: Live Telemetry KPI Strip ---
kpi_columns = st.columns(4)
kpi_columns[0].metric(
    "Arrival Rate",
    f"{effective_arrival_rate:.2f} /hr",
    delta=(
        f"{effective_arrival_rate - rate:+.2f} vs baseline"
        if pillars_active and abs(effective_arrival_rate - rate) >= 0.005
        else None
    ),
    delta_color="inverse",
)
bn_station = metrics["primary_bottleneck_station"]
bn = metrics["stations"][bn_station]
bn_util = bn["utilization_pct"]
bn_q = bn["queue_boxes"]
bn_bpi = bn["bottleneck_pressure_index"]
if bn_util >= 100:
    bn_label = "Active Bottleneck (Overloaded)"
    bn_delta = (
        f"BPI ∞ · {format_utilization_pct(bn_util)} util · Queue growing"
    )
    bn_delta_color = "inverse"
elif bn_util >= 85 or bn_bpi >= 65:
    bn_label = "Active Bottleneck (High Pressure)"
    bn_delta = f"BPI {bn_bpi:.0f}/100 · {bn_util:.1f}% util · {bn_q:.1f} queued"
    bn_delta_color = "inverse"
else:
    bn_label = "Possible Bottleneck (If Volume Rises)"
    bn_delta = f"BPI {bn_bpi:.0f}/100 · {bn_util:.1f}% util · {bn_q:.2f} queued"
    bn_delta_color = "off"
kpi_columns[1].metric(
    bn_label,
    bn_station,
    delta=bn_delta,
    delta_color=bn_delta_color,
)
kpi_columns[2].metric(
    "Dock-to-Stock Lead Time",
    (
        "Overloaded (∞)"
        if overloaded
        else f"{format_hours(metrics['total_lead_time_hours'])} hrs"
    ),
)
kpi_columns[3].metric(
    "Total Floor WIP",
    (
        "Queue Growing"
        if overloaded
        else f"{format_hours(metrics['total_wip_boxes'])} boxes"
    ),
)

bottleneck_playbook = build_bottleneck_playbook(
    metrics,
    effective_arrival_rate,
    workers,
    pillar_flags,
)
render_bottleneck_playbook(bottleneck_playbook)

st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

# --- Zone 3: Live Floor Telemetry + ReturnShield Impact ---
sim_payload = {
    "worker_counts": [workers[station] for station in STATIONS],
    "utilization_pct": [
        (
            None
            if floor_metrics["stations"][station]["utilization_pct"]
            == float("inf")
            else round(floor_metrics["stations"][station]["utilization_pct"], 1)
        )
        for station in STATIONS
    ],
    "effective_arrival_rate": effective_arrival_rate,
    "dark_store_rerouting_active": dark_store_enabled,
}

if pillars_active:
    telemetry_col, impact_col = st.columns((1.95, 1.05), gap="medium")
    with telemetry_col:
        WAREHOUSE_SIMULATION(
            data=sim_payload,
            key="warehouse_floor_sim",
            width="stretch",
            height=370,
        )
        with st.expander(
            "How the Live Floor Works · Step-by-Step Animation",
            expanded=False,
        ):
            STORYBOARD_GUIDE(
                key="storyboard_guide",
                width="stretch",
                height=265,
            )
    with impact_col:
        with st.container(border=True):
            render_impact_panel(comparison, financial_metrics, pillar_flags)
else:
    WAREHOUSE_SIMULATION(
        data=sim_payload,
        key="warehouse_floor_sim",
        width="stretch",
        height=405,
    )
    with st.expander(
        "How the Live Floor Works · Step-by-Step Animation",
        expanded=False,
    ):
        STORYBOARD_GUIDE(
            key="storyboard_guide",
            width="stretch",
            height=265,
        )

st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

# --- Zone 4: Station Utilization & Disposition Breakdown ---
chart_columns = st.columns((1.25, 1.0), gap="medium")

station_utilizations = [
    floor_metrics["stations"][station]["utilization_pct"]
    for station in STATIONS
]
utilization_colors = [
    "#FF4B4B" if utilization >= 85 else "#4F7DF3"
    for utilization in station_utilizations
]
utilization_chart = go.Figure(
    go.Bar(
        x=list(STATIONS),
        y=[
            min(value, 140) if value == float("inf") else value
            for value in station_utilizations
        ],
        marker=dict(color=utilization_colors, cornerradius=6),
        text=[
            "Unstable" if value == float("inf") else f"{value:.1f}%"
            for value in station_utilizations
        ],
        textposition="outside",
        textfont=dict(color="#E6EAF0", size=11),
        cliponaxis=False,
        hovertemplate="%{x}: %{text}<extra></extra>",
    )
)
utilization_chart.add_hline(
    y=100,
    line_dash="dash",
    line_color="#64748B",
    annotation_text="100% capacity",
    annotation_position="top right",
    annotation_font=dict(color="#8B95A5", size=11),
)
utilization_chart.update_layout(
    title=dict(
        text="Station Utilization",
        font=dict(color="#F8FAFC", size=15),
        x=0.01,
    ),
    font=dict(color="#E6EAF0"),
    template="plotly_dark",
    yaxis_title=None,
    xaxis_title=None,
    xaxis=dict(tickfont=dict(color="#8B95A5", size=11), showgrid=False),
    yaxis=dict(
        rangemode="tozero",
        tickfont=dict(color="#8B95A5", size=11),
        gridcolor="rgba(255, 255, 255, 0.06)",
    ),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=28, r=18, t=48, b=24),
    height=330,
    showlegend=False,
)

active_rows = comparison["rows_after"] or rows
disposition_counts = Counter(row["disposition"] for row in active_rows)
disposition_values = [disposition_counts.get(name, 0) for name in DISPOSITIONS]
total_dispositions = sum(disposition_values) or 1
disposition_labels = [
    f"{name}  {(count / total_dispositions) * 100:.1f}%"
    for name, count in zip(DISPOSITIONS, disposition_values)
]
disposition_chart = go.Figure(
    go.Pie(
        labels=disposition_labels,
        values=disposition_values,
        hole=0.62,
        marker=dict(
            colors=["#4F7DF3", "#10B981", "#F59E0B", "#FF4B4B"],
            line=dict(color="#11151C", width=2),
        ),
        textinfo="none",
        hovertemplate="%{label}<br>%{value} rows<extra></extra>",
        sort=False,
        domain=dict(x=[0.0, 0.54], y=[0.06, 0.90]),
    )
)
disposition_chart.update_layout(
    title=dict(
        text="Disposition Breakdown",
        font=dict(color="#F8FAFC", size=15),
        x=0.01,
    ),
    font=dict(color="#E6EAF0"),
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=16, r=16, t=48, b=16),
    height=330,
    legend=dict(
        orientation="v",
        x=0.58,
        y=0.5,
        xanchor="left",
        yanchor="middle",
        bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1", size=12),
        itemsizing="constant",
    ),
)

with chart_columns[0]:
    with st.container(border=True):
        st.plotly_chart(utilization_chart, width="stretch")
with chart_columns[1]:
    with st.container(border=True):
        st.plotly_chart(disposition_chart, width="stretch")

# --- Zone 5: Financial Recovery & P&L ---
st.divider()
st.subheader("Financial Recovery & P&L")
financial_columns = st.columns(4)
financial_columns[0].metric(
    "Hourly Labor Cost",
    f"₹{financial_metrics['hourly_labor_cost_inr']:,.0f}/hr",
)
financial_columns[1].metric(
    "Recovered Inventory Value/hr",
    f"₹{financial_metrics['recovered_inventory_value_per_hour']:,.0f}/hr",
)
financial_columns[2].metric(
    "Logistics Bleed/hr (Before → After)",
    (
        f"₹{financial_metrics['before_bleed_per_hour']:,.0f} → "
        f"₹{financial_metrics['after_bleed_per_hour']:,.0f}"
    ),
)
financial_columns[3].metric(
    "Annualized Savings (₹ Cr/yr)",
    (
        f"₹{max(financial_metrics['annualized_savings_inr'] / 10_000_000, 0.0) + 0.0:.2f}"
        if abs(financial_metrics["annualized_savings_inr"]) >= 50_000
        else "₹0.00"
    ),
)
st.caption(
    "Recovery and savings use the current CSV rows and displayed pilot "
    "assumptions. Pillar 5 savings are distance × editable ₹/km less ₹40 "
    "local transfer and ₹15 hub QC; negative savings are floored at zero. "
    "Annualization assumes 16 operating hours/day for 365 days."
)

# --- Zone 6: AI Floor Assistant, Export & Audit ---
st.divider()
st.subheader("AI Floor Assistant")
with st.container(border=True):
    triage_tab, copilot_tab = st.tabs(
        ["Live AI Return Triage", "AI Operations Copilot"]
    )

    with triage_tab:
        customer_note = st.text_area(
            "Customer return note",
            placeholder="Paste the customer's note about the returned item...",
            key="ai_customer_note",
        )
        triage_columns = st.columns(2)
        with triage_columns[0]:
            category = st.selectbox(
                "Product category",
                (
                    "Fashion & Apparel",
                    "Footwear",
                    "Home & Kitchen",
                    "Electronics & Accessories",
                    "Beauty & Personal Care",
                    "Books & FMCG",
                ),
                key="ai_return_category",
            )
        with triage_columns[1]:
            item_value_inr = st.number_input(
                "Item value (INR)",
                min_value=0.0,
                value=5000.0,
                step=500.0,
                key="ai_item_value",
            )

        if st.button(
            "Triage Package", type="secondary", key="triage_package"
        ):
            if not customer_note.strip():
                st.warning(
                    "Enter a customer note before triaging the package."
                )
            else:
                try:
                    triage = triage_return_note(
                        customer_note, category, item_value_inr
                    )
                except Exception as error:
                    st.error(
                        f"AI return triage failed ({type(error).__name__}): {error}"
                    )
                else:
                    st.subheader(triage["recommended_disposition"])
                    st.metric(
                        "Estimated Inspection Time Saved",
                        f"{triage['estimated_inspection_time_saved_mins']} mins",
                    )
                    st.write(triage["floor_routing_reason"])

    with copilot_tab:
        st.caption(
            "Recommendations use the current scenario controls and live floor metrics."
        )
        if st.button(
            "Analyze Current Floor",
            type="secondary",
            key="analyze_current_floor",
        ):
            bottleneck = metrics["primary_bottleneck_station"]
            bottleneck_utilization = metrics["stations"][bottleneck][
                "utilization_pct"
            ]
            utilization_summary = (
                "Unstable"
                if bottleneck_utilization == float("inf")
                else round(bottleneck_utilization, 1)
            )
            metrics_summary = {
                "arrival_rate_boxes_per_hour": round(
                    effective_arrival_rate, 2
                ),
                "bottleneck_station": bottleneck,
                "bottleneck_utilization_pct": utilization_summary,
                "bottleneck_pressure_index": (
                    "Unstable"
                    if metrics["peak_bottleneck_pressure_index"]
                    == float("inf")
                    else round(metrics["peak_bottleneck_pressure_index"], 1)
                ),
                "total_wip_boxes": format_hours(metrics["total_wip_boxes"]),
                "total_lead_time_hours": format_hours(
                    metrics["total_lead_time_hours"]
                ),
                "station_utilization_pct": {
                    station: format_utilization_pct(
                        metrics["stations"][station]["utilization_pct"]
                    )
                    for station in STATIONS
                },
                "queue_boxes": {
                    station: (
                        "Unstable"
                        if metrics["stations"][station]["queue_boxes"]
                        == float("inf")
                        else round(
                            metrics["stations"][station]["queue_boxes"], 2
                        )
                    )
                    for station in STATIONS
                },
                "audit_summary": {
                    "dataset_rows": audit_summary["dataset_rows"],
                    "after_rows": audit_summary["after_rows"],
                    "unique_eliminated_rows": audit_summary[
                        "unique_eliminated_rows"
                    ],
                    "pillars": {
                        name: {
                            "eligible_rows": details["eligible_rows"],
                            "actioned_rows": details["actioned_rows"],
                            "eliminated_rows": details["eliminated_rows"],
                        }
                        for name, details in audit_summary["pillars"].items()
                    },
                },
            }
            try:
                recommendations = generate_floor_brief(metrics_summary)
            except Exception as error:
                st.error(
                    f"AI operations analysis failed ({type(error).__name__}): {error}"
                )
            else:
                for index, recommendation in enumerate(
                    recommendations, start=1
                ):
                    st.markdown(f"{index}. {recommendation}")

st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
st.download_button(
    "Download Simulation Report (CSV)",
    data=build_simulation_report_csv(metrics),
    file_name="returnshield_simulation_report.csv",
    mime="text/csv",
    width="stretch",
)

with st.expander("Data Sources, Methodology & Cohort Audit"):
    audit_tab, benchmarks_tab, assumptions_tab = st.tabs(
        [
            "Live CSV Audit",
            "Cited 2026 Industry Benchmarks",
            "Pilot Assumptions vs. Verified Facts",
        ]
    )

    with audit_tab:
        st.caption(
            f"Seeded dataset: {audit_summary['dataset_rows']:,} rows · "
            f"{audit_summary['after_rows']:,} remain after active volume "
            f"interventions · {audit_summary['unique_eliminated_rows']:,} "
            "unique rows eliminated. Counts are row-exact; money totals are "
            "sums over this sample."
        )
        pillar_labels = {
            "pillar_1": (
                "Pillar 1 — Fit / Size Mismatch",
                "return_reason == Fit / Size Mismatch",
            ),
            "pillar_2": (
                "Pillar 2 — COD RTO / Reserve Pay",
                "COD + RTO + item value <= ₹10,000",
            ),
            "pillar_3": (
                "Pillar 3 — Festive customer returns",
                "Festive eligible + Customer Return",
            ),
            "pillar_4": (
                "Pillar 4 — Compact rerouting",
                "is_compact_eligible == True",
            ),
            "pillar_5": (
                "Pillar 5 — Interstate B2B",
                "Grade A + interstate + distance >= 500 km",
            ),
        }
        pillar_audit_rows = []
        eligible_by_id = {}
        actioned_by_id = {}
        eliminated_by_id = {}
        for pillar_key, (label, eligibility) in pillar_labels.items():
            details = audit_summary["pillars"][pillar_key]
            savings = details["savings"]
            eligible_ids = set(details["eligible_return_ids"])
            actioned_ids = set(details["actioned_return_ids"])
            eliminated_ids = set(details["eliminated_return_ids"])
            for return_id in eligible_ids:
                eligible_by_id.setdefault(return_id, []).append(label)
            for return_id in actioned_ids:
                actioned_by_id.setdefault(return_id, []).append(label)
            for return_id in eliminated_ids:
                eliminated_by_id[return_id] = label

            other_savings = savings.get(
                "recovered_value_uplift_inr",
                savings.get("net_b2b_savings_inr", 0.0),
            )
            sample_savings = savings.get(
                "sample_total_savings_inr",
                savings.get(
                    "recovered_value_uplift_inr",
                    savings.get(
                        "cycle_cost_savings_inr",
                        savings.get("net_b2b_savings_inr", 0.0),
                    ),
                ),
            )
            pillar_audit_rows.append(
                {
                    "Pillar": label,
                    "Eligibility rule": eligibility,
                    "Eligible rows": details["eligible_rows"],
                    "Actioned rows": details["actioned_rows"],
                    "Eliminated rows": details["eliminated_rows"],
                    "Eligible item value (₹)": round(
                        details["eligible_item_value_inr"], 2
                    ),
                    "Actioned item value (₹)": round(
                        details["actioned_item_value_inr"], 2
                    ),
                    "Eliminated item value (₹)": round(
                        details["eliminated_item_value_inr"], 2
                    ),
                    "Cycle cost saved (₹/sample)": round(
                        savings.get("cycle_cost_savings_inr", 0.0), 2
                    ),
                    "RTO loss avoided (₹/sample)": round(
                        savings.get("rto_loss_savings_inr", 0.0), 2
                    ),
                    "GMV retained (₹/sample)": round(
                        savings.get("gmv_retained_inr", 0.0), 2
                    ),
                    "Recovery uplift / B2B net (₹/sample)": round(
                        other_savings, 2
                    ),
                    "Total modeled savings (₹/sample)": round(
                        sample_savings, 2
                    ),
                    "Hourly contribution (₹/hr)": round(
                        savings.get(
                            "hourly_savings_inr",
                            savings.get(
                                "hourly_recovered_value_uplift_inr", 0.0
                            ),
                        ),
                        2,
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(pillar_audit_rows),
            hide_index=True,
            width="stretch",
        )

        service_time_rows = [
            {
                "Station": station,
                "Baseline weighted service time (mins)": round(
                    audit_summary[
                        "baseline_weighted_station_service_times_mins"
                    ][station],
                    2,
                ),
                "After weighted service time (mins)": round(
                    audit_summary[
                        "after_weighted_station_service_times_mins"
                    ][station],
                    2,
                ),
            }
            for station in STATIONS
        ]
        st.dataframe(
            pd.DataFrame(service_time_rows),
            hide_index=True,
            width="stretch",
        )

        row_ledger = []
        for row in rows:
            return_id = row["return_id"]
            eligible_pillars = eligible_by_id.get(return_id, [])
            if not eligible_pillars:
                continue
            row_ledger.append(
                {
                    "return_id": return_id,
                    "flow_type": row["flow_type"],
                    "category": row["category"],
                    "payment_mode": row["payment_mode"],
                    "return_reason": row["return_reason"],
                    "item_value_inr": row["item_value_inr"],
                    "base_cycle_cost_inr": row["base_cycle_cost_inr"],
                    "rto_loss_inr": row["rto_loss_inr"],
                    "is_compact_eligible": row["is_compact_eligible"],
                    "is_festive_eligible": row["is_festive_eligible"],
                    "is_b2b_eligible": row["is_b2b_eligible"],
                    "eligible_pillars": " · ".join(eligible_pillars),
                    "actioned_pillars": " · ".join(
                        actioned_by_id.get(return_id, [])
                    ),
                    "eliminated_by": eliminated_by_id.get(return_id, ""),
                }
            )
        with st.expander("Trace eligible rows to return_id"):
            st.dataframe(
                pd.DataFrame(row_ledger),
                hide_index=True,
                width="stretch",
            )

    with benchmarks_tab:
        benchmark_rows = [
            {
                "KPI type": "RTO",
                "Reported benchmark": (
                    "COD 37.51% vs prepaid 5.28%; blended Metro 6.6% to "
                    "Tier 3+ 12.0%"
                ),
                "Cohort / definition": (
                    "ClickPost FY26 D2C network; payment-mode and city-tier "
                    "cuts are kept separate"
                ),
                "Citation": "ClickPost FY26 (Nov 2026)",
                "Citation URL": "https://www.clickpost.ai/blog",
                "Evidence status": "Claim supplied in brief; report page not independently verified",
            },
            {
                "KPI type": "NDR first-failure reasons",
                "Reported benchmark": (
                    "COD refusal 28–38%; address 18–26%; unreachable "
                    "14–20%; fake 6–12%"
                ),
                "Cohort / definition": "ClickPost FY26 D2C network NDR mix",
                "Citation": "ClickPost FY26 (Nov 2026)",
                "Citation URL": "https://www.clickpost.ai/blog",
                "Evidence status": "Claim supplied in brief; report page not independently verified",
            },
            {
                "KPI type": "Customer returns",
                "Reported benchmark": (
                    "Fashion returns 20–25%; reverse logistics 5–7% of "
                    "order value"
                ),
                "Cohort / definition": (
                    "Unicommerce FY23/FY26; cost share is not a return or "
                    "RTO rate"
                ),
                "Citation": "Unicommerce FY23 / FY26",
                "Citation URL": "https://www.unicommerce.com/blog/",
                "Evidence status": "Claim supplied in brief; report page not independently verified",
            },
            {
                "KPI type": "Undelivered shipments (not RTO)",
                "Reported benchmark": "COD 24.15% vs prepaid 3.61%",
                "Cohort / definition": "Meesho H1 FY26 prospectus",
                "Citation": "Meesho H1 FY26 prospectus",
                "Citation URL": "https://investor.meesho.com/",
                "Evidence status": "Claim supplied in brief; prospectus page not independently verified",
            },
            {
                "KPI type": "RTO loss",
                "Reported benchmark": "₹200–₹250 on a ₹1,000 order",
                "Cohort / definition": "GoKwik estimate; value-scaled in synthetic rows",
                "Citation": "GoKwik",
                "Citation URL": "https://www.gokwik.co/",
                "Evidence status": "Claim supplied in brief; source page not independently verified",
            },
            {
                "KPI type": "Festive apparel customer returns",
                "Reported benchmark": "25–30% estimate",
                "Cohort / definition": "Grant Thornton Bharat, Oct 2026",
                "Citation": "Grant Thornton Bharat (Oct 2026)",
                "Citation URL": "https://www.grantthornton.in/en/insights/",
                "Evidence status": "Claim supplied in brief; report page not independently verified",
            },
            {
                "KPI type": "Operational methodology",
                "Reported benchmark": "No numeric rate applied",
                "Cohort / definition": "Base.com 2026 returns workflow context",
                "Citation": "Base.com (2026)",
                "Citation URL": "https://base.com/",
                "Evidence status": "Context only; no model input",
            },
            {
                "KPI type": "Product identification",
                "Reported benchmark": "No numeric rate applied",
                "Cohort / definition": "GS1 India standards context",
                "Citation": "GS1 India",
                "Citation URL": "https://www.gs1india.org/",
                "Evidence status": "Context only; no model input",
            },
            {
                "KPI type": "Returns research context",
                "Reported benchmark": "No numeric rate applied",
                "Cohort / definition": "Coresight research context",
                "Citation": "Coresight Research",
                "Citation URL": "https://coresight.com/",
                "Evidence status": "Context only; no model input",
            },
            {
                "KPI type": "UPI Reserve Pay limit",
                "Reported benchmark": "₹10,000 item-value eligibility cap",
                "Cohort / definition": (
                    "Reuters/NPCI Sep 2026 reference; program limit, not a "
                    "return rate"
                ),
                "Citation": "Reuters / NPCI (Sep 2026)",
                "Citation URL": "https://www.npci.org.in/what-we-do/upi/product-overview",
                "Evidence status": "Claim supplied in brief; exact announcement not independently verified",
            },
        ]
        st.dataframe(
            pd.DataFrame(benchmark_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Citation URL": st.column_config.LinkColumn(
                    "Citation URL",
                    display_text="Open source hub",
                )
            },
        )
        st.warning(
            "Numeric industry claims above were supplied in the task brief. "
            "The original report pages were not independently retrievable "
            "during this implementation, so they are labeled as reported, "
            "not verified; they are not silently treated as pilot facts."
        )

    with assumptions_tab:
        rto_rows = [row for row in rows if row["flow_type"] == "RTO"]
        customer_return_rows = [
            row for row in rows if row["flow_type"] == "Customer Return"
        ]
        cod_rows = [row for row in rows if row["payment_mode"] == "COD"]
        prepaid_rows = [row for row in rows if row["payment_mode"] == "Prepaid"]
        dataset_facts = pd.DataFrame(
            [
                {
                    "Type": "Dataset-derived (synthetic sample)",
                    "Item": "Rows / RTO / Customer Return",
                    "Value": (
                        f"{len(rows)} / {len(rto_rows)} / "
                        f"{len(customer_return_rows)}"
                    ),
                    "Basis": "Exact counts from returns_data.csv",
                },
                {
                    "Type": "Dataset-derived (synthetic sample)",
                    "Item": "COD / Prepaid rows",
                    "Value": f"{len(cod_rows)} / {len(prepaid_rows)}",
                    "Basis": "Exact counts from returns_data.csv",
                },
                {
                    "Type": "Editable pilot assumption",
                    "Item": "Pillar 1 mismatch drop",
                    "Value": f"{pilot_assumptions['pillar_1_mismatch_drop_pct']:.0f}%",
                    "Basis": "Only Fit / Size Mismatch rows",
                },
                {
                    "Type": "Editable pilot assumption",
                    "Item": "Pillar 2 eligible COD-RTO cut",
                    "Value": f"{pilot_assumptions['pillar_2_cod_rto_cut_pct']:.0f}%",
                    "Basis": "COD + RTO + item value <= ₹10,000",
                },
                {
                    "Type": "Editable pilot assumption",
                    "Item": "Pillar 4 unit-cost target",
                    "Value": f"₹{pilot_assumptions['pillar_4_dark_store_cost_target_inr']:.2f}",
                    "Basis": "Compact-eligible rows; capped at each row's baseline cost",
                },
                {
                    "Type": "Editable pilot assumption",
                    "Item": "Pillar 5 haul value",
                    "Value": f"₹{pilot_assumptions['pillar_5_cost_per_km_inr']:.2f}/km",
                    "Basis": "Distance × rate − ₹40 transfer − ₹15 hub QC; floor at zero",
                },
                {
                    "Type": "Fixed reported program parameter",
                    "Item": "UPI Reserve Pay cap",
                    "Value": "₹10,000",
                    "Basis": "Eligibility cap; verify source before production use",
                },
            ]
        )
        st.dataframe(
            dataset_facts,
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            "The CSV is synthetic and reproducible (`SEED=2026`, 2,000 rows). "
            "The generated COD/Prepaid split is a sampling target, not a "
            "verified market mix. ClickPost RTO, Meesho undelivered, and "
            "Unicommerce customer-return rates use different cohorts and "
            "denominators; the app keeps those labels separate."
        )
        st.markdown("**Queueing model**")
        st.latex(r"L = \lambda W")
        st.caption(
            "Little's Law: average work-in-process L equals arrival rate λ "
            "times average time in system W."
        )
        st.latex(
            r"BPI_i = 100 \cdot (0.60 \cdot \rho_i + 0.40 \cdot Q_i), "
            r"\quad Q_i = \frac{L_{q,i}}{L_{q,i} + c_i}"
        )
        st.caption(
            "BPI combines server utilization with waiting-queue pressure "
            "relative to each station's workers."
        )
        st.latex(
            r"\rho = \frac{\lambda}{c\mu}, \qquad "
            r"P_0 = \left[\sum_{n=0}^{c-1}\frac{a^n}{n!} "
            r"+ \frac{a^c}{c!(1-\rho)}\right]^{-1}, \qquad "
            r"P_{\mathrm{wait}} = \frac{a^c}{c!(1-\rho)}P_0"
        )
        st.latex(
            r"W_q = \frac{P_{\mathrm{wait}}}{c\mu-\lambda}, \qquad "
            r"W = \frac{1}{\mu}+W_q"
        )
        st.caption(
            "Erlang-C assumptions: Poisson arrivals, exponential service, "
            "identical parallel workers, first-come first-served, and "
            "utilization below 100%. Here μ is per-worker service rate, c is "
            "workers, and a = λ/μ."
        )