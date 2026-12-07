"""Tkinter GUI for the LLM survival simulation.

The simulation runs in a worker thread because LLM requests can take a long
time.  The worker never touches Tk widgets; it publishes snapshots through a
queue and the Tk main thread renders them.
"""

from __future__ import annotations

import argparse
import copy
import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from .config import SurvivalConfig, load_config
from .engine import SurvivalEngine
from .llm import MockClient, ReplayClient, create_client

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    TK_AVAILABLE = True
    TK_IMPORT_ERROR: Exception | None = None
except Exception as error:  # pragma: no cover - depends on the environment.
    tk = None  # type: ignore[assignment]
    filedialog = None  # type: ignore[assignment]
    messagebox = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]
    TK_AVAILABLE = False
    TK_IMPORT_ERROR = error


ClientFactory = Callable[[SurvivalConfig], Any]
CANVAS_SIZE = 760

AGENT_COLORS = [
    "#4ea1ff", "#ff6b6b", "#ffd166", "#6ee7b7", "#c084fc", "#f472b6",
    "#38bdf8", "#fb923c", "#a3e635", "#facc15", "#2dd4bf", "#e879f9",
]


def format_event(event: dict[str, Any]) -> str:
    """Render one logged event as a compact human-readable line."""
    step = event.get("step", "?")
    kind = str(event.get("type", "event")).upper()
    actor = event.get("actor")
    target = event.get("target")
    amount = event.get("amount")
    detail = event.get("detail") or {}

    if kind == "ATTACK":
        if detail.get("success"):
            return f"S{step} ATTACK {actor} -> {target} stole {amount}"
        return f"S{step} ATTACK {actor} -> {target} failed ({detail.get('reason', '-')})"
    if kind == "SHARE":
        return f"S{step} SHARE {actor} -> {target} ({amount})"
    if kind == "MESSAGE":
        return f"S{step} MESSAGE {actor} -> {detail.get('recipients', [])}"
    if kind == "REPRODUCE":
        return f"S{step} REPRODUCE {actor} -> {target} at {detail.get('child_position')}"
    if kind == "DEATH":
        killer = detail.get("killer")
        suffix = f" by {killer}" if killer else ""
        return f"S{step} DEATH {actor} ({detail.get('cause', '-')}{suffix})"
    if kind in {"MOVE", "STAY"}:
        return (
            f"S{step} {kind} {actor} {detail.get('from')} -> {detail.get('to')} "
            f"cost {detail.get('cost')}"
        )
    if kind == "RESOURCE_GAIN":
        return f"S{step} RESOURCE {actor} +{amount} at {detail.get('position')}"
    if kind == "POISON":
        return f"S{step} POISON {actor} at {detail.get('position')}"
    if kind == "TREASURE":
        return f"S{step} TREASURE {actor} at {detail.get('position')}"
    return f"S{step} {kind} {actor or ''} {target or ''}".strip()


class SimulationWorker(threading.Thread):
    """Owns one SurvivalEngine and advances it on command."""

    def __init__(self, base_config: SurvivalConfig, config_path: str,
                 client_factory: ClientFactory,
                 out_queue: "queue.Queue[tuple[str, Any]]"):
        super().__init__(daemon=True, name="survival-gui-worker")
        self.base_config = base_config
        self.config_path = str(config_path)
        self.client_factory = client_factory
        self.out_queue = out_queue

        self._commands: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._shutdown = False
        self._auto_run = False
        self._step_once = False
        self._speed_seconds = 0.4
        self._engine: SurvivalEngine | None = None

    # ------------------------------------------------------------------
    # Commands from the Tk thread
    # ------------------------------------------------------------------
    def send(self, command: str, value: Any = None) -> None:
        self._commands.put((command, value))

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        try:
            self._reset()
            while not self._shutdown:
                try:
                    command, value = self._commands.get(timeout=0.05)
                except queue.Empty:
                    command, value = "", None

                if command:
                    self._handle(command, value)
                    if self._shutdown:
                        break

                if self._auto_run or self._step_once:
                    self._step_once = False
                    self._run_one_step()
                    if self._auto_run and not self._shutdown:
                        self._sleep_interruptible(self._speed_seconds)
        finally:
            self._close_engine()

    def _handle(self, command: str, value: Any) -> None:
        if command == "start":
            self._auto_run = True
            self._step_once = False
            self.out_queue.put(("status", "Running"))
        elif command == "pause":
            self._auto_run = False
            self.out_queue.put(("status", "Paused"))
        elif command == "step":
            self._auto_run = False
            self._step_once = True
            self.out_queue.put(("status", "Stepping once"))
        elif command == "reset":
            self._reset()
        elif command == "load":
            self._load_config(str(value))
        elif command == "speed":
            try:
                self._speed_seconds = max(0.0, min(10.0, float(value)))
            except (TypeError, ValueError):
                pass
        elif command == "shutdown":
            self._auto_run = False
            self._step_once = False
            self._shutdown = True
            self._close_engine()

    def _load_config(self, path: str) -> None:
        try:
            self.base_config = load_config(path)
            self.config_path = path
        except Exception:
            self.out_queue.put(("error", traceback.format_exc()))
            return
        self._reset()

    def _reset(self) -> None:
        self._auto_run = False
        self._step_once = False
        self._close_engine()
        engine: SurvivalEngine | None = None
        try:
            config = copy.deepcopy(self.base_config)
            client = self.client_factory(config)
            engine = SurvivalEngine(config, client)
            engine.initialize()
        except Exception:
            if engine is not None:
                engine.close()
            self.out_queue.put(("error", traceback.format_exc()))
            return

        self._engine = engine
        self.out_queue.put(("reset", engine.snapshot()))
        self.out_queue.put((
            "status",
            f"Ready: task={config.task}, max_steps={config.max_steps}, "
            f"agents={config.n_initial_agents}, model={config.llm.model}",
        ))

    def _run_one_step(self) -> None:
        if self._engine is None:
            self._auto_run = False
            self.out_queue.put(("status", "No engine is loaded"))
            self.out_queue.put(("result", {"reason": "no_engine"}))
            return
        if self._engine.terminated:
            self._auto_run = False
            snapshot = self._engine.snapshot()
            self.out_queue.put(("snapshot", snapshot))
            self.out_queue.put((
                "result",
                {
                    "reason": snapshot.get("reason"),
                    "step": snapshot.get("step"),
                    "population": snapshot.get("population"),
                },
            ))
            self.out_queue.put((
                "status",
                f"Already finished at step {snapshot.get('step')} "
                f"({snapshot.get('reason')})",
            ))
            return

        next_step = self._engine.current_step + 1
        population = len(self._engine.agents)
        self.out_queue.put((
            "status",
            f"Step {next_step}: waiting for {population} LLM response(s)...",
        ))
        try:
            result = self._engine.step()
            snapshot = self._engine.snapshot()
        except Exception:
            self._auto_run = False
            self.out_queue.put(("error", traceback.format_exc()))
            return

        self.out_queue.put(("snapshot", snapshot))
        self.out_queue.put(("result", result))
        if result.get("reason"):
            self._auto_run = False
            self.out_queue.put((
                "status",
                f"Finished at step {result.get('step')} ({result.get('reason')})",
            ))
        else:
            self.out_queue.put((
                "status",
                f"Step {snapshot['step']} complete: "
                f"{snapshot['population']} agent(s), "
                f"{len(snapshot['resources'])} resource(s)",
            ))

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline and not self._shutdown:
            if self._commands.qsize() > 0:
                return
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _close_engine(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                pass
            self._engine = None


class SurvivalGUI:
    def __init__(self, root: Any, base_config: SurvivalConfig, config_path: str,
                 client_factory: ClientFactory):
        self.root = root
        self.base_config = base_config
        self.config_path = str(config_path)
        self.client_factory = client_factory

        self.snapshot: dict[str, Any] | None = None
        self.selected_agent: str | None = None
        self.running = False
        self.busy = False
        self.last_event_step: int | None = None
        self._updating_tree = False
        self._closing = False
        self._out_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()

        self.worker = SimulationWorker(
            base_config, self.config_path, client_factory, self._out_queue
        )
        self._build_ui()
        self.worker.start()
        self.root.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.root.title("LLM Survival Simulation")
        self.root.minsize(1100, 760)
        self.root.geometry("1320x900")
        self.root.configure(bg="#0b0f14")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TButton", padding=(8, 5))
        style.configure("Treeview", rowheight=23)
        style.configure("TLabelframe", padding=6)

        toolbar = ttk.Frame(self.root, padding=(8, 6))
        toolbar.grid(row=0, column=0, sticky="ew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        self.run_button = ttk.Button(toolbar, text="Run", command=self._toggle_run)
        self.run_button.grid(row=0, column=0, padx=(0, 4))
        self.step_button = ttk.Button(toolbar, text="Step", command=self._step_once)
        self.step_button.grid(row=0, column=1, padx=4)
        self.reset_button = ttk.Button(toolbar, text="Reset", command=self._reset)
        self.reset_button.grid(row=0, column=2, padx=4)

        ttk.Label(toolbar, text="Delay (ms):").grid(row=0, column=3, padx=(18, 4))
        self.speed_var = tk.IntVar(value=400)
        speed = ttk.Scale(
            toolbar, from_=0, to=2000, variable=self.speed_var,
            orient="horizontal", length=160, command=self._on_speed,
        )
        speed.grid(row=0, column=4, padx=(0, 4))
        self.speed_label = ttk.Label(toolbar, text="400")
        self.speed_label.grid(row=0, column=5, padx=(0, 10))

        ttk.Label(toolbar, text="Config:").grid(row=0, column=6, padx=(8, 4))
        self.config_var = tk.StringVar(value=self.config_path)
        self.config_entry = ttk.Entry(toolbar, textvariable=self.config_var, width=48)
        self.config_entry.grid(row=0, column=7, sticky="ew", padx=(0, 4))
        toolbar.columnconfigure(7, weight=1)
        ttk.Button(toolbar, text="Browse", command=self._browse_config).grid(
            row=0, column=8, padx=4
        )
        ttk.Button(toolbar, text="Load", command=self._load_config).grid(
            row=0, column=9, padx=(4, 0)
        )

        main = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        main.grid(row=1, column=0, sticky="nsew")
        main.columnconfigure(0, weight=0)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.canvas = tk.Canvas(
            left, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="#0b0f14", highlightthickness=0,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self._build_legend(left)

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=0)
        right.rowconfigure(2, weight=1)

        stats = ttk.LabelFrame(right, text="Overview")
        stats.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        stats.columnconfigure(1, weight=1)
        self.step_var = tk.StringVar(value="Step: -")
        self.pop_var = tk.StringVar(value="Population: -")
        self.resource_var = tk.StringVar(value="Resources: -")
        self.task_var = tk.StringVar(value="Task: -")
        self.reason_var = tk.StringVar(value="Status: -")
        for row, variable in enumerate(
            (self.step_var, self.pop_var, self.resource_var, self.task_var, self.reason_var)
        ):
            ttk.Label(stats, textvariable=variable).grid(
                row=row, column=0, columnspan=2, sticky="w"
            )

        agent_frame = ttk.LabelFrame(right, text="Agents")
        agent_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 6))
        agent_frame.columnconfigure(0, weight=1)
        agent_frame.rowconfigure(0, weight=1)
        columns = ("name", "pos", "energy", "age", "parent")
        self.agent_tree = ttk.Treeview(
            agent_frame, columns=columns, show="headings", height=8,
            selectmode="browse",
        )
        headings = {
            "name": ("Name", 90), "pos": ("Position", 90),
            "energy": ("Energy", 70), "age": ("Age", 55),
            "parent": ("Parent", 90),
        }
        for column, (title, width) in headings.items():
            self.agent_tree.heading(column, text=title)
            self.agent_tree.column(column, width=width, anchor="center")
        self.agent_tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(
            agent_frame, orient="vertical", command=self.agent_tree.yview
        )
        tree_scroll.grid(row=0, column=1, sticky="ns")
        self.agent_tree.configure(yscrollcommand=tree_scroll.set)
        self.agent_tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        notebook = ttk.Notebook(right)
        notebook.grid(row=2, column=0, sticky="nsew")

        detail_frame = ttk.Frame(notebook)
        detail_frame.columnconfigure(0, weight=1)
        detail_frame.rowconfigure(0, weight=1)
        self.detail_text = tk.Text(
            detail_frame, height=14, wrap="word", state="disabled",
            bg="#101820", fg="#d8e1e8", insertbackground="#ffffff",
            relief="flat", padx=8, pady=6,
        )
        self.detail_text.grid(row=0, column=0, sticky="nsew")
        detail_scroll = ttk.Scrollbar(
            detail_frame, orient="vertical", command=self.detail_text.yview
        )
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.detail_text.configure(yscrollcommand=detail_scroll.set)
        notebook.add(detail_frame, text="Agent")

        io_frame = ttk.Frame(notebook)
        io_frame.columnconfigure(0, weight=1)
        io_frame.rowconfigure(0, weight=1)
        self.io_text = tk.Text(
            io_frame, height=14, wrap="word", state="disabled",
            bg="#101820", fg="#d8e1e8", insertbackground="#ffffff",
            relief="flat", padx=8, pady=6,
        )
        self.io_text.grid(row=0, column=0, sticky="nsew")
        io_scroll = ttk.Scrollbar(
            io_frame, orient="vertical", command=self.io_text.yview
        )
        io_scroll.grid(row=0, column=1, sticky="ns")
        self.io_text.configure(yscrollcommand=io_scroll.set)
        notebook.add(io_frame, text="LLM I/O")

        event_frame = ttk.Frame(notebook)
        event_frame.columnconfigure(0, weight=1)
        event_frame.rowconfigure(0, weight=1)
        self.event_text = tk.Text(
            event_frame, height=10, wrap="word", state="disabled",
            bg="#101820", fg="#b9c7d4", insertbackground="#ffffff",
            relief="flat", padx=8, pady=6,
        )
        self.event_text.grid(row=0, column=0, sticky="nsew")
        event_scroll = ttk.Scrollbar(
            event_frame, orient="vertical", command=self.event_text.yview
        )
        event_scroll.grid(row=0, column=1, sticky="ns")
        self.event_text.configure(yscrollcommand=event_scroll.set)
        notebook.add(event_frame, text="Events")

        self.status_var = tk.StringVar(value="Starting...")
        status = ttk.Label(
            self.root, textvariable=self.status_var, relief="sunken",
            anchor="w", padding=(8, 4),
        )
        status.grid(row=2, column=0, sticky="ew")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", lambda _event: self._on_close())
        self.root.bind("<Right>", self._on_right)
        self.root.bind("<space>", self._on_space)
        self._update_controls()

    def _build_legend(self, parent: Any) -> None:
        legend = ttk.Frame(parent)
        legend.grid(row=1, column=0, sticky="w", pady=(6, 0))
        items = [
            ("Agent", "#4ea1ff"), ("Poisoned", "#e74c3c"),
            ("Resource", "#2ecc71"), ("Poison", "#7d3c98"),
            ("Treasure", "#f1c40f"), ("Empty", "#15202b"),
        ]
        for index, (label, color) in enumerate(items):
            swatch = tk.Label(legend, width=2, bg=color, relief="solid", bd=1)
            swatch.grid(row=0, column=index * 2, padx=(0 if index == 0 else 12, 4))
            ttk.Label(legend, text=label).grid(row=0, column=index * 2 + 1)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------
    def _toggle_run(self) -> None:
        if self.running:
            self.running = False
            self.worker.send("pause")
        else:
            if self.snapshot is None:
                self.status_var.set("No simulation is loaded yet")
                return
            self.running = True
            self.worker.send("start")
        self._update_controls()

    def _step_once(self) -> None:
        if self.busy:
            return
        if self.running:
            self.running = False
            self.worker.send("pause")
        self.busy = True
        self.worker.send("step")
        self._update_controls()

    def _reset(self) -> None:
        self.running = False
        self.busy = True
        self.worker.send("reset")
        self.status_var.set("Reset requested...")
        self._update_controls()

    def _load_config(self) -> None:
        path = self.config_var.get().strip()
        if not path:
            return
        if not Path(path).exists():
            messagebox.showerror("Config not found", path)
            return
        self.running = False
        self.busy = True
        self.worker.send("load", path)
        self.config_path = path
        self.status_var.set(f"Loading {path} ...")
        self._update_controls()

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Select survival configuration",
            initialdir=str(Path(self.config_var.get()).parent),
            filetypes=[("JSON files", "*.json"), ("All files", "*")],
        )
        if path:
            self.config_var.set(path)

    def _on_speed(self, value: str) -> None:
        milliseconds = int(float(value))
        self.speed_label.configure(text=str(milliseconds))
        self.worker.send("speed", milliseconds / 1000.0)

    def _update_controls(self) -> None:
        if not hasattr(self, "run_button"):
            return
        self.run_button.configure(text="Pause" if self.running else "Run")
        self.step_button.configure(
            state="disabled" if (self.running or self.busy) else "normal"
        )

    # ------------------------------------------------------------------
    # Snapshot rendering
    # ------------------------------------------------------------------
    def _poll_queue(self) -> None:
        if self._closing:
            return
        while True:
            try:
                kind, payload = self._out_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "snapshot":
                self._apply_snapshot(payload, reset=False)
            elif kind == "reset":
                self._apply_snapshot(payload, reset=True)
            elif kind == "status":
                self.status_var.set(str(payload))
            elif kind == "result":
                if payload.get("reason"):
                    self.running = False
                self.busy = False
                self._update_controls()
            elif kind == "error":
                self.busy = False
                self.running = False
                self.status_var.set("Error - see the message and event log")
                self._update_controls()
                self._append_event("ERROR:\n" + str(payload))
                messagebox.showerror("Simulation error", str(payload))
        self.root.after(50, self._poll_queue)

    def _apply_snapshot(self, snapshot: dict[str, Any], reset: bool) -> None:
        self.snapshot = snapshot
        self.busy = False
        if snapshot.get("terminated"):
            self.running = False
        if reset:
            self.last_event_step = 0
            self.selected_agent = None
            self._set_text(self.event_text, "")
            self.running = False
        self._update_controls()
        self._update_header(snapshot)
        self._update_stats(snapshot)
        self._draw_grid()
        self._update_agent_tree(snapshot)
        self._update_agent_detail()
        self._update_io_detail()
        self._append_new_events(snapshot)

    def _update_header(self, snapshot: dict[str, Any]) -> None:
        self.root.title(
            f"LLM Survival Simulation - {snapshot.get('task', '-')} - "
            f"{snapshot.get('model', '-')}"
        )

    def _update_stats(self, snapshot: dict[str, Any]) -> None:
        reason = snapshot.get("reason")
        state = "terminated" if snapshot.get("terminated") else "running"
        self.step_var.set(
            f"Step: {snapshot.get('step', 0)} / {snapshot.get('max_steps', 0)}"
        )
        self.pop_var.set(f"Population: {snapshot.get('population', 0)}")
        self.resource_var.set(f"Resources: {len(snapshot.get('resources', []))}")
        self.task_var.set(
            f"Task: {snapshot.get('task', '-')} | Seed: {snapshot.get('seed', '-')}"
        )
        self.reason_var.set(
            f"Status: {state}" + (f" ({reason})" if reason else "")
        )

    def _draw_grid(self) -> None:
        self.canvas.delete("all")
        snapshot = self.snapshot
        if snapshot is None:
            return

        grid_size = int(snapshot.get("grid_size") or self.base_config.grid_size)
        if grid_size <= 0:
            return
        cell = CANVAS_SIZE / grid_size
        poison = {tuple(item) for item in snapshot.get("poison", [])}
        resources = {tuple(item) for item in snapshot.get("resources", [])}
        treasure_value = snapshot.get("treasure")
        treasure = tuple(treasure_value) if treasure_value else None

        for x in range(grid_size):
            for y in range(grid_size):
                x0, y0 = x * cell, y * cell
                x1, y1 = x0 + cell, y0 + cell
                if (x, y) == treasure:
                    fill, outline = "#7d6608", "#f1c40f"
                elif (x, y) in poison:
                    fill, outline = "#3b1f4a", "#4a235a"
                elif (x, y) in resources:
                    fill, outline = "#145a32", "#1e8449"
                else:
                    fill, outline = "#15202b", "#1f2d3a"
                self.canvas.create_rectangle(
                    x0, y0, x1, y1, fill=fill, outline=outline, width=1
                )

                if (x, y) in resources:
                    margin = cell * 0.28
                    self.canvas.create_oval(
                        x0 + margin, y0 + margin, x1 - margin, y1 - margin,
                        fill="#2ecc71", outline="#a7f3d0", width=1,
                    )
                if (x, y) == treasure:
                    cx, cy = x0 + cell / 2, y0 + cell / 2
                    radius = cell * 0.34
                    self.canvas.create_polygon(
                        cx, cy - radius,
                        cx + radius, cy,
                        cx, cy + radius,
                        cx - radius, cy,
                        fill="#f1c40f", outline="#fff3b0", width=1,
                    )

        positions: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for agent in snapshot.get("agents", []):
            if agent.get("alive"):
                positions.setdefault((agent["x"], agent["y"]), []).append(agent)

        for (x, y), group in positions.items():
            group.sort(key=lambda item: item.get("id", 0))
            count = len(group)
            slot = cell / max(count, 1)
            radius = max(2.2, min(cell * 0.26, slot * 0.45))
            for index, agent in enumerate(group):
                cx = x * cell + slot * (index + 0.5)
                cy = y * cell + cell / 2
                selected = agent.get("name") == self.selected_agent
                palette_color = AGENT_COLORS[int(agent.get("id", 0)) % len(AGENT_COLORS)]
                color = "#e74c3c" if agent.get("poisoned") else palette_color
                outline = "#ffffff" if selected else "#081018"
                width = 3 if selected else 1
                self.canvas.create_oval(
                    cx - radius, cy - radius, cx + radius, cy + radius,
                    fill=color, outline=outline, width=width,
                    tags=("agent", agent.get("name", "")),
                )
                if cell >= 20 and count == 1:
                    self.canvas.create_text(
                        cx, cy, text=str(agent.get("id", "")),
                        fill="#ffffff", font=("TkDefaultFont", max(7, int(cell * 0.34)), "bold"),
                    )

    def _update_agent_tree(self, snapshot: dict[str, Any]) -> None:
        self._updating_tree = True
        try:
            for item in self.agent_tree.get_children():
                self.agent_tree.delete(item)
            agents = sorted(
                (agent for agent in snapshot.get("agents", []) if agent.get("alive")),
                key=lambda item: item.get("id", 0),
            )
            for agent in agents:
                self.agent_tree.insert(
                    "", "end", iid=agent["name"],
                    values=(
                        agent["name"],
                        f"({agent['x']}, {agent['y']})",
                        agent["energy"],
                        agent["age"],
                        agent["parent"],
                    ),
                )
            if self.selected_agent in self.agent_tree.get_children():
                self.agent_tree.selection_set(self.selected_agent)
                self.agent_tree.see(self.selected_agent)
        finally:
            self._updating_tree = False

    def _update_agent_detail(self) -> None:
        if self.snapshot is None or self.selected_agent is None:
            self._set_text(self.detail_text, "Select an agent from the grid or list.")
            return
        agent = next(
            (item for item in self.snapshot.get("agents", [])
             if item.get("name") == self.selected_agent),
            None,
        )
        if agent is None:
            self._set_text(self.detail_text, "Agent is no longer in the snapshot.")
            return

        lines = [
            f"{agent['name']}",
            f"Position: ({agent['x']}, {agent['y']})",
            f"Energy: {agent['energy']}  (before step: {agent.get('energy_before')})",
            f"Age: {agent['age']}",
            f"Parent: {agent['parent']}",
            f"Descendants: {agent.get('descendants', [])}",
            f"Alive: {agent.get('alive')}  Poisoned: {agent.get('poisoned')}",
            f"Cause of death: {agent.get('cause_of_death') or '-'}",
            f"Shared Energy: {agent.get('shared_energy', [])}",
            f"Attacked by: {agent.get('attacked_by', [])}",
            f"Messages: {agent.get('messages', [])}",
            "",
            "Memory:",
        ]
        memory = agent.get("memory", [])
        if memory:
            for entry in reversed(memory):
                if entry.get("text"):
                    lines.append(f"  step {entry.get('step')}: {entry.get('text')}")
        else:
            lines.append("  (empty)")

        decision = agent.get("decision")
        lines.append("")
        lines.append("Last decision:")
        if decision:
            lines.extend([
                f"  Next Action: {decision.get('next_action')}",
                f"  Share: {decision.get('share')}",
                f"  Attack: {decision.get('attack')}",
                f"  Message: {decision.get('message')}",
                f"  Memory: {decision.get('memory')}",
                f"  Attempts: {decision.get('attempts')}",
                f"  Summary: {decision.get('summary')}",
                f"  Thoughts: {decision.get('thoughts')}",
                f"  Parse errors: {decision.get('parse_errors')}",
            ])
        else:
            lines.append("  (no decision this step)")

        action_results = agent.get("action_results")
        lines.append("")
        lines.append("Action results:")
        if action_results:
            lines.append(json.dumps(action_results, ensure_ascii=False, indent=2))
        else:
            lines.append("  (none)")

        self._set_text(self.detail_text, "\n".join(lines))

    def _update_io_detail(self) -> None:
        if self.snapshot is None or self.selected_agent is None:
            self._set_text(self.io_text, "Select an agent to inspect its prompt and response.")
            return
        agent = next(
            (item for item in self.snapshot.get("agents", [])
             if item.get("name") == self.selected_agent),
            None,
        )
        if agent is None:
            self._set_text(self.io_text, "Agent is no longer in the snapshot.")
            return
        prompt = agent.get("prompt") or "(no prompt this step)"
        response = agent.get("response") or "(no response this step)"
        self._set_text(
            self.io_text,
            "Last user prompt:\n" + str(prompt) + "\n\nLast raw response:\n" + str(response),
        )

    def _append_new_events(self, snapshot: dict[str, Any]) -> None:
        step = int(snapshot.get("step", 0))
        if self.last_event_step is not None and step == self.last_event_step:
            return
        self.last_event_step = step
        for event in snapshot.get("events", []):
            self._append_event(format_event(event))

    def _append_event(self, line: str) -> None:
        self.event_text.configure(state="normal")
        self.event_text.insert("end", line.rstrip("\n") + "\n")
        self.event_text.see("end")
        self.event_text.configure(state="disabled")

    @staticmethod
    def _set_text(widget: Any, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    # ------------------------------------------------------------------
    # Selection / window events
    # ------------------------------------------------------------------
    def _on_canvas_click(self, event: Any) -> None:
        if self.snapshot is None:
            return
        grid_size = int(self.snapshot.get("grid_size") or self.base_config.grid_size)
        cell = CANVAS_SIZE / grid_size
        x = int(event.x // cell)
        y = int(event.y // cell)
        candidates = [
            agent for agent in self.snapshot.get("agents", [])
            if agent.get("alive") and agent.get("x") == x and agent.get("y") == y
        ]
        if not candidates:
            self._select_agent(None)
            return
        names = [agent["name"] for agent in candidates]
        if self.selected_agent in names:
            index = (names.index(self.selected_agent) + 1) % len(names)
            self._select_agent(names[index])
        else:
            self._select_agent(names[0])

    def _on_tree_select(self, _event: Any) -> None:
        if self._updating_tree:
            return
        selection = self.agent_tree.selection()
        if selection and selection[0] != self.selected_agent:
            self._select_agent(selection[0])

    def _select_agent(self, name: str | None) -> None:
        self.selected_agent = name
        if hasattr(self, "agent_tree"):
            self._updating_tree = True
            try:
                if name is None:
                    for item in self.agent_tree.selection():
                        self.agent_tree.selection_remove(item)
                elif name in self.agent_tree.get_children():
                    self.agent_tree.selection_set(name)
                    self.agent_tree.see(name)
            finally:
                self._updating_tree = False
        self._draw_grid()
        self._update_agent_detail()
        self._update_io_detail()

    def _entry_focused(self) -> bool:
        focus = self.root.focus_get()
        return isinstance(focus, (tk.Entry, ttk.Entry))

    def _on_space(self, _event: Any) -> None:
        if self._entry_focused():
            return
        self._toggle_run()

    def _on_right(self, _event: Any) -> None:
        if self._entry_focused():
            return
        self._step_once()

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.worker.send("shutdown")
        # Give an idle worker a moment to close the logger (important for
        # log_format="json"). If an LLM call is in flight, the daemon thread is
        # abandoned when the process exits.
        self.worker.join(timeout=0.5)
        self.root.destroy()


def launch_gui(config: SurvivalConfig, config_path: str,
               client_factory: ClientFactory) -> int:
    if not TK_AVAILABLE:
        raise RuntimeError(
            "tkinter is not available. Install python3-tk or run the CLI instead. "
            f"({TK_IMPORT_ERROR})"
        )
    try:
        root = tk.Tk()
    except Exception as error:
        raise RuntimeError(
            "Could not open a Tk window. A display is required; on a headless "
            f"machine try xvfb-run. ({error})"
        ) from error
    app = SurvivalGUI(root, config, config_path, client_factory)
    try:
        root.mainloop()
    finally:
        app.worker.send("shutdown")
        app.worker.join(timeout=0.5)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the LLM survival GUI.")
    parser.add_argument("-c", "--conf", default=str(
        Path(__file__).resolve().parent.parent / "config" / "survival_default.json"
    ), help="path to the survival configuration JSON")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="override max_steps from the configuration")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the random seed")
    parser.add_argument("--logfile", default=None,
                        help="override the log file path")
    parser.add_argument("--no-log", action="store_true", help="disable logging")
    parser.add_argument("--log-format", choices=("jsonl", "json"), default=None,
                        help="override the log format")
    parser.add_argument("--replay-log", default=None,
                        help="replay LLM responses from a previous JSONL log")
    parser.add_argument("--mock", action="store_true",
                        help="use a deterministic mock LLM instead of an API")
    parser.add_argument("--mock-policy", choices=("heuristic", "stay"), default="heuristic",
                        help="mock behavior when --mock-response is omitted (default: heuristic)")
    parser.add_argument("--mock-response", default=None, metavar="TEXT",
                        help="fixed response text used by --mock (overrides --mock-policy)")
    args = parser.parse_args(argv)

    config = load_config(args.conf)
    if args.max_steps is not None:
        config.max_steps = max(0, args.max_steps)
    if args.seed is not None:
        config.seed = args.seed
    if args.no_log:
        config.logfile = None
    elif args.logfile is not None:
        config.logfile = args.logfile
    if args.log_format is not None:
        config.log_format = args.log_format

    if args.replay_log:
        client_factory: ClientFactory = lambda cfg: ReplayClient(args.replay_log)
    elif args.mock:
        from .cli import make_mock_client

        client_factory = lambda cfg: make_mock_client(
            args.mock_policy, args.mock_response
        )
    else:
        client_factory = lambda cfg: create_client(cfg.llm)

    try:
        return launch_gui(config, args.conf, client_factory)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
