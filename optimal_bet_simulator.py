from __future__ import annotations
import os
import math
import random
import threading
from typing import Tuple
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
plt.style.use("dark_background")

# ---------------- Utilities ----------------


def gaussian_kernel(length: int, sigma: float) -> np.ndarray:
    """Create normalized Gaussian kernel of odd length covering ≈ ±3σ."""
    if length <= 0:
        return np.array([1.0], dtype=float)
    half = (length - 1) / 2.0
    x = np.linspace(-half, half, length, dtype=float)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    kernel_sum = kernel.sum()
    if kernel_sum == 0.0:
        return np.array([1.0], dtype=float)
    return kernel / kernel_sum


def smooth_array(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth array with Gaussian kernel (reflect padding)."""
    if sigma <= 0.0 or arr.size < 3:
        return arr.copy()
    length = max(3, int(math.ceil(6.0 * sigma)))
    if length % 2 == 0:
        length += 1
    kernel = gaussian_kernel(length, sigma)
    padded = np.pad(arr, (length // 2, length // 2), mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed


# ---------------- DP algorithm ----------------


def optimal_strategy_dp(
    steps: int,
    start_capital: float,
    target_capital: float,
    outcomes: int,
    f_step: float = 0.02,
    grid_size: int = 600,
    max_cap_multiplier: float = 2.0,
    verbose: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute DP policy; return (probability_from_start, policy_array, capitals_grid).
    policy_array shape: (steps, grid_size) with optimal fraction f in [0,1].
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    if outcomes < 2:
        raise ValueError("outcomes must be >= 2")
    if start_capital < 0.0 or target_capital <= 0.0:
        raise ValueError("capitals must be non-negative and target > 0")

    p = 1.0 / float(outcomes)
    q = 1.0 - p
    f_values = np.arange(0.0, 1.0 + 1e-12, float(f_step), dtype=float)

    max_start_target = max(float(start_capital), float(target_capital))
    max_cap = max_start_target * max(1.0, float(max_cap_multiplier)) * 1.05
    capitals = np.linspace(0.0, max_cap, int(grid_size), dtype=float)

    dp = np.zeros((steps + 1, capitals.size), dtype=float)
    policy = np.zeros((steps, capitals.size), dtype=float)

    dp[steps, :] = (capitals >= float(target_capital)).astype(float)

    for t in range(steps - 1, -1, -1):
        if verbose:
            print(f"[DP] step {t}/{steps-1}")
        for i, w in enumerate(capitals):
            if w >= target_capital:
                dp[t, i] = 1.0
                policy[t, i] = 0.0
                continue
            if w <= 0.0:
                dp[t, i] = 0.0
                policy[t, i] = 0.0
                continue
            best_prob = -1.0
            best_f = 0.0
            for f_frac in f_values:
                s = float(f_frac) * w
                w_win = w + s * (outcomes - 1)
                w_lose = w - s
                p_win = float(np.interp(w_win, capitals, dp[t + 1]))
                p_lose = float(np.interp(w_lose, capitals, dp[t + 1]))
                expected = p * p_win + q * p_lose
                if expected > best_prob:
                    best_prob = expected
                    best_f = float(f_frac)
            dp[t, i] = best_prob
            policy[t, i] = best_f

    prob_start = float(np.interp(start_capital, capitals, dp[0, :]))
    return prob_start, policy, capitals


# ---------------- Simulation using policy ----------------


def simulate_strategy_from_policy(
    policy: np.ndarray,
    capitals: np.ndarray,
    start_capital: float,
    steps: int,
    outcomes: int,
    n_games: int = 10000,
) -> np.ndarray:
    """Simulate results following given policy. Returns array of final capitals."""
    if policy.ndim != 2:
        raise ValueError("policy must be 2D array (steps x grid_size)")
    results = np.empty(int(n_games), dtype=float)
    p = 1.0 / float(outcomes)
    for g in range(int(n_games)):
        w = float(start_capital)
        for t in range(int(steps)):
            if w <= 0.0:
                w = 0.0
                break
            f_frac = float(np.interp(w, capitals, policy[t]))
            s = f_frac * w
            if random.random() < p:
                w += s * (outcomes - 1)
            else:
                w -= s
        results[g] = w
    return results


# ---------------- GUI Application ----------------


class OptimalBetApp(tk.Tk):
    """Main GUI application."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Optimal Betting Simulator.v3")
        self.geometry("1150x720")
        self.configure(bg="#1e1e1e")
        self.style = ttk.Style(self)
        self._apply_dark_theme()

        # notebook
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=6, pady=6)

        self.tab_strategy = ttk.Frame(notebook)
        self.tab_random = ttk.Frame(notebook)
        notebook.add(self.tab_strategy, text="Strategy & Simulation")
        notebook.add(self.tab_random, text="Randomizer")

        # state variables (initialized here)
        self.dp_policy: np.ndarray | None = None
        self.dp_capitals: np.ndarray | None = None
        self.dp_prob: float | None = None
        self.dp_steps: int | None = None

        # threading shutdown signal
        self._shutdown_event = threading.Event()

        # dice animation state (initialized here to avoid attribute warnings)
        self._dice_trials_left: int = 0
        self._dice_n: int = 6
        self._dice_running: bool = False

        # build UI
        self._entries: dict[str, ttk.Entry] = {}
        self._build_strategy_tab()
        self._build_random_tab()

    def _apply_dark_theme(self) -> None:
        """Small dark adjustments."""
        self.style.theme_use("clam")
        self.style.configure(".", background="#2b2b2b", foreground="white", fieldbackground="#323232")
        self.style.configure("TLabel", background="#2b2b2b", foreground="white")
        self.style.configure("TFrame", background="#2b2b2b")
        self.style.map("TButton", background=[("active", "#444444")], foreground=[("active", "white")])

    # ---- Strategy tab construction ----
    def _build_strategy_tab(self) -> None:
        frm = self.tab_strategy

        # left scrollable controls
        left_container = ttk.Frame(frm)
        left_container.pack(side="left", fill="y", padx=6, pady=6)

        canvas = tk.Canvas(left_container, bg="#2b2b2b", width=320, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="y")
        scrollbar.pack(side="left", fill="y")

        left_frame = ttk.Frame(canvas)
        left_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=left_frame, anchor="nw")

        # helpers
        def add_entry(label: str, default: str) -> None:
            ttk.Label(left_frame, text=label).pack(anchor="w", pady=(6, 0), padx=6)
            entry = ttk.Entry(left_frame)
            entry.insert(0, default)
            entry.pack(fill="x", padx=6)
            self._entries[label] = entry

        add_entry("Start Capital", "50000")
        add_entry("Target Capital", "150000")
        add_entry("Number of Steps", "15")
        add_entry("Number of Outcomes (N)", "2")
        add_entry("f-step (e.g. 0.02)", "0.01")
        add_entry("Grid size", "600")
        add_entry("Max cap multiplier", "1.5")
        add_entry("Smoothing sigma (points)", "25.0")
        add_entry("Points of interest (count)", "100")
        add_entry("Simulation games (N)", "10000")

        # buttons
        self.run_dp_button = ttk.Button(left_frame, text="Run DP (compute policy)", command=self.on_run_dp)
        self.run_dp_button.pack(fill="x", pady=6, padx=6)
        self.dp_progress = ttk.Progressbar(left_frame, mode="indeterminate")
        self.dp_progress.pack(fill="x", pady=4, padx=6)
        ttk.Button(left_frame, text="Prepare & Animate f(W)", command=self.on_prepare_and_plot).pack(fill="x", pady=6, padx=6)
        ttk.Button(left_frame, text="Simulate (use smoothed policy)", command=self.on_simulate).pack(fill="x", pady=6, padx=6)
        ttk.Button(left_frame, text="Save results...", command=self.on_save_results).pack(fill="x", pady=6, padx=6)
        ttk.Button(left_frame, text="Exit", command=self.on_exit).pack(fill="x", pady=6, padx=6)

        # right: plot (larger) and logs (smaller)
        right_outer = ttk.Frame(frm)
        right_outer.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        # embedded matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(9, 3))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_outer)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        # results/log text area (smaller)
        results_frame = ttk.Frame(right_outer)
        results_frame.pack(fill="x", pady=6)
        self.results_text = tk.Text(results_frame, height=8, bg="#262626", fg="white")
        self.results_text.pack(side="left", fill="x", expand=True)
        results_scroll = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        results_scroll.pack(side="left", fill="y")
        self.results_text.configure(yscrollcommand=results_scroll.set)
        self._set_results_text("Press 'Run DP' to compute policy.\n")

    # ---- Randomizer tab ----
    def _build_random_tab(self) -> None:
        frm = self.tab_random
        top = ttk.Frame(frm)
        top.pack(padx=8, pady=8, anchor="nw")

        ttk.Label(top, text="Number of outcomes:").pack(side="left", padx=6)
        self.rand_n_ent = ttk.Entry(top, width=6)
        self.rand_n_ent.insert(0, "2")
        self.rand_n_ent.pack(side="left", padx=6)
        ttk.Label(top, text="Trials:").pack(side="left", padx=6)
        self.rand_trials_ent = ttk.Entry(top, width=6)
        self.rand_trials_ent.insert(0, "1")
        self.rand_trials_ent.pack(side="left", padx=6)
        ttk.Button(top, text="Animated Roll", command=self.on_animated_roll).pack(side="left", padx=8)

        self.dice_canvas = tk.Canvas(frm, width=220, height=220, bg="#1e1e1e", highlightthickness=0)
        self.dice_canvas.pack(pady=12)
        self.dice_label = ttk.Label(frm, text="", font=("Segoe UI", 24))
        self.dice_label.pack(pady=6)
        self.rand_history = tk.Text(frm, height=10, bg="#262626", fg="white")
        self.rand_history.pack(fill="x", padx=8, pady=6)
        self.rand_history.insert("end", "History:\n")
        self.rand_history.config(state="disabled")

    # ---- handlers & logic ----
    def _get_value(self, key: str, cast_type: type) -> object:
        """Utility to get and cast entry values, raising ValueError with detail."""
        raw = self._entries[key].get()
        try:
            return cast_type(raw)
        except (ValueError, TypeError) as cast_err:
            raise ValueError(f"Invalid value for '{key}': {raw}") from cast_err

    def on_run_dp(self) -> None:
        """Compute DP policy in background thread, show indeterminate progress."""
        try:
            start = float(self._get_value("Start Capital", float))
            target = float(self._get_value("Target Capital", float))
            steps = int(self._get_value("Number of Steps", int))
            outcomes = int(self._get_value("Number of Outcomes (N)", int))
            f_step = float(self._get_value("f-step (e.g. 0.02)", float))
            grid_size = int(self._get_value("Grid size", int))
            mult = float(self._get_value("Max cap multiplier", float))
        except ValueError as val_err:
            messagebox.showerror("Input Error", str(val_err))
            return

        # disable button and start spinner
        self.run_dp_button.config(state="disabled")
        self.dp_progress.start(12)

        def worker() -> None:
            try:
                prob, policy, capitals = optimal_strategy_dp(
                    steps, start, target, outcomes,
                    f_step=f_step, grid_size=grid_size, max_cap_multiplier=mult
                )
            except Exception as err:
                # inform user and re-enable UI
                self.after(0, lambda: messagebox.showerror("DP Error", str(err)))
                self.after(0, lambda: (self.dp_progress.stop(), self.run_dp_button.config(state="normal")))
                return

            # store safely
            self.dp_policy = policy
            self.dp_capitals = capitals
            self.dp_prob = prob
            self.dp_steps = steps

            # compute immediate smoothed stake at start (for display)
            try:
                sigma = float(self._entries["Smoothing sigma (points)"].get())
            except Exception:
                sigma = 3.0
            f_raw = policy[0].copy()
            f_smoothed = smooth_array(f_raw, sigma)
            f_smoothed = np.clip(f_smoothed, 0.0, 1.0)
            stake_fraction = float(np.interp(start, capitals, f_smoothed))
            stake_amount = stake_fraction * start

            # schedule GUI update and console report
            console_report = f"DP finished. Chance from start: {prob*100:.4f}%"
            console_report += f" | Recommended first stake (smoothed): {stake_amount:.2f}"
            print(console_report)  # print to console as requested
            self.after(0, lambda: self._on_dp_done(prob, stake_amount))
            self.after(0, lambda: (self.dp_progress.stop(), self.run_dp_button.config(state="normal")))

        threading.Thread(target=worker, daemon=True).start()
        self._append_results("DP started (background)...")

    def _on_dp_done(self, prob: float, stake_amount: float) -> None:
        self._append_results(f"DP finished. Chance from start: {prob*100:.4f}%")
        self._append_results(f"Recommended first stake (after smoothing): {stake_amount:.2f} currency units")

    def on_prepare_and_plot(self) -> None:
        """Prepare f(W) arrays and animate line plot (runs in main thread)."""
        if self.dp_policy is None or self.dp_capitals is None:
            messagebox.showwarning("No policy", "Run DP first.")
            return
        try:
            start = float(self._get_value("Start Capital", float))
            target = float(self._get_value("Target Capital", float))
            sigma = float(self._get_value("Smoothing sigma (points)", float))
            poi_count = int(self._get_value("Points of interest (count)", int))
        except ValueError as val_err:
            messagebox.showerror("Input Error", str(val_err))
            return

        f_raw = self.dp_policy[0].copy()
        f_smoothed = smooth_array(f_raw, sigma)
        f_smoothed = np.clip(f_smoothed, 0.0, 1.0)
        capitals = self.dp_capitals.copy()
        points = np.linspace(start, target, poi_count, dtype=float)
        f_points = np.interp(points, capitals, f_smoothed)

        self._animate_line_plot(capitals, f_raw, f_smoothed, points, f_points)

    def _animate_line_plot(self, capitals: np.ndarray, f_raw: np.ndarray, f_smoothed: np.ndarray,
                          points: np.ndarray, f_points: np.ndarray) -> None:
        """Animate line draw progressively using after()."""
        self.ax.clear()
        self.ax.set_xlim(float(capitals[0]), float(capitals[-1]))
        ymax = max(0.05, float(np.max(f_smoothed)) * 1.1)
        self.ax.set_ylim(0.0, ymax)
        self.ax.set_xlabel("Capital W")
        self.ax.set_ylabel("Bet fraction f")
        self.ax.set_title("Smoothed optimal bet f(W) — step 0")
        raw_line, = self.ax.plot([], [], color="orange", alpha=0.25, label="raw")
        smooth_line, = self.ax.plot([], [], color="deepskyblue", linewidth=2.0, label="smoothed")
        poi_scatter = self.ax.scatter([], [], color="red", s=30, zorder=5)
        self.ax.legend()
        self.canvas.draw()

        N = capitals.size
        step = max(1, N // 100)
        idx = 0

        def frame() -> None:
            nonlocal idx
            if self._shutdown_event.is_set():
                return
            idx = min(N, idx + step)
            raw_line.set_data(capitals[:idx], f_raw[:idx])
            smooth_line.set_data(capitals[:idx], f_smoothed[:idx])
            mask = points <= capitals[idx - 1]
            poi_scatter.set_offsets(np.column_stack((points[mask], f_points[mask])))
            self.canvas.draw_idle()
            if idx < N:
                self.after(8, frame)
            else:
                raw_line.set_data(capitals, f_raw)
                smooth_line.set_data(capitals, f_smoothed)
                poi_scatter.set_offsets(np.column_stack((points, f_points)))
                self.canvas.draw_idle()
                # write points to results text
                lines = ["Points of interest (W, f%):"]
                for w, fv in zip(points, f_points):
                    lines.append(f"W={w:.0f}\t f={fv*100:.3f}%")
                self._set_results_text("\n".join(lines))

        frame()

    def on_simulate(self) -> None:
        """Smooth entire policy, simulate in background, animate histogram on completion."""
        if self.dp_policy is None or self.dp_capitals is None:
            messagebox.showwarning("No policy", "Run DP first.")
            return
        try:
            start = float(self._get_value("Start Capital", float))
            target = float(self._get_value("Target Capital", float))
            steps = int(self._get_value("Number of Steps", int))
            sigma = float(self._get_value("Smoothing sigma (points)", float))
            n_games = int(self._get_value("Simulation games (N)", int))
            outcomes = int(self._get_value("Number of Outcomes (N)", int))
        except ValueError as val_err:
            messagebox.showerror("Input Error", str(val_err))
            return

        # create working copy of policy to avoid races
        policy_work = self.dp_policy.copy()

        def worker() -> None:
            for t in range(policy_work.shape[0]):
                if self._shutdown_event.is_set():
                    return
                policy_work[t] = smooth_array(policy_work[t], sigma)
            policy_work[:] = np.clip(policy_work, 0.0, 1.0)

            results = simulate_strategy_from_policy(policy_work, self.dp_capitals, start, steps, outcomes, n_games)
            mean_final = float(np.mean(results))
            median_final = float(np.median(results))
            success_rate = float(np.mean(results >= target)) * 100.0
            counts, bin_edges = np.histogram(results, bins=50)
            # schedule histogram animation
            self.after(0, lambda: self._animate_histogram(counts, bin_edges, mean_final, median_final, success_rate))

        threading.Thread(target=worker, daemon=True).start()
        self._append_results("Simulation started (background).")

    def _animate_histogram(self, counts: np.ndarray, bin_edges: np.ndarray,
                           mean_final: float, median_final: float, success_rate: float) -> None:
        """Animate histogram bars growing simultaneously."""
        self.ax.clear()
        x_positions = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bars = self.ax.bar(x_positions, np.zeros_like(counts), width=bin_edges[1] - bin_edges[0], color="#7CFC00", edgecolor="black")
        self.ax.set_xlabel("Final capital")
        self.ax.set_ylabel("Frequency")
        self.ax.set_title("Simulation histogram (animating)")
        self.canvas.draw()

        max_count = int(counts.max() if counts.max() > 0 else 1)
        frames = 40
        step_counts = counts.astype(float) / frames
        current = np.zeros_like(counts, dtype=float)
        frame_idx = 0

        def grow() -> None:
            nonlocal frame_idx, current
            if self._shutdown_event.is_set():
                return
            frame_idx += 1
            current += step_counts
            heights = np.minimum(current, counts) if frame_idx < frames else counts
            for rect, h in zip(bars, heights):
                rect.set_height(float(h))
            self.ax.set_ylim(0, max_count * 1.1)
            self.canvas.draw_idle()
            if frame_idx < frames:
                self.after(25, grow)
            else:
                self._set_results_text(f"Sim complete: mean={mean_final:.2f}, median={median_final:.2f}, success={success_rate:.3f}%")

        grow()

    # ---- Dice animation using after() ----
    def on_animated_roll(self) -> None:
        try:
            n = int(self.rand_n_ent.get())
            trials = int(self.rand_trials_ent.get())
        except ValueError as val_err:
            messagebox.showerror("Input Error", str(val_err))
            return

        if n < 2 or trials < 1:
            messagebox.showerror("Input Error", "n must be >=2 and trials >=1")
            return

        self._dice_trials_left = int(trials)
        self._dice_n = int(n)
        self._dice_running = True
        self._dice_frame_step()

    def _dice_frame_step(self) -> None:
        if not self._dice_running or self._shutdown_event.is_set():
            self._dice_running = False
            return
        if self._dice_trials_left <= 0:
            self._dice_running = False
            return

        flicks = 10

        def flick(i: int = 0) -> None:
            if self._shutdown_event.is_set():
                self._dice_running = False
                return
            if i < flicks:
                v = random.randint(1, self._dice_n)
                self.dice_label.config(text=str(v))
                # small scale bounce effect on canvas
                scale = 1.0 + 0.02 * math.sin(i * 0.5)
                self.dice_canvas.delete("all")
                self._draw_dice_preview(v, scale)
                self.after(30, lambda: flick(i + 1))
            else:
                final = random.randint(1, self._dice_n)
                self.dice_label.config(text=str(final))
                self._append_rand_history(final)
                self._dice_trials_left -= 1
                # short pause then next trial
                self.after(120, self._dice_frame_step)

        flick()

    def _draw_dice_preview(self, value: int, scale: float = 1.0) -> None:
        """Simple stylized square with number; scale is visual bounce factor."""
        self.dice_canvas.delete("all")
        w = int(120 * scale)
        h = int(120 * scale)
        cx = 110
        cy = 110
        x0 = cx - w // 2
        y0 = cy - h // 2
        x1 = cx + w // 2
        y1 = cy + h // 2
        self.dice_canvas.create_rectangle(x0, y0, x1, y1, fill="#ffffff", outline="#000000", width=2)
        self.dice_canvas.create_text(cx, cy, text=str(value), font=("Segoe UI", int(36 * scale)), fill="#000000")

    def _append_rand_history(self, value: int) -> None:
        self.rand_history.config(state="normal")
        self.rand_history.insert("end", f"{value} ")
        self.rand_history.config(state="disabled")
        self.rand_history.see("end")

    # ---- saving results ----
    def on_save_results(self) -> None:
        text = self.results_text.get("1.0", "end").strip()
        if not text:
            messagebox.showinfo("No data", "No results to save.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            messagebox.showinfo("Saved", f"Saved to:\n{path}")
        except OSError as os_err:
            messagebox.showerror("Save error", str(os_err))

    # ---- exit (clean) ----
    def on_exit(self) -> None:
        """Attempt graceful shutdown: signal threads and destroy window."""
        self._shutdown_event.set()
        # stop dice animation if running
        self._dice_running = False
        try:
            self.destroy()
        finally:
            # ensure process ends
            os._exit(0)

    # ---- results log helpers ----
    def _append_results(self, s: str) -> None:
        cur = self.results_text.get("1.0", "end").strip()
        prefix = f"{cur}\n" if cur else ""
        new_text = prefix + s + "\n"
        self._set_results_text(new_text)

    def _set_results_text(self, s: str) -> None:
        self.results_text.config(state="normal")
        self.results_text.delete("1.0", "end")
        self.results_text.insert("end", s)
        self.results_text.config(state="disabled")


# ---------------- run ----------------
def main() -> None:
    app = OptimalBetApp()
    app.mainloop()


if __name__ == "__main__":
    main()
