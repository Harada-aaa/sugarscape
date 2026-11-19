"""Create faction-level social-indicator graphs from battle JSON logs.

Usage:
	python battle_result.py
	python battle_result.py --input logs/battle_gemma4.json --result-output assets/battle_result
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INDICATORS = (
	("totalHappiness", "Total happiness"),
	("meanHappiness", "Mean happiness"),
	("meanWealthHappiness", "Wealth happiness"),
	("meanWealth", "Mean wealth"),
	("giniCoefficient", "Gini coefficient"),
	("population", "Population"),
)
ANALYSIS = (
	("totalHappiness", "Total happiness"),
	("meanHappiness", "Mean happiness"),
	("meanWealthHappiness", "Wealth happiness"),
	("population", "Population"),
)
COLORS = ("#d95f02", "#1b9e77", "#7570b3", "#e7298a")


def load_records(path: Path) -> list[dict]:
	"""Load timestep records containing the ``factionStats`` field."""
	with path.open(encoding="utf-8") as log_file:
		data = json.load(log_file)
	if isinstance(data, dict):
		data = data.get("records", data.get("log", []))
	if not isinstance(data, list):
		raise ValueError("the JSON root must be a list of timestep records")
	return [record for record in data if isinstance(record, dict)]


def faction_series(records: list[dict], faction_id: str, key: str) -> tuple[list[float], list[float]]:
	"""Return numeric timestep/value pairs for one faction and indicator."""
	points = []
	for record in records:
		faction = record.get("factionStats", {}).get(faction_id, {})
		timestep = record.get("timestep")
		value = faction.get(key)
		if isinstance(timestep, (int, float)) and isinstance(value, (int, float)):
			points.append((float(timestep), float(value)))
	return [point[0] for point in points], [point[1] for point in points]


def frequency_response(
	records: list[dict], faction_id: str, key: str
) -> tuple[np.ndarray, np.ndarray]:
	"""Return a one-sided FFT amplitude spectrum for one faction indicator."""
	x_values, y_values = faction_series(records, faction_id, key)
	if len(x_values) < 2:
		return np.array([]), np.array([])

	timesteps = np.array(x_values)
	values = np.array(y_values)
	step_sizes = np.diff(timesteps)
	positive_steps = step_sizes[step_sizes > 0]
	if not len(positive_steps):
		return np.array([]), np.array([])
	sampling_interval = float(np.median(positive_steps))
	uniform_timesteps = np.arange(
		timesteps[0], timesteps[-1] + sampling_interval / 2, sampling_interval
	)
	if len(uniform_timesteps) < 2:
		return np.array([]), np.array([])
	uniform_values = np.interp(uniform_timesteps, timesteps, values)
	centered_values = uniform_values - np.mean(uniform_values)
	amplitudes = np.abs(np.fft.rfft(centered_values)) * (2 / len(centered_values))
	amplitudes[0] /= 2
	frequencies = np.fft.rfftfreq(len(centered_values), d=sampling_interval)
	return frequencies, amplitudes


def plot_battle(path: Path, output_dir: Path) -> Path:
	records = load_records(path)
	faction_ids = sorted({
		faction_id
		for record in records
		for faction_id in record.get("factionStats", {})
	}, key=int)
	if not faction_ids:
		raise ValueError("no factionStats found; rerun the battle with the updated battle.py")

	figure, axes = plt.subplots(len(INDICATORS), 1, figsize=(14, 22), sharex=True)
	figure.suptitle(f"Sugarscape faction indicators: {path.stem}", fontsize=18, fontweight="bold")
	for axis, (key, label) in zip(axes, INDICATORS):
		plotted = 0
		for index, faction_id in enumerate(faction_ids):
			x_values, y_values = faction_series(records, faction_id, key)
			if not x_values:
				continue
			first_stats = next(
				record["factionStats"][faction_id]
				for record in records
				if faction_id in record.get("factionStats", {})
			)
			faction_label = f"Faction {faction_id} ({first_stats.get('label', faction_id)})"
			axis.plot(
				x_values,
				y_values,
				label=faction_label,
				color=COLORS[index % len(COLORS)],
				linewidth=2,
			)
			plotted += 1
		axis.set_title(label, loc="left", fontweight="bold")
		axis.set_ylabel("Value")
		axis.grid(True, alpha=0.25)
		if plotted:
			axis.legend(loc="upper left", frameon=False, fontsize=9)
		else:
			axis.text(0.5, 0.5, "No matching indicators", ha="center", va="center", transform=axis.transAxes)
	axes[-1].set_xlabel("Timestep")
	figure.tight_layout(rect=(0, 0, 1, 0.97))
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{path.stem}_result.png"
	figure.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close(figure)
	return output_path


def plot_analysis_battle(path: Path, output_dir: Path) -> Path:
	"""Create faction-level frequency-response plots."""
	records = load_records(path)
	faction_ids = sorted({
		faction_id
		for record in records
		for faction_id in record.get("factionStats", {})
	}, key=int)
	if not faction_ids:
		raise ValueError("no factionStats found; rerun the battle with the updated battle.py")

	figure, axes = plt.subplots(len(ANALYSIS), 1, figsize=(14, 16), sharex=True)
	figure.suptitle(
		f"Sugarscape faction frequency response: {path.stem}",
		fontsize=18,
		fontweight="bold",
	)
	for axis, (key, label) in zip(axes, ANALYSIS):
		plotted = 0
		for index, faction_id in enumerate(faction_ids):
			frequencies, amplitudes = frequency_response(records, faction_id, key)
			if not len(frequencies):
				continue
			first_stats = next(
				record["factionStats"][faction_id]
				for record in records
				if faction_id in record.get("factionStats", {})
			)
			faction_label = f"Faction {faction_id} ({first_stats.get('label', faction_id)})"
			axis.plot(
				frequencies,
				amplitudes,
				label=faction_label,
				color=COLORS[index % len(COLORS)],
				linewidth=2,
			)
			plotted += 1
		axis.set_title(label, loc="left", fontweight="bold")
		axis.set_ylabel("Amplitude")
		axis.grid(True, alpha=0.25)
		if plotted:
			axis.legend(loc="upper right", frameon=False, fontsize=9)
		else:
			axis.text(0.5, 0.5, "No matching indicators", ha="center", va="center", transform=axis.transAxes)
	axes[-1].set_xlabel("Frequency (cycles / timestep)")
	figure.tight_layout(rect=(0, 0, 1, 0.96))
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{path.stem}_analysis.png"
	figure.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close(figure)
	return output_path


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--input", type=Path, default=Path("logs"), help="battle JSON file or log directory")
	parser.add_argument("--analysis-output", type=Path, default=Path("assets/battle_analysis"), help="directory for generated PNG files")
	parser.add_argument("--result-output", type=Path, default=Path("assets/battle_result"), help="directory for generated PNG files")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	input_paths = [args.input] if args.input.is_file() else sorted(args.input.glob("battle*.json"))
	if not input_paths:
		raise SystemExit(f"No battle JSON logs found in {args.input}")
	for input_path in input_paths:
		try:
			print(f"Saved {plot_battle(input_path, args.result_output)}")
			print(f"Saved {plot_analysis_battle(input_path, args.analysis_output)}")
		except (OSError, ValueError, json.JSONDecodeError) as error:
			print(f"Skipping {input_path}: {error}")


if __name__ == "__main__":
	main()