"""Figures for the report and README. All values come from the data, the saved model or saved result files."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parent
ROOT = ANALYSIS.parent
sys.path.insert(0, str(ROOT))
from freight import FreightModel
from freight.data import build_market_reference, prepare_inference
from freight.features import row_features
from common import load, OutlierRule
from models import linear, LINEAR_COLS

OUT = ANALYSIS / "figures"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#1f4e79", "#c8702a", "#1f2328", "#555b63", "#e3e6ea"
WIDTH = 6.69                       # inches: the report's text width, so font sizes print at true size
plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#b5b4ae", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 220})

def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig)

df, va = load(), load("validation.csv")

# 1) label noise
ratio = OutlierRule().fit(df).ratio(df)
fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
ax.hist(ratio, bins=np.linspace(0, 6, 121), color=BLUE)
ax.set_yscale("log"); ax.set_ylim(0.8, 6e4)
ax.set_xlabel("Posted rate ÷ rate expected from distance and equipment"); ax.set_ylabel("Loads (log scale)")
save(fig, "fig1_label_noise.png")

# 2) weekly price level left over after market_index and a straight-line trend
clean = df[~OutlierRule().fit(df).flag(df)]
cols = [c for c in LINEAR_COLS if c != "quote_signal"] + ["day_number"]
resid = pd.Series(np.log(clean.posted_rate / linear(clean, clean, cols=cols)), index=clean.index)
weekly = resid.groupby(clean.date.dt.to_period("W").dt.start_time).mean() * 100
fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
for m in (3, 6, 9):
    ax.axvspan(pd.Timestamp(2025, m, 1), pd.Timestamp(2025, m, 1) + pd.offsets.MonthEnd(1), color=ORANGE, alpha=.13, lw=0)
    ax.text(pd.Timestamp(2025, m, 15), 3.7, ["March", "June", "September"][m // 3 - 1], ha="center", color=MUTED)
ax.plot(weekly.index, weekly.values, color=BLUE, lw=2, marker="o", ms=3)
ax.axhline(0, color="#8a8982", lw=.8); ax.set_ylim(-1.8, 4.2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_ylabel("Weekly price level (%)")
save(fig, "fig2_quarter_end.png")

# 3) validation: benchmark vs fair-test hybrid, per window
windows = ["Apr-May", "May-Jun", "Jun-Jul", "Jul-Aug", "Aug-Sep", "Sep-Oct"]
grid = pd.read_csv(ANALYSIS / "results_lgbm_grid.csv")
fair = pd.read_csv(ANALYSIS / "results_lgbm_selected_noquote.csv").set_index("fold").clean_MAE[windows]
bench = grid[grid.model == "linear benchmark"].set_index("fold").clean_MAE[windows]
x = np.arange(6)
fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
for off, vals, colour, label in [(-.2, bench, ORANGE, "Linear benchmark"), (.2, fair, BLUE, "Hybrid, nested selection")]:
    bars = ax.bar(x + off, vals, .38, color=colour, label=label)
    ax.bar_label(bars, fmt="%.0f", color=MUTED, padding=2)
ax.set_xticks(x, windows); ax.set_ylabel("Mean absolute error ($)"); ax.set_ylim(0, 62)
fig.legend(frameon=False, ncol=2, loc="outside upper center")
save(fig, "fig3_validation.png")

# 4) December lane: prediction, the same model with the ramp switched off, and the market index
model = FreightModel.load(ROOT / "models" / "freight_model.joblib")
lane = load("december-chart-inputs.csv").drop(columns="predicted_rate")
prepared, _ = prepare_inference(lane, model.reference, build_market_reference(va))
X = row_features(prepared); X["lane_history"], _ = model.lanes.lookup(prepared)
rate = lambda F: np.exp(model.linear.predict(F, True) + model.trees.predict(F))
with_ramp, no_ramp = rate(X), rate(X.assign(quarter_end=0.0))
official = load("data/december_chart_inputs.csv").predicted_rate
assert np.allclose(with_ramp, official, atol=0.006), "figure does not match submitted December file"
pd.DataFrame({"date": prepared.date.dt.date, "predicted_rate": with_ramp.round(2), "ramp_off": no_ramp.round(2),
              "market_index_day_average": prepared.market_index.round(4)}).to_csv(ANALYSIS / "results_december_breakdown.csv", index=False)
fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH * 0.92, 4.2), sharex=True, height_ratios=[2.3, 1], layout="constrained")
a.plot(prepared.date, with_ramp, color=BLUE, lw=2, label="Predicted rate (submitted)")
a.plot(prepared.date, no_ramp, color=ORANGE, lw=2, ls="--", label="Same model, quarter-end ramp switched off")
for series in (with_ramp, no_ramp):
    a.annotate(f"${series[-1]:,.0f}", (prepared.date.iloc[-1], series[-1]), xytext=(5, -3), textcoords="offset points")
a.set_ylabel("Predicted rate (USD per load)"); a.legend(frameon=False, loc="upper left")
a.set_ylim(min(no_ramp.min(), with_ramp.min()) - 8, with_ramp.max() + 22)
b.plot(prepared.date, prepared.market_index, color=BLUE, lw=2)
b.set_ylabel("market_index\n(daily average)")
b.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
save(fig, "fig4_december.png")
print("ramp effect on 31 Dec: %.2f%%" % ((with_ramp[-1] / no_ramp[-1] - 1) * 100))
print("figures:", sorted(p.name for p in OUT.iterdir()))
