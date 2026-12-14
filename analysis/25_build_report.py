"""Builds Freight_Rate_Report.pdf. Tables are read from the saved experiment result files."""
import json
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

A = Path(__file__).resolve().parent
ROOT = A.parent
OUT = ROOT / "Freight_Rate_Report.pdf"
TITLE = "Freight Rate Prediction: Technical Report"

# Calibri where Windows provides it, otherwise the DejaVu fonts shipped with matplotlib
WINDOWS = Path("C:/Windows/Fonts")
DEJAVU = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
CALIBRI = (WINDOWS / "calibri.ttf").is_file()
pdfmetrics.registerFont(TTFont("Body", WINDOWS / "calibri.ttf" if CALIBRI else DEJAVU / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Bold", WINDOWS / "calibrib.ttf" if CALIBRI else DEJAVU / "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold", italic="Body", boldItalic="Bold")
SCALE = 1.0 if CALIBRI else 0.9                      # DejaVu runs wider than Calibri

INK, ACCENT = colors.HexColor("#1f2328"), colors.HexColor("#1f3a5f")
MUTED, RULE, FILL = colors.HexColor("#555b63"), colors.HexColor("#b9bfc7"), colors.HexColor("#eef1f4")


def style(name, size, leading, font="Body", colour=INK, **kw):
    return ParagraphStyle(name, fontName=font, fontSize=size * SCALE, leading=leading * SCALE,
                          textColor=colour, **kw)


body = style("body", 10.5, 14.5, spaceAfter=6)
bullet = style("bullet", 10.5, 14.5, leftIndent=12, bulletIndent=2, spaceAfter=3, bulletFontName="Body")
h1 = style("h1", 13.5, 17, "Bold", ACCENT, spaceBefore=12, spaceAfter=6)
h2 = style("h2", 11, 14, "Bold", spaceBefore=6, spaceAfter=4)
cell = style("cell", 9.2, 11.2)
cell_right = ParagraphStyle("cell_right", parent=cell, alignment=2)
table_title = style("table_title", 9.4, 12, "Bold", spaceBefore=4, spaceAfter=3, keepWithNext=1)
cap = style("cap", 9, 11.5, colour=MUTED, spaceBefore=3, spaceAfter=8)
story = []
MARGIN = 20 * mm
WIDTH = A4[0] - 2 * MARGIN
tables = []


def H(text, style=h1):
    if style is h1:
        story.append(CondPageBreak(45 * mm))
    story.append(Paragraph(text, style))


def P(text, style=body):
    story.append(Paragraph(text, style))


def B(*items):
    for item in items:
        story.append(Paragraph(item, bullet, bulletText="•"))


def numeric(value):
    text = str(value).strip().lstrip("$<>+−-")
    return bool(text) and text[0].isdigit() and not any(c.isalpha() for c in text.replace("to", ""))


def T(rows, title, widths=None, note=None):
    if widths is None:
        widths = [2.4] + [1] * (len(rows[0]) - 1)
    tables.append(title)
    right = [j > 0 and all(numeric(r[j]) for r in rows[1:]) for j in range(len(rows[0]))]
    data = [[Paragraph(f"<b>{v}</b>" if i == 0 else str(v), cell_right if right[j] else cell)
             for j, v in enumerate(r)] for i, r in enumerate(rows)]
    table = Table(data, colWidths=[WIDTH * w / sum(widths) for w in widths], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, RULE), ("BACKGROUND", (0, 0), (-1, 0), FILL),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    items = [Paragraph(f"Table {len(tables)}. {title}", table_title), table]
    items.append(Paragraph(note, cap) if note else Spacer(1, 9))
    story.append(KeepTogether(items))


def figure(path, caption, width=1.0):
    image = Image(str(path))
    scale = WIDTH * width / image.imageWidth
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    story.append(KeepTogether([Spacer(1, 4), image, Paragraph(caption, cap)]))


def read(name):
    return pd.read_csv(A / name)


W6 = ["Apr-May", "May-Jun", "Jun-Jul", "Jul-Aug", "Aug-Sep", "Sep-Oct"]
grid, fail, fair = read("results_lgbm_grid.csv"), read("results_lgbm_selected.csv"), read("results_lgbm_selected_noquote.csv")
bench = grid[grid.model == "linear benchmark"]


def six(frame):
    g = frame.set_index("fold").loc[W6]
    return dict(mean=g.clean_MAE.mean(), worst=g.clean_MAE.max(), all=g.MAE.mean(), bias=g["clean_bias%"].mean())


F, Bm, X = six(fair), six(bench), six(fail)
# the headline numbers quoted everywhere must be the ones in the result files
assert (round(F["mean"], 1), round(F["worst"], 1), round(F["all"], 1), round(F["bias"], 1)) == (37.4, 53.8, 89.9, -0.3)
assert (round(Bm["mean"], 1), round(Bm["worst"], 1), round(Bm["all"], 1)) == (49.9, 53.7, 102.2)

# ------------------------------------------------------------------ 1
story.append(Spacer(1, 30 * mm))
P("Freight Rate Prediction", style("title", 28, 33, "Bold", ACCENT))
P("Technical report", style("subtitle", 16, 20, spaceAfter=14))
P("Predicting the posted rate of 12,000 truck loads dated November and December 2025 from labelled loads dated "
  "January to October 2025.", style("lead", 11.5, 16, spaceAfter=14))
P("Spotter Machine Learning Engineer assessment<br/><b>Author:</b> Sanjay B", style("by", 10.5, 16, spaceAfter=26))
P("Contents", style("contents", 11.5, 15, "Bold", spaceAfter=6))
toc = TableOfContents(levelStyles=[style("toc", 10.5, 16.5)], dotsMinLevel=0)
story.append(toc)
story.append(PageBreak())

H("Summary")
T([["Six-window validation", "Clean MAE", "Worst window", "All-row MAE", "Bias"],
   ["Hybrid model, nested selection (the validated estimate)", f"${F['mean']:.1f}", f"${F['worst']:.1f}",
    f"${F['all']:.1f}", "−0.3%"],
   ["Linear benchmark", f"${Bm['mean']:.1f}", f"${Bm['worst']:.1f}", f"${Bm['all']:.1f}", f"{Bm['bias']:.1f}%".replace("-", "−")]],
  "Validation results over six two-month windows", [3.4, 1, 1.1, 1.1, 0.8],
  "MAE is the mean absolute error in dollars. “Clean” leaves suspected label errors out of the score; “all-row” keeps "
  "them. Bias is the mean of predicted ÷ actual − 1 on clean rows; negative means too low.")
P("<b>These figures are optimistic.</b> The same six windows guided many modelling decisions, so the results carry "
  "<b>selection bias</b>. They are not a guarantee of November–December performance. No untouched "
  "labelled period remains to measure that.")
P("The submitted model is a <b>hybrid</b>: a log-linear model predicts the price, and LightGBM corrects what the "
  "linear model misses. One fixed configuration is submitted; it keeps the design that every validation window "
  "selected, but not every per-window setting (section 7).")

H("1. Problem statement")
P("Each load has a pickup and delivery city with coordinates, distance, equipment type, weight, date, market_index "
  "and quote_signal. The target is posted_rate in dollars. The loads to predict are all later than the training "
  "data, so this is a <b>forecasting</b> problem. The assessment does not state the scoring metric; MAE, RMSE, MAPE "
  "and bias were tracked.")

H("2. Data exploration and data quality")
T([["File", "Rows", "Dates", "Label"],
   ["train-test.csv", "48,000", "1 Jan to 31 Oct 2025", "yes"],
   ["validation.csv", "12,000", "1 Nov to 31 Dec 2025", "no"],
   ["december-chart-inputs.csv", "31", "1 to 31 Dec 2025", "no; no market_index or coordinates"]],
  "Data files provided", [2, 0.8, 1.6, 2])
T([["Issue found", "Evidence", "Treatment"],
   ["Suspected label errors (about 1.4%)", "Rate ÷ expected rate forms separate clusters with empty gaps; a "
    "classifier cannot predict which rows (AUC about 0.51)", "Excluded from training only; still scored in all-row "
    "metrics"],
   ["Negative weights (292 train, 145 validation)", "Same size range and similar price slope as positive weights",
    "Absolute value"],
   ["Missing weight (0.6% / 1.4%)", "No clear link with price", "Training median (linear); missing (trees)"],
   ["Missing market_index (0.8% / 2.1%)", "Daily-level signal", "Same-day average at prediction (section 10)"],
   ["8 cities absent from training", "1,447 validation loads touch them", "Coordinates, not city identity"],
   ["Coordinates are not real geography", "Distance is about 1.18 × straight-line distance", "Used as numeric "
    "features only"],
   ["Duplicates, category variants", "None found", "Checked by the pipeline"]],
  "Data quality issues and treatment", [1.7, 2.4, 1.6])
figure(A / "figures" / "fig1_label_noise.png",
       "Figure 1. Most loads sit near 1.0; two separate clusters look like label errors. The gaps between clusters are why these rows are treated as errors. This is an inference; how they "
       "arose is unknown.")
P("Other observations: price per mile falls with distance (fixed costs per load), equipment matters (Reefer above "
  "Flatbed above Dry Van), and market_index is a strong signal that raw correlation hides (0.03 with price, 0.43 "
  "with distance-adjusted rate on clean rows).")

H("3. Validation and data split")
P("<b>No random splitting.</b> Every test uses a model trained only on earlier dates. On a single split (train "
  "January–August, test September–October), a random split of the same size made the log-linear model look far "
  "better than it was: clean MAE $59 against $103. The cause was price drift, which a random split hides.")
base = read("results_baselines.csv")
base = base[~base.model.str.startswith("LightGBM")]
T([["Initial baseline", "Split", "Clean MAE", "All-row MAE", "All-row MAPE"]] +
  [[r.model, r.split, f"${r.clean_MAE:.0f}", f"${r.MAE:.0f}", f"{r['MAPE%']:.1f}%"] for _, r in base.iterrows()],
  "Initial baselines, chronological and random splits", [2.2, 1.4, 1, 1, 1],
  "These first linear baselines included quote_signal; its effect on them was negligible.")
P("From then on, models were compared on <b>six two-month windows</b> (April–May through September–October), each "
  "trained on all earlier data. The windows overlap, so they are not six independent tests. The label-error rule, "
  "imputation, coefficients and lane history are fitted on each window's training rows only. For the final "
  "LightGBM estimate, <b>nested selection</b> was used: features and settings for a window were chosen on the two "
  "months before it, then the window was scored once.")

H("4. Market level: A/B/C experiments")
abc = read("results_abc.csv")
rows = [["Clean MAE ($)"] + W6 + ["Mean"]]
for key, label in [("A", "A: market_index only"), ("B", "B: + straight-line trend"), ("C 4w", "C: + last 4 weeks' level")]:
    s = abc[abc.option == key].set_index("fold").clean_MAE[W6]
    rows.append([label] + [f"{v:.0f}" for v in s] + [f"{s.mean():.0f}"])
T(rows, "Market-level options, clean MAE by window ($)", [2.4] + [1] * 7)
P("A ignores a climb of about 0.8–0.9% per month and predicts low. B follows it but overshoots July–August, because "
  "its training data ended on a price spike. C adapts, but lags a rising market.")

H("5. Quarter-end discovery and the ramp experiment")
P("Looking for the cause of B's failure showed that prices <b>ramp up during March, June and September and then "
  "reset</b>. The pattern was found by inspecting all labelled data (exploratory) and only then tested forward in "
  "time.")
figure(A / "figures" / "fig2_quarter_end.png",
       "Figure 2. Prices ramp up through quarter-end months, then reset (2025). Weekly price level left after distance, equipment, weight, location, market_index and a straight "
       "trend. Exploratory: uses all labelled data.")
ramp = read("results_ramp.csv")
rows = [["Clean MAE ($)"] + W6 + ["Mean"]]
for key in ["Frozen + binary flag", "Frozen + gradual ramp", "Continuing + gradual ramp"]:
    s = ramp[ramp.model == key].set_index("fold").clean_MAE[W6]
    rows.append([key] + [f"{v:.0f}" for v in s] + [f"{s.mean():.1f}"])
T(rows, "Quarter-end variants, clean MAE by window ($)", [2.4] + [1] * 7,
  "“Frozen” holds the trend at its last training value; “continuing” extrapolates it.")
P("A rule fixed before the run required the gradual ramp to win every window containing a quarter-end, not lose "
  "elsewhere by more than $1, and improve the average by 2%. With a linear model it failed (April–May was $8 worse; "
  "average gain 1.7%), so the simpler flag stayed as the <b>linear benchmark</b>. The ramp was carried into the "
  "LightGBM experiments as a candidate.")

H("6. LightGBM experiments")
rows = [["Fixed settings, clean MAE ($)"] + W6 + ["Mean"]]
for key, label in [("linear benchmark", "Linear benchmark"), ("lgbm none / none", "LightGBM, base features"),
                   ("lgbm raw / none", "+ raw date"), ("lgbm detrend / none", "+ detrended target"),
                   ("lgbm hybrid / none", "Hybrid, no quarter-end"), ("lgbm hybrid / binary", "Hybrid + flag"),
                   ("lgbm hybrid / ramp", "Hybrid + ramp")]:
    s = grid[grid.model == key].set_index("fold").clean_MAE[W6]
    rows.append([label] + [f"{v:.0f}" for v in s] + [f"{s.mean():.1f}"])
T(rows, "LightGBM design grid at fixed settings, clean MAE by window ($)", [2.4] + [1] * 7,
  "This grid was compared on the test windows themselves. It explains the design; it is not a performance estimate.")
P("Trees cannot extrapolate a trend: beyond the last training date they repeat what they saw there. The hybrid lets "
  "the linear part carry the market level and lets the trees learn the rest.")

H("7. The quote_signal failure")
P(f"The first nested selection <b>failed</b>: clean MAE ${X['mean']:.1f} on average and ${X['worst']:.0f} on "
  "April–May. For that window it had selected quote_signal, which helped on the earlier months.")
T([["Months", "Correlation of quote_signal with actual rate per mile (clean rows)"],
   ["January, February, March, June, September", "+0.996 to +0.997"],
   ["April, May, July, October", "−0.993 to −0.994"],
   ["August", "−0.02"],
   ["November, December (no prices; against feature-expected rate)", "0.00 and −0.01"]],
  "Correlation of quote_signal with rate per mile, by month", [2.6, 3])
P("It follows the actual price more closely than the price expected from other features, so it appears to be partly "
  "derived from the target. Its direction changes between months and it carries nothing in the months to predict. "
  "It was removed from every candidate and the nested selection repeated. <b>This amendment was made after seeing "
  "the failure</b>, which is one source of the selection bias described above. Earlier in the project the signal had "
  "been judged merely weak: pooled correlations cancel because of the sign changes.")
figure(A / "figures" / "fig3_validation.png",
       "Figure 3. Clean-row error by validation window (lower is better). Nested selection without quote_signal against the linear benchmark. May–June is a tie: its "
       "selection data contained no earlier quarter-end.")
choices = json.loads((A / "results_lgbm_choices_noquote.json").read_text())
T([["Window", "Design", "Quarter-end", "Extra features", "Settings"]] +
  [[w, c["trend"], c["cal"], ", ".join(c["extras"]), c["config"]] for w, c in choices.items()],
  "Settings chosen by nested selection for each window", [0.9, 0.8, 1, 2.2, 1.2],
  "Choices made from earlier data only. All six chose the hybrid design and lane history (“lane”).")

H("8. Submitted architecture")
P("<b>predicted rate = exp(linear prediction of log rate + LightGBM correction)</b>")
T([["Part", "Definition"],
   ["Linear base", "Least squares on log(rate): distance, log distance, |weight|, equipment, coordinates, "
    "market_index, day number, quarter-end ramp. The day number is held at the last training day."],
   ["Correction", "LightGBM on the linear residual: the same base features, quarter-end ramp, lane history"],
   ["Quarter-end ramp", "day of month ÷ days in month in March, June, September, December; otherwise 0"],
   ["Lane history", "Mean linear residual of the same lane (directed pickup→delivery pair) over loads dated "
    "strictly earlier"],
   ["LightGBM settings", "15 leaves, depth 5, learning rate 0.03, 800 trees, min child 50, L2 1, seed 42"],
   ["Excluded", "quote_signal, load_id"]], "Submitted model definition", [1.3, 4.4])
P("The linear part uses the ramp rather than the benchmark's flag, matching the hybrid experiments. The LightGBM "
  "settings were set in advance and not tuned on the six windows, but the choice of ramp and lane history was "
  "informed by them. The validated figures belong to the selection procedure, not to this exact configuration. Code: <b>freight/</b> (data, features, linear base, "
  "residual correction, pipeline, evaluation) with train.py, predict.py and 18 automated tests.")
P("<b>Leakage controls:</b> everything learned comes from the training frame; a test triples all later prices and "
  "confirms predictions do not change. The trees train on in-sample linear residuals, which differ from out-of-fold "
  "residuals by only 0.03–0.05% per row, so chronological stacking was not added.")

H("9. Diagnostics of the submitted configuration")
P("One forecast per load, April–October, clean rows. These describe where errors occur; they are not an additional "
  "validation claim.")
dist = read("results_phase5_distance.csv")
T([["Distance (miles)", "Loads", "MAE", "MAPE", "Bias"]] +
  [[r.distance.replace("-", "–"), f"{int(r.rows):,}", f"${r.MAE:.0f}", f"{r['MAPE%']:.2f}%",
    f"{r['bias%']:.2f}%".replace("-", "−")]
   for _, r in dist.iterrows()], "Error by distance band, submitted configuration", [1.6, 1, 1, 1, 1])
history = read("results_phase5_history.csv").set_index("lane_history_count")
assert [round(history.MAE[k]) for k in ["unseen", "1-3", "4-7", "8-15", "16+"]] == [40, 40, 37, 35, 35]
assert (history.MAE < history.linear_MAE).all()
B("Dollar error grows with distance; percentage error does not. No distance band is a particular weakness.",
  "Lanes with three or fewer earlier loads, including none, average about $40, against $35–37 for lanes with more "
  "history. Every history group does better than the linear model. In a "
  "simulation with 8 held-out cities, error rose from about $41 to $44.",
  "Among 1,396 lanes with at least 10 loads, the worst average error is about 3%. There is some real lane-level "
  "bias beyond chance, but it is small and weakly persistent (correlation 0.28).",
  "The main weakness is time: May and October, both two months ahead of training, were predicted about 1.8% low.")

H("10. Final prediction methodology")
P("The model was trained once on train-test.csv (47,323 rows after excluding 677 suspected label errors) and applied "
  "without further tuning.")
P("<b>Missing market_index</b> (249 validation loads, and every December chart row) is filled with the average of "
  "that day's available values among the loads being predicted; if a day had none, the latest earlier day; otherwise "
  "the training median. Only date and market_index are read: no prices, and never a later day. Filling with the "
  "training median instead would have raised those predictions by about 2%. The method assumes a day's loads are "
  "known together. The assessment instructions contain no restriction on this.")
P("Checks passed: 12,000 rows, load_id order identical to the template, no missing, duplicate or non-positive "
  "values; the official score.py accepted both files.")
story.append(CondPageBreak(85 * mm))
P("Fixed December chart produced by the provided score.py", h2)
figure(ROOT / "scorer_results" / "candidate_december.png",
       "Figure 4. Official chart. These are model predictions, not observed prices.")
figure(A / "figures" / "fig4_december.png",
       "Figure 5. December 2025 predictions for Lexington to Fort Wayne (360 miles, Dry Van, 32,000 lb), not actual "
       "prices: as submitted, and with the model's quarter-end ramp switched off for comparison, above the daily "
       "market_index. The ramp adds about 2.9% by 31 December. The weekly wave follows market_index. The ramp is "
       "inferred from March, June and September; no December prices exist, so neither line can be checked.", 0.92)

story.append(CondPageBreak(95 * mm))     # keep the last two sections together
H("11. Limitations")
B("Selection bias: the six windows were used repeatedly, including for the removal of quote_signal.",
  "No November, December or holiday prices exist. The quarter-end ramp rests on three quarter-ends, none of them a "
  "December.",
  "The trend is frozen. If prices kept rising, November–December predictions may be roughly 1–2% low.",
  "Lane history is fixed at training time.",
  "The label-error rule uses thresholds chosen after seeing the data.",
  "Not production ready: no monitoring, drift alerts, retraining schedule or independent hold-out.")
H("12. Future improvements")
B("Score against real November–December prices, then re-estimate the level and the quarter-end effect.",
  "Retrain monthly and refresh lane history; monitor bias by forecast horizon.",
  "Collect more than one year of data to separate seasonality from trend.",
  "Ask how quote_signal and market_index are produced, and whether they are available at quoting time.",
  "Add prediction intervals and flag loads outside the training range.")


class NumberedCanvas(Canvas):
    """Draws the border on every page, and header and "Page x of y" on every page after the title page."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pages = []

    def showPage(self):
        self.pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        for state in self.pages:
            self.__dict__.update(state)
            self.frame(len(self.pages))
            super().showPage()
        super().save()

    def frame(self, total):
        width, height = A4
        self.setStrokeColor(RULE)
        self.setLineWidth(0.8)
        self.rect(10 * mm, 10 * mm, width - 20 * mm, height - 20 * mm)
        if self._pageNumber == 1:
            return
        self.setFont("Body", 8.5)
        self.setFillColor(MUTED)
        self.drawString(MARGIN, height - 17 * mm, TITLE)
        self.drawRightString(width - MARGIN, height - 17 * mm, "Spotter ML Engineer assessment")
        self.setLineWidth(0.5)
        self.line(MARGIN, height - 19 * mm, width - MARGIN, height - 19 * mm)
        self.drawCentredString(width / 2, 14 * mm, f"Page {self._pageNumber} of {total}")


class Report(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "h1":
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page))


document = Report(str(OUT), pagesize=A4, title=TITLE, author="Sanjay B")
area = Frame(MARGIN, 19 * mm, WIDTH, A4[1] - 43 * mm, leftPadding=0, rightPadding=0, topPadding=0,
             bottomPadding=0)
document.addPageTemplates(PageTemplate(id="page", frames=[area]))
document.multiBuild(story, canvasmaker=NumberedCanvas)
print("wrote", OUT)
