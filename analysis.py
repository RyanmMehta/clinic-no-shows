"""Clinic no-shows: should the clinic overbook this slot?

Fits a classification tree (v1) that predicts whether an appointment will be a
no-show, compares it with the baseline (predict "show" for everyone), turns the
prediction into an overbook/hold rule, and puts a dollar value on both plans.

Run:  .venv/bin/python analysis.py
Every number on the slides is printed here and saved in outputs/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# ---------------------------------------------------------------- settings
SEED = 42
TEST_SHARE = 0.30
MAX_DEPTH = 3            # deep enough to combine a few risk factors, shallow enough to read
MIN_LEAF = 10            # no rule is based on fewer than 10 past appointments

FEATURES = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]

# Value of each outcome per appointment (from the assignment's cost table)
VALUE_HOLD_CAME = 0          # held, patient came
VALUE_OVERBOOK_CAME = -60    # overbooked, both came: overtime + copay refund
VALUE_HOLD_NO_SHOW = -120    # held, patient did not come: empty slot
VALUE_OVERBOOK_NO_SHOW = 0   # overbooked, patient did not come: second patient filled it

# Assumed clinic volume, used only to scale the per-appointment value to a year
APPOINTMENTS_PER_DAY = 20
CLINIC_DAYS_PER_YEAR = 250
APPOINTMENTS_PER_YEAR = APPOINTMENTS_PER_DAY * CLINIC_DAYS_PER_YEAR

UPCOMING = {
    "D": dict(lead_time_days=21, prior_no_shows=1, age=27, distance_miles=9.5,
              sms_reminder=0, new_patient=1, appointment_hour=15),
    "E": dict(lead_time_days=3, prior_no_shows=0, age=61, distance_miles=2.0,
              sms_reminder=1, new_patient=0, appointment_hour=9),
}

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "clinic_appointments.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID, ACCENT, BASE_GRAY = "#1a1a1a", "#666666", "#e5e5e5", "#2a78d6", "#6b6b66"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

log_lines = []


def log(text=""):
    print(text)
    log_lines.append(str(text))


def dollars(v):
    sign = "−" if v < 0 else ("+" if v > 0 else "")
    return f"{sign}${abs(v):,.0f}"


def pct(v):
    return "n/a" if v is None or pd.isna(v) else f"{v:.1%}"


# ---------------------------------------------------------------- 1. data + split
def load_appointments(path):
    appts = pd.read_csv(path)
    appts["no_show_flag"] = (appts["no_show"] == "no-show").astype(int)
    return appts


appts = load_appointments(DATA)
log(f"Data: {len(appts)} appointments, {appts.shape[1] - 1} columns, "
    f"{appts.no_show_flag.sum()} no-shows ({appts.no_show_flag.mean():.1%})")

train, test = train_test_split(
    appts, test_size=TEST_SHARE, random_state=SEED, stratify=appts["no_show_flag"]
)
log(f"Split (stratified on no-show, seed {SEED}): {len(train)} training "
    f"({train.no_show_flag.mean():.1%} no-shows), {len(test)} test "
    f"({test.no_show_flag.mean():.1%} no-shows)")

# ---------------------------------------------------------------- 2. fit v1
tree = DecisionTreeClassifier(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF, random_state=SEED)
tree.fit(train[FEATURES], train["no_show_flag"])

rules = export_text(tree, feature_names=FEATURES, show_weights=True)
log("\nv1 tree (depth %d, min %d appointments per leaf). weights = [shows, no-shows] in training:" % (MAX_DEPTH, MIN_LEAF))
log(rules)
(OUT / "tree_rules.txt").write_text(rules)

t = tree.tree_
split_order = []
for node in range(t.node_count):  # nodes are numbered top-down, root first
    if t.feature[node] >= 0:
        depth = 0
        parent = {c: p for p in range(t.node_count) for c in (t.children_left[p], t.children_right[p]) if c >= 0}
        n = node
        while n in parent:
            n = parent[n]
            depth += 1
        split_order.append((depth, FEATURES[t.feature[node]], round(t.threshold[node], 1)))
log("Splits, root first (level, feature, threshold):")
for level, feat, thr in split_order:
    log(f"  level {level}: {feat} <= {thr}")

importance = pd.Series(tree.feature_importances_, index=FEATURES).sort_values(ascending=False)
log("\nFeature importance (share of the tree's total improvement):")
log(importance.round(3).to_string())
unused = importance[importance == 0].index.tolist()
log(f"Features the tree never splits on: {', '.join(unused) if unused else 'none'}")


# ---------------------------------------------------------------- 3. test fit, baseline vs v1
def evaluate(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0) if (tp + fp) > 0 else None
    return dict(
        model=name, TN=tn, FP=fp, FN=fn, TP=tp,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision,
        recall=recall_score(y_true, y_pred, zero_division=0),
    )


y_test = test["no_show_flag"].to_numpy()
pred_baseline = np.zeros(len(test), dtype=int)              # everyone shows
pred_v1 = tree.predict(test[FEATURES])

results = pd.DataFrame([
    evaluate("Baseline (all show)", y_test, pred_baseline),
    evaluate("v1 tree", y_test, pred_v1),
])
log("\nTest appointments (%d), no-show = positive class:" % len(test))
log(results.to_string(index=False))
log("Precision for the baseline is n/a: it never predicts a no-show.")
results.to_csv(OUT / "test_fit_baseline_vs_v1.csv", index=False)

train_acc = accuracy_score(train["no_show_flag"], tree.predict(train[FEATURES]))
test_acc = results.loc[1, "accuracy"]
log(f"\nv1 accuracy: training {train_acc:.1%}, test {test_acc:.1%} "
    f"(gap {train_acc - test_acc:+.1%}; a much higher training number would mean memorizing)")
pd.DataFrame({"set": ["training", "test"], "v1_accuracy": [train_acc, test_acc]}).to_csv(
    OUT / "v1_train_vs_test_accuracy.csv", index=False
)


# ---------------------------------------------------------------- 4. the decision rule
# Leaves numbered 1, 2, 3... left to right as drawn in tree_v1.png
LEAF_NUMBER = {node: i + 1 for i, node in enumerate(n for n in range(t.node_count) if t.feature[n] < 0)}


def leaf_path(appointment):
    """Plain-language path from the root to the leaf this appointment lands in."""
    row = pd.DataFrame([appointment])[FEATURES]
    nodes = tree.decision_path(row).indices
    steps = []
    for node in nodes[:-1]:
        feat, thr = FEATURES[t.feature[node]], t.threshold[node]
        went_left = row.iloc[0][feat] <= thr
        steps.append(f"{feat} {'<=' if went_left else '>'} {thr:.1f}")
    leaf = nodes[-1]
    shows, no_shows = t.value[leaf][0] * t.n_node_samples[leaf]
    return LEAF_NUMBER[leaf], steps, int(round(shows)), int(round(no_shows))


def overbook_or_hold(appointment):
    """Takes one appointment (dict of the 7 features) and returns 'overbook' or 'hold'."""
    row = pd.DataFrame([appointment])[FEATURES]
    return "overbook" if tree.predict(row)[0] == 1 else "hold"


log("\nDecisions for upcoming appointments:")
decision_rows = []
for name, appt in UPCOMING.items():
    leaf, steps, shows, no_shows = leaf_path(appt)
    decision = overbook_or_hold(appt)
    share = no_shows / (shows + no_shows)
    log(f"  {name}: leaf {leaf} via {' -> '.join(steps)}")
    log(f"     training appointments in this leaf: {shows + no_shows} "
        f"({no_shows} no-shows, {share:.0%}) -> {decision.upper()}")
    decision_rows.append(dict(appointment=name, **appt, leaf=leaf, path=" -> ".join(steps),
                              leaf_training_appts=shows + no_shows, leaf_no_shows=no_shows,
                              leaf_no_show_rate=round(share, 3), decision=decision))
pd.DataFrame(decision_rows).to_csv(OUT / "decisions_D_E.csv", index=False)


# ---------------------------------------------------------------- 5. value
def plan_value(r):
    return (r["TN"] * VALUE_HOLD_CAME + r["FP"] * VALUE_OVERBOOK_CAME
            + r["FN"] * VALUE_HOLD_NO_SHOW + r["TP"] * VALUE_OVERBOOK_NO_SHOW)


value = results[["model", "TN", "FP", "FN", "TP"]].copy()
value["total_on_test"] = value.apply(plan_value, axis=1)
value["per_appointment"] = value["total_on_test"] / len(test)
value["per_year"] = value["per_appointment"] * APPOINTMENTS_PER_YEAR
value.to_csv(OUT / "value_baseline_vs_v1.csv", index=False)

base_v, v1_v = value.iloc[0], value.iloc[1]
log(f"\nValue on the {len(test)} test appointments "
    f"(assumed volume {APPOINTMENTS_PER_DAY}/day x {CLINIC_DAYS_PER_YEAR} days = {APPOINTMENTS_PER_YEAR:,}/year):")
for _, r in value.iterrows():
    log(f"  {r['model']:<26} total {dollars(r['total_on_test']):>8}   "
        f"per appointment {r['per_appointment']:+.2f}   per year {dollars(r['per_year'])}")
gain_per_appt = v1_v["per_appointment"] - base_v["per_appointment"]
log(f"  v1 minus baseline: {gain_per_appt:+.2f} per appointment, "
    f"{dollars(gain_per_appt * APPOINTMENTS_PER_YEAR)} per year")

(OUT / "analysis_output.txt").write_text("\n".join(log_lines) + "\n")


# ---------------------------------------------------------------- charts and table images
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED)


# Tree picture
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(tree, feature_names=FEATURES, class_names=["shows", "no-show"], filled=False,
          impurity=False, proportion=False, rounded=True, fontsize=10, ax=ax)
for txt in ax.texts:
    txt.set_color(INK)
leaf_nodes = sorted(LEAF_NUMBER, key=LEAF_NUMBER.get)
leaf_boxes = [txt for txt in ax.texts if "class =" in txt.get_text() and "<=" not in txt.get_text()]
for txt, node in zip(leaf_boxes, leaf_nodes):
    txt.set_text(f"Leaf {LEAF_NUMBER[node]}\n" + txt.get_text())
fig.text(0.01, 0.02, "samples = training appointments in the box;  value = [came, no-show];  "
         "True = left branch", fontsize=11, color=MUTED)
fig.tight_layout()
fig.savefig(OUT / "tree_v1.png", dpi=200)
plt.close(fig)

# Compact tree for a half-slide: plain labels, one box per node
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.axis("off")
plain = {"prior_no_shows": "Prior no-shows", "sms_reminder": "SMS reminder", "age": "Age"}
leaf_order = sorted(LEAF_NUMBER, key=LEAF_NUMBER.get)
pos = {}


def place(node, y):
    """Leaves spaced evenly left to right; each split sits above the middle of its children."""
    if t.feature[node] < 0:
        pos[node] = (leaf_order.index(node), y)
    else:
        place(t.children_left[node], y - 1)
        place(t.children_right[node], y - 1)
        pos[node] = ((pos[t.children_left[node]][0] + pos[t.children_right[node]][0]) / 2, y)


place(0, 0)
leaf_y = min(y for _, y in pos.values())
for node in leaf_order:  # all leaves on the bottom row
    pos[node] = (pos[node][0], leaf_y)
for node, (x, y) in pos.items():
    if t.feature[node] >= 0:
        for child, lab in ((t.children_left[node], "yes"), (t.children_right[node], "no")):
            cx, cy = pos[child]
            ax.plot([x, cx], [y - 0.28, cy + 0.28], color=MUTED, lw=1, zorder=0)
            ax.text(x + (cx - x) * 0.35 + (-0.2 if lab == "yes" else 0.2), y - 0.28 + (cy - y) * 0.35,
                    lab, ha="center", va="center", fontsize=9, color=MUTED)
    shows, no_shows = (t.value[node][0] * t.n_node_samples[node]).round().astype(int)
    n = shows + no_shows
    if t.feature[node] >= 0:
        name, thr = FEATURES[t.feature[node]], t.threshold[node]
        question = {"sms_reminder": "No SMS reminder?",
                    "age": f"Age ≤ {int(thr)}?"}.get(
            name, "No prior no-shows?" if thr < 1 else f"Prior no-shows ≤ {int(thr)}?")
        label, color = f"{question}\n{n} appts\n{no_shows / n:.0%} no-show", INK
        box = dict(boxstyle="round,pad=0.35", fc="white", ec=MUTED)
    else:
        decision = "OVERBOOK" if no_shows > shows else "HOLD"
        label = f"Leaf {LEAF_NUMBER[node]}\n{decision}\n{n} appts · {no_shows / n:.0%}"
        color = "white" if decision == "OVERBOOK" else INK
        box = dict(boxstyle="round,pad=0.35", fc=ACCENT if decision == "OVERBOOK" else "#f2f2f2",
                   ec=ACCENT if decision == "OVERBOOK" else MUTED)
    ax.text(x, y, label, ha="center", va="center", fontsize=9.5, color=color, bbox=box, linespacing=1.3)
ax.text(-0.5, leaf_y - 0.62, "Leaf: training appointments · share that were no-shows",
        fontsize=8.5, color=MUTED, ha="left")
ax.set_xlim(-0.6, len(leaf_order) - 0.4)
ax.set_ylim(leaf_y - 0.75, 0.45)
fig.tight_layout()
fig.savefig(OUT / "tree_v1_slide.png", dpi=250)
plt.close(fig)

# Confusion matrices side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
cell_names = [["Held, came\n$0", "Overbooked, came\n−$60"],
              ["Held, no-show\n−$120", "Overbooked, no-show\n$0"]]
for ax, (_, r) in zip(axes, results.iterrows()):
    grid = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    ax.imshow(np.zeros_like(grid), cmap="Greys", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i - 0.12, f"{grid[i, j]}", ha="center", va="center",
                    fontsize=22, fontweight="bold", color=ACCENT if (i == j) else INK)
            ax.text(j, i + 0.25, cell_names[i][j], ha="center", va="center", fontsize=9, color=MUTED)
    ax.set_xticks([0, 1], ["Predicted show\n(hold)", "Predicted no-show\n(overbook)"])
    ax.set_yticks([0, 1], ["Came", "No-show"])
    ax.set_title(r.model, fontsize=12, color=INK, pad=10)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color=MUTED, linewidth=1)
    ax.tick_params(which="both", length=0, colors=INK)
    for s in ax.spines.values():
        s.set_color(MUTED)
fig.suptitle(f"Test appointments ({len(test)}): what each plan predicted vs what happened",
             fontsize=12, color=INK)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrices_baseline_vs_v1.png", dpi=200)
plt.close(fig)

# Value per appointment
fig, ax = plt.subplots(figsize=(7, 4.6))
labels = ["Baseline\n(hold every slot)", "v1 tree\n(overbook predicted no-shows)"]
vals = value["per_appointment"].to_numpy()
bars = ax.bar(labels, vals, color=[BASE_GRAY, ACCENT], width=0.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v - 0.6, f"{'−' if v < 0 else '+'}${abs(v):.2f}",
            ha="center", va="top", fontsize=14, fontweight="bold", color=INK)
ax.axhline(0, color=INK, linewidth=1)
ax.set_ylabel("Value per appointment, test set", color=MUTED)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, _: "$0" if v == 0 else f"{'−' if v < 0 else ''}${abs(v):.0f}"))
ax.set_ylim(min(vals) * 1.35, 3)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "value_per_appointment_baseline_vs_v1.png", dpi=200)
plt.close(fig)


def table_image(header, rows, path, bold_last=False, col_widths=None, width=8):
    fig, ax = plt.subplots(figsize=(width, 0.45 * (len(rows) + 1) + 0.2))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=header, cellLoc="left", colLoc="left",
                   loc="center", edges="horizontal", colWidths=col_widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(13)
    tbl.scale(1, 2.1)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_text_props(color=MUTED)
        if bold_last and r == len(rows):
            cell.set_text_props(fontweight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


table_image(
    ["Test appointments", "TN", "FP", "FN", "TP", "Accuracy", "Precision", "Recall"],
    [[r.model, r.TN, r.FP, r.FN, r.TP, pct(r.accuracy), pct(r.precision), pct(r.recall)]
     for _, r in results.iterrows()],
    OUT / "table_test_fit.png",
    col_widths=[0.36, 0.07, 0.07, 0.07, 0.07, 0.13, 0.13, 0.11], width=11,
)

table_image(
    ["v1 tree", "Accuracy"],
    [["Training appointments", pct(train_acc)], ["Test appointments", pct(test_acc)]],
    OUT / "table_train_vs_test.png", col_widths=[0.6, 0.4], width=5,
)

table_image(
    [f"Test appointments ({len(test)})", "Total", "Per appointment", f"Per year ({APPOINTMENTS_PER_YEAR:,} appts)"],
    [[r.model, dollars(r.total_on_test), f"{'−' if r.per_appointment < 0 else '+'}${abs(r.per_appointment):.2f}",
      dollars(r.per_year)] for _, r in value.iterrows()]
    + [["Difference", dollars(v1_v.total_on_test - base_v.total_on_test), f"+${gain_per_appt:.2f}",
        dollars(gain_per_appt * APPOINTMENTS_PER_YEAR)]],
    OUT / "table_value.png", bold_last=True, col_widths=[0.34, 0.16, 0.22, 0.28], width=10,
)

# Narrower versions of the two main tables, sized for half a slide
table_image(
    ["Test (120)", "TN", "FP", "FN", "TP", "Accuracy", "Precision", "Recall"],
    [["Baseline" if i == 0 else "v1 tree", r.TN, r.FP, r.FN, r.TP, pct(r.accuracy), pct(r.precision), pct(r.recall)]
     for i, (_, r) in enumerate(results.iterrows())],
    OUT / "table_test_fit_slide.png",
    col_widths=[0.2, 0.07, 0.07, 0.07, 0.07, 0.17, 0.17, 0.14], width=7.6,
)
table_image(
    ["Test (120)", "Total", "Per appt", "Per year"],
    [["Baseline" if i == 0 else "v1 tree", dollars(r.total_on_test),
      f"{'−' if r.per_appointment < 0 else '+'}${abs(r.per_appointment):.2f}", dollars(r.per_year)]
     for i, (_, r) in enumerate(value.iterrows())]
    + [["Difference", dollars(v1_v.total_on_test - base_v.total_on_test), f"+${gain_per_appt:.2f}",
        dollars(gain_per_appt * APPOINTMENTS_PER_YEAR)]],
    OUT / "table_value_slide.png", bold_last=True, col_widths=[0.28, 0.22, 0.22, 0.28], width=5.6,
)

log("\nSaved charts and tables to outputs/")
