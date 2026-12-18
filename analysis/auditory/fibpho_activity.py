#!/usr/bin/env python3
"""
Were the Tethered Photometry Mice Less Active?
==============================================

The two photometry mice (K30.5 and K30.7) ran the maze tethered by an
optical patch cord. This script asks whether they simply moved less than
the untethered Experiment 1 cohort, using the first 5 minutes of the
silent habituation block that opens every session, before any sound:

    distinct arms   how many of the 8 arms the mouse entered at least once
    entries         every arm entry, repeats included

An entry is one row of the session's detailed visit log in ROI1 to ROI8,
as in preference_analysis_config.load_session_visits. The window starts at
the first event the log holds for the habituation. At that moment the
tracker logs every zone at once, within a few hundredths of a second, as it
starts up; these rows are not entries and are left out (every event within
STARTUP_S of the first). The next event comes at least half a second later
in every session.

The frames an arm must stay empty before the mouse counts as having left
it (the exit rule) rose from 1 to 15 during the photometry week, 2 to 5
December 2025. With a short rule a flicker of the tracking splits one visit
into several entries. A logged visit ends when the rule is met, so visits
are hardly ever shorter than the rule, and the shortest visits of each log
show which rule it ran under (printed in stats.txt): about 1, 2, 8 and then
15 frames, with the changes at the times in EXIT_RULES. Every cohort log
shows 15. The committed code has the 2 (a3f951a) and the 15 (13f26f8); the 8
survives only in a comment. Logs with a shorter rule are put under the 15
frame one: two entries into the same arm count as one when the gap between
them is shorter than the frames the 15 frame rule would have added, at the
camera's 30 frames a second. Each arm is judged on its own, as the software
does. The count without this step is kept as entries_raw. Distinct arms
cannot change with it. stats.txt repeats the comparison with longer exit
rules applied to every mouse alike.

Over the whole 15 minutes of the habituation two further figures follow the
visits as they add up. The block's clock can start before the mouse is in
the maze, and the software logged the cohort in the maze for only part of
the block but the photometry mice for nearly all of it on most days. Visits
are therefore given per minute of the block and per minute the software
logged the mouse in the maze (time_in_maze_ms, at most the block's length).

A session counts if its trials log says the habituation ran for at least
5 minutes and its first logged event falls inside that habituation. A
session restarted after a false start keeps only the run that passes; if
more than one passes, the earliest. Only sessions with a detailed visit
log can be timed, so the cohort here is the mice tested from December 2025
onwards; the mice tested earlier in 2025 have only per block totals.

Days are compared two ways:
    by stimulus family  each photometry day against the cohort day of the
                        same family: envelope modulation (day 1 for both),
                        intervals (the cohort's first interval day, day 2
                        for both), sequences and vocalisations
    mean over all days  one point per mouse, its mean over every day it ran

With two tethered mice there is no group test. Each tethered mouse is
placed within the cohort's spread: its distance from the cohort mean in
cohort standard deviations (z) and its percentile (the percentage of
cohort mice below it, ties counted half).

Usage:
    python fibpho_activity.py [DATA_DIR] [--photometry DIR] [--paper-figures DIR]

    DATA_DIR      Experiment 1 sessions (8_arms_w_voc)
    --photometry  the photometry sessions; defaults to "dopamine recordings"
                  beside DATA_DIR

Outputs (DATA_DIR/BATCH_ANALYSIS/tethered_activity/):
    sessions.csv                   one row per session used
    stats.txt                      every value, with z and percentile
    fig_activity_by_day_both       by family: distinct arms and entries
    fig_activity_by_day_entries    by family: entries only
    fig_activity_mean_both         mean over days: distinct arms and entries
    fig_activity_mean_entries      mean over days: entries only
    fig_activity_cumulative_visits visits adding up over the 15 min, with
                                   visits per minute of block and in maze
    fig_activity_cumulative_arms   distinct arms adding up over the 15 min
    fig_activity_overall           the same measures with every mouse once,
                                   averaged over the matched days it ran
    ..._smoother_lines             the last three again, each running total read
                                   once a minute and joined by straight lines
                                   instead of a step at every visit
    each as .png and .pdf; with --paper-figures DIR the figures are also
    written to DIR in the thesis style (text width 426.79 pt)
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

WINDOW_S = 300.0           # first 5 minutes of the habituation
STARTUP_S = 0.1            # the tracker's start-up frame
ROIS = [f"ROI{i}" for i in range(1, 9)]
TEXT_WIDTH_IN = 426.79 / 72.27
BLOCK_S = 900.0            # the whole habituation
SMOOTH_S = 60              # the _smoother_lines figures read each running total once a minute
FPS = 30.0
# exit rule in frames from each session start time on, read from the shortest visits
EXIT_RULES = [("2025-12-02_00_00", 1), ("2025-12-03_12_00", 2),
              ("2025-12-03_14_30", 8), ("2025-12-05_13_00", 15)]
TARGET_RULE_S = 15 / FPS
CHECK_RULES_S = (0.5, 1.0, 2.0)   # exit rules applied to every mouse alike, as a check

# photometry day folder -> the cohort day of the same stimulus family
FAMILIES = [("temporal_envelope_modulation", "w1_d1", "Envelope modulation"),
            ("intervals", "w1_d2", "Intervals"),
            ("sequences", "w2_sequences", "Sequences"),
            ("vocalisations", "w2_vocalisations", "Vocalisations")]
MEASURES = [("distinct_arms", "Distinct arms entered\nin the first 5 min"),
            ("entries", "Arm entries\nin the first 5 min")]
TETHERED_COLOURS = {"K30_5": "#1565C0", "K30_7": "#E65100"}
COHORT_COLOUR = "#7F7F7F"


# -- one session -------------------------------------------------------

def habituation_window(dv_path):
    """First WINDOW_S of a log's habituation, or None if the log cannot give it."""
    folder = os.path.dirname(dv_path)
    trials = glob.glob(os.path.join(folder, "trials_*.csv"))
    dv = pd.read_csv(dv_path)
    for col in ("trial_ID", "sound_on_time", "time_spent_seconds"):
        dv[col] = pd.to_numeric(dv[col], errors="coerce")
    hab = dv[dv["trial_ID"] == 1].dropna(subset=["sound_on_time", "time_spent_seconds"])
    if hab.empty or not trials:
        return None
    t = pd.read_csv(trials[0])
    row = t[t["trial_ID"] == 1][["trial_start_time", "end_trial_time"]].dropna()
    if row.empty:
        return None
    start, end = float(row.iloc[0, 0]), float(row.iloc[0, 1])
    t0 = hab["sound_on_time"].min()
    # the habituation ran 5 min, and this log's events belong to it
    if end - start < WINDOW_S or not (start - 5 <= t0 <= end):
        return None
    rel = hab["sound_on_time"] - t0
    seen = hab.assign(t=rel)[(rel >= STARTUP_S) & (rel < BLOCK_S)]
    arms = seen[seen["ROI_visited"].isin(ROIS)]
    began = re.search(r"time_(\d{4}-\d{2}-\d{2}_\d{2}_\d{2})", os.path.basename(folder)).group(1)
    rule = [frames for since, frames in EXIT_RULES if began >= since][-1]
    visits = {s: merged_visits(arms, s - rule / FPS) for s in CHECK_RULES_S}
    times, names = visits[TARGET_RULE_S]
    in_maze = pd.to_numeric(t.loc[t["trial_ID"] == 1, "time_in_maze_ms"], errors="coerce").max()
    in_maze_min = min(in_maze / 1000, BLOCK_S) / 60
    zones = dv[~((dv["trial_ID"] == 1) & (dv["sound_on_time"] < t0 + STARTUP_S))]
    first = {a: times[names == a].min() for a in np.unique(names)}
    return {"start": t0, "date": began, "exit_frames": rule,
            "shortest_visits_frames": FPS * zones["time_spent_seconds"].quantile(0.05),
            "distinct_arms": int(len(np.unique(names[times < WINDOW_S]))),
            "entries": int((times < WINDOW_S).sum()),
            "entries_raw": int((arms["t"] < WINDOW_S).sum()),
            "first_detected_s": seen["t"].min(),
            "minutes_in_maze": in_maze_min,
            "visits_15min": len(times), "visits_15min_raw": len(arms),
            "visits_per_min": len(times) / (BLOCK_S / 60),
            "visits_per_min_in_maze": len(times) / in_maze_min,
            "arms_15min": len(first),
            "minutes_to_all_8": max(first.values()) / 60 if len(first) == 8 else np.nan,
            **{f"visits_per_min_in_maze_exit_{s:g}s": len(v[0]) / in_maze_min
               for s, v in visits.items()},
            "startup_rows": int((rel < STARTUP_S).sum()),
            "log": os.path.relpath(dv_path, os.path.dirname(os.path.dirname(folder))),
            "_visit_t": times, "_first_t": np.sort(list(first.values()))}


def merged_visits(arms, gap_s):
    """Start time and arm of every visit, re-entries into one arm within gap_s being one visit."""
    times, names = [], []
    for name, g in arms.sort_values("t").groupby("ROI_visited"):
        on = g["t"].to_numpy(float)
        off = np.maximum.accumulate(on + g["time_spent_seconds"].to_numpy(float))
        new = np.ones(len(on), bool)
        if gap_s > 1e-9:
            new[1:] = on[1:] - off[:-1] >= gap_s
        times.extend(on[new])
        names.extend([name] * int(new.sum()))
    order = np.argsort(times)
    return np.array(times)[order], np.array(names)[order]


def best_session(folders):
    """The earliest folder (searched with its subfolders) whose habituation passes."""
    found = []
    for folder in folders:
        for p in sorted(glob.glob(os.path.join(folder, "**", "*detailed_visits*.csv"),
                                  recursive=True)):
            w = habituation_window(p)
            if w is not None:
                found.append(w)
    return min(found, key=lambda w: w["start"]) if found else None


def collect(data_dir, photometry_dir):
    import preference_analysis_config as cfg
    cfg.BASE_PATH = data_dir
    rows, skipped = [], []
    by_key = {}
    for s in cfg.discover_sessions():
        by_key.setdefault((s.mouse_id, s.day), []).append(s.session_folder)
    for (mouse, day), folders in sorted(by_key.items()):
        w = best_session(folders)
        if w is None:
            skipped.append((mouse, day))
            continue
        rows.append({"group": "untethered", "mouse": mouse, "day": day, **w})
    for ph_day, cohort_day, _ in FAMILIES:
        for folder in sorted(glob.glob(os.path.join(photometry_dir, ph_day, "time_*"))):
            mouse = folder.split("mouse")[-1]
            w = best_session([folder])
            if w is None:
                skipped.append((mouse, ph_day))
                continue
            rows.append({"group": "tethered", "mouse": mouse, "day": cohort_day, **w})
    return pd.DataFrame(rows), skipped


# -- where a tethered mouse sits ---------------------------------------

def placement(x, cohort):
    cohort = np.asarray(cohort, float)
    z = (x - cohort.mean()) / cohort.std(ddof=1)
    pct = 100 * ((cohort < x).sum() + 0.5 * (cohort == x).sum()) / len(cohort)
    return z, pct


def panels(t, by_day):
    """One entry per column: (title, cohort rows, tethered rows)."""
    out = []
    if by_day:
        for _, day, title in FAMILIES:
            d = t[t["day"] == day]
            out.append((title, d[d["group"] == "untethered"], d[d["group"] == "tethered"]))
    else:
        m = t.groupby(["group", "mouse"], as_index=False)[[c for c, _ in MEASURES]].mean()
        out.append(("Mean over all days", m[m["group"] == "untethered"],
                    m[m["group"] == "tethered"]))
    return out


# -- figures -----------------------------------------------------------

def jitter(values, top, width=0.13):
    """Spread values that would overlap (within 5% of the axis) sideways, the same way every run."""
    values = np.asarray(values, float)
    bins = np.round(values / (0.05 * top))
    off = np.zeros(len(values))
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) > 1:
            off[idx] = np.linspace(-width, width, len(idx))
    return off


def draw(t, path, by_day, measures, thesis=False):
    cols = panels(t, by_day)
    nrow, ncol = len(measures), len(cols)
    if thesis:
        w = TEXT_WIDTH_IN if by_day else TEXT_WIDTH_IN * 0.5
        size = (w, 1.75 * nrow + 0.35)
    else:
        size = (3.0 * ncol + 0.8, 3.0 * nrow + 0.4)
    fig, axes = plt.subplots(nrow, ncol, figsize=size, squeeze=False)
    fs_small = 5.5 if thesis else 7.5
    for i, (col, ylabel) in enumerate(measures):
        top = max([8 if col == "distinct_arms" else 0]
                  + [max(coh[col].max(), teth[col].max()) for _, coh, teth in cols])
        for j, (title, coh, teth) in enumerate(cols):
            ax = axes[i, j]
            c = coh[col].to_numpy(float)
            mean, sd = c.mean(), c.std(ddof=1)
            # the cohort's mean and one standard deviation either side, across both groups
            ax.axhspan(mean - sd, mean + sd, color=COHORT_COLOUR, alpha=0.13, lw=0)
            ax.axhline(mean, color=COHORT_COLOUR, lw=0.8, ls=(0, (4, 2)))
            ax.scatter(np.zeros(len(c)) + jitter(c, top), c, s=9 if thesis else 18,
                       color=COHORT_COLOUR, alpha=0.8, lw=0, zorder=3)
            labels = []
            for k, (_, r) in enumerate(teth.sort_values("mouse").iterrows()):
                colour = TETHERED_COLOURS.get(r["mouse"], "black")
                ax.scatter(1 + (k - 0.5) * 0.16, r[col], s=16 if thesis else 30,
                           color=colour, lw=0, zorder=4)
                z, _ = placement(r[col], c)
                labels.append((f"{r['mouse'].replace('_', '.')}: z = {z:+.1f}", colour))
            ax.set_xlim(-0.55, 1.55)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([f"Untethered\n(n = {len(c)})", f"Tethered\n(n = {len(teth)})"])
            ax.set_ylim(0, top * 1.32)
            if col == "distinct_arms":
                ax.set_yticks(range(0, 9, 2))
            # the z of each tethered mouse, stacked in the headroom above the points
            for k, (text, colour) in enumerate(labels):
                ax.text(0.97, 0.97 - 0.085 * k, text, transform=ax.transAxes, ha="right",
                        va="top", fontsize=fs_small, color=colour)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(title, fontsize=7 if thesis else 10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    ms = 3.5 if thesis else 5
    handles = [plt.Line2D([], [], ls="", marker="o", ms=ms, color=COHORT_COLOUR,
                          label="Untethered mouse")]
    handles += [plt.Line2D([], [], ls="", marker="o", ms=ms, color=c,
                           label=f"{m.replace('_', '.')} (tethered)")
                for m, c in TETHERED_COLOURS.items()]
    # the band and the dashed line drawn as one key
    handles.append((plt.Rectangle((0, 0), 1, 1, color=COHORT_COLOUR, alpha=0.13, lw=0),
                    plt.Line2D([], [], color=COHORT_COLOUR, lw=0.8, ls=(0, (4, 2)))))
    labels = [h.get_label() for h in handles[:-1]] + ["Untethered mean and 1 SD"]
    ncol_leg = 4 if by_day else 2
    fig.legend(handles, labels, loc="lower center", ncol=ncol_leg, frameon=False,
               fontsize=6 if thesis else 8, handletextpad=0.4, columnspacing=1.2)
    rows_leg = int(np.ceil(len(handles) / ncol_leg))
    legend_in = 0.16 * rows_leg + 0.04         # height the legend needs, in inches
    fig.tight_layout(rect=(0, legend_in / size[1], 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300 if thesis else 200)
    plt.close(fig)


def curve(times):
    """A count that steps up at each time, from 0 to the end of the block, in minutes."""
    return np.r_[0, times, BLOCK_S] / 60, np.r_[0, np.arange(1, len(times) + 1), len(times)]


def counts_at(times, grid):
    """The running total of a mouse at each time of grid."""
    return np.searchsorted(times, grid, side="right")


def draw_curves(ax, d, col, thesis, smooth=False):
    """One line per mouse for one day, and the cohort's mean. With smooth, each total is
    read once every SMOOTH_S and the readings joined by straight lines, instead of a step
    at every visit."""
    coh = d[d["group"] == "untethered"]
    grid = np.arange(0, BLOCK_S + 1, SMOOTH_S if smooth else 5)

    def line(times, **style):
        if smooth:
            ax.plot(grid / 60, counts_at(times, grid), solid_joinstyle="round", **style)
        else:
            ax.step(*curve(times), where="post", **style)

    for times in coh[col]:
        line(times, color=COHORT_COLOUR, alpha=0.45, lw=0.5 if thesis else 0.8)
    mean = np.mean([counts_at(times, grid) for times in coh[col]], axis=0)
    ax.plot(grid / 60, mean, color="black", lw=0.9 if thesis else 1.4, ls=(0, (4, 2)), zorder=4)
    for _, r in d[d["group"] == "tethered"].sort_values("mouse").iterrows():
        line(r[col], color=TETHERED_COLOURS[r["mouse"]], lw=1.2 if thesis else 2, zorder=5)
    ax.set_xlim(0, BLOCK_S / 60)
    ax.set_xticks([0, 5, 10, 15])
    ax.spines[["top", "right"]].set_visible(False)


def curve_legend(fig, thesis, dots):
    line = lambda c, lw, ls="-", m="": plt.Line2D([], [], color=c, lw=lw, ls=ls, marker=m, ms=3)
    m = "o" if dots else ""
    handles = [line(COHORT_COLOUR, 0.8, m=m)] + [line(c, 1.4, m=m)
                                                 for c in TETHERED_COLOURS.values()]
    handles.append(line("black", 1, (0, (4, 2))))
    labels = ["Untethered mouse"] + [f"{k.replace('_', '.')} (tethered)"
                                     for k in TETHERED_COLOURS] + ["Untethered mean"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=6 if thesis else 8, handletextpad=0.5, columnspacing=1.4)


def save_curves(fig, path, thesis):
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300 if thesis else 200)
    plt.close(fig)


def fig_cumulative_visits(t, path, thesis=False, smooth=False):
    size = (TEXT_WIDTH_IN, 4.1) if thesis else (11, 7)
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25])
    days = [(t[t["day"] == day], title) for _, day, title in FAMILIES]
    top = 1.05 * max(len(v) for d, _ in days for v in d["_visit_t"])
    for k, (d, title) in enumerate(days):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        draw_curves(ax, d, "_visit_t", thesis, smooth)
        ax.set_ylim(0, top)
        ax.set_title(title)
        if k % 2 == 0:
            ax.set_ylabel("Cumulative arm visits")
        if k >= 2:
            ax.set_xlabel("Minutes of silent habituation")
    for i, (col, label) in enumerate([("visits_per_min", "Visits per minute of the block"),
                                      ("visits_per_min_in_maze", "Visits per minute in the maze")]):
        ax = fig.add_subplot(gs[i, 2])
        high = max(d[col].max() for d, _ in days)
        for x, (d, _) in enumerate(days):
            c = d.loc[d["group"] == "untethered", col].to_numpy(float)
            ax.scatter(x - 0.12 + jitter(c, high), c, s=6 if thesis else 16,
                       color=COHORT_COLOUR, alpha=0.8, lw=0)
            ax.plot([x - 0.3, x + 0.06], [c.mean()] * 2, color="black",
                    lw=0.9 if thesis else 1.4, ls=(0, (2.5, 1.2)), zorder=4)
            for j, (_, r) in enumerate(d[d["group"] == "tethered"].sort_values("mouse").iterrows()):
                ax.scatter(x + 0.2 + 0.12 * j, r[col], s=13 if thesis else 32, lw=0,
                           color=TETHERED_COLOURS[r["mouse"]], zorder=5)
        ax.set_xlim(-0.45, 3.5)
        ax.set_ylim(0, high * 1.08)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Env.", "Int.", "Seq.", "Voc."])
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
    curve_legend(fig, thesis, dots=True)
    fig.tight_layout(rect=(0, 0.24 / size[1], 1, 1))
    save_curves(fig, path, thesis)


def fig_cumulative_arms(t, path, thesis=False, smooth=False):
    size = (TEXT_WIDTH_IN, 2.1) if thesis else (12, 3.8)
    fig, axes = plt.subplots(1, 4, figsize=size, sharey=True)
    for ax, (_, day, title) in zip(axes, FAMILIES):
        draw_curves(ax, t[t["day"] == day], "_first_t", thesis, smooth)
        ax.set_ylim(0, 8.4)
        ax.set_yticks(range(0, 9, 2))
        ax.set_title(title)
    axes[0].set_ylabel("Cumulative number of\ndifferent arms visited")
    fig.text(0.5, 0.24 / size[1], "Minutes of silent habituation", ha="center", va="bottom",
             fontsize=7 if thesis else 8)
    curve_legend(fig, thesis, dots=False)
    fig.tight_layout(rect=(0, 0.34 / size[1], 1, 1))
    save_curves(fig, path, thesis)


OVERALL = [("visits_per_min", "Visits per minute\nof the block"),
           ("visits_per_min_in_maze", "Visits per minute\nin the maze")]
GRID_S = np.arange(0, BLOCK_S + 1, 5)


def overall(t):
    """One row per mouse: its mean over the matched days it ran, curves included."""
    rows = []
    for (group, mouse), d in t[t["day"].isin([d for _, d, _ in FAMILIES])].groupby(
            ["group", "mouse"]):
        rows.append({"group": group, "mouse": mouse, "days": len(d),
                     **{c: d[c].mean() for c in ("visits_per_min", "visits_per_min_in_maze",
                                                 "arms_15min")},
                     **{c: np.mean([np.searchsorted(v, GRID_S, side="right") for v in d[c]], axis=0)
                        for c in ("_visit_t", "_first_t")}})
    return pd.DataFrame(rows)


def fig_overall(t, path, thesis=False, smooth=False):
    """Every mouse once, averaged over days: visits and arms adding up, and the two rates.
    With smooth, the totals are drawn once every SMOOTH_S instead of every 5 s."""
    m = overall(t)
    coh = m[m["group"] == "untethered"]
    teth = m[m["group"] == "tethered"].sort_values("mouse")
    keep = np.isin(GRID_S, np.arange(0, BLOCK_S + 1, SMOOTH_S)) if smooth else slice(None)
    x = GRID_S[keep] / 60
    size = (TEXT_WIDTH_IN, 2.35) if thesis else (12, 4.4)
    fig, axes = plt.subplots(1, 4, figsize=size, width_ratios=[1.25, 1.25, 1, 1])
    for ax, col, title in ((axes[0], "_visit_t", "Cumulative\narm visits"),
                           (axes[1], "_first_t", "Cumulative number of\ndifferent arms visited")):
        for y in coh[col]:
            ax.plot(x, y[keep], color=COHORT_COLOUR, alpha=0.5, lw=0.5 if thesis else 0.8)
        ax.plot(x, np.mean(list(coh[col]), axis=0)[keep], color="black",
                lw=0.9 if thesis else 1.4, ls=(0, (4, 2)), zorder=4)
        for _, r in teth.iterrows():
            ax.plot(x, r[col][keep], color=TETHERED_COLOURS[r["mouse"]],
                    lw=1.2 if thesis else 2, zorder=5)
        ax.set_xlim(0, BLOCK_S / 60)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xlabel("Minutes of habituation")
        ax.set_title(title)
    axes[0].set_ylim(0)
    axes[1].set_ylim(0, 8.4)
    axes[1].set_yticks(range(0, 9, 2))
    for ax, (col, title) in zip(axes[2:], OVERALL):
        c = coh[col].to_numpy(float)
        ax.scatter(jitter(c, c.max()), c, s=8 if thesis else 20, color=COHORT_COLOUR,
                   alpha=0.8, lw=0)
        ax.plot([-0.28, 0.28], [c.mean()] * 2, color="black", lw=0.9 if thesis else 1.4,
                ls=(0, (4, 2)), zorder=4)
        for k, (_, r) in enumerate(teth.iterrows()):
            ax.scatter(1 + (k - 0.5) * 0.2, r[col], s=18 if thesis else 40, lw=0,
                       color=TETHERED_COLOURS[r["mouse"]], zorder=5)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, c.max() * 1.08)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Untethered\n(n = {len(c)})", f"Tethered\n(n = {len(teth)})"])
        ax.set_title(title)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    curve_legend(fig, thesis, dots=True)
    fig.tight_layout(rect=(0, 0.22 / size[1], 1, 1))
    save_curves(fig, path, thesis)


# -- text --------------------------------------------------------------

def report_overall(t, say):
    """The averages of fig_overall, and the same with only the mice that ran all four days."""
    m = overall(t)
    teth = m[m["group"] == "tethered"].sort_values("mouse")
    for label, coh in (("all untethered mice", m[m["group"] == "untethered"]),
                       ("untethered mice with all four days (check)",
                        m[(m["group"] == "untethered") & (m["days"] == 4)])):
        say(f"\n== OVERALL AVERAGE, {label}, n = {len(coh)}")
        for col, name in OVERALL + [("arms_15min", "Different arms visited in 15 min")]:
            v = coh[col].to_numpy(float)
            say(f"  {name.replace(chr(10), ' ')}: untethered {v.mean():.2f}, SD {v.std(ddof=1):.2f}, "
                f"range {v.min():.2f} to {v.max():.2f}; " + "; ".join(
                    "{} {:.2f} (z {:+.2f}, percentile {:.0f})".format(
                        r["mouse"].replace("_", "."), r[col], *placement(r[col], v))
                    for _, r in teth.iterrows()))


def report_block(t, say):
    """The whole 15 minutes: rates, coverage and the exit rule check."""
    cols = [("visits_per_min", "Visits per minute of the block"),
            ("visits_per_min_in_maze", "Visits per minute in the maze"),
            ("minutes_in_maze", "Minutes logged in the maze"),
            ("first_detected_s", "Seconds before the mouse is first detected"),
            ("arms_15min", "Different arms visited in 15 min")]
    cols += [(f"visits_per_min_in_maze_exit_{s:g}s",
              f"Check, visits per minute in the maze, {s:g} s exit rule for all")
             for s in CHECK_RULES_S]
    four = t[t["day"].isin([d for _, d, _ in FAMILIES])]
    mean = four.groupby(["group", "mouse"], as_index=False)[[c for c, _ in cols]].mean()
    say("\n== WHOLE HABITUATION, 15 MIN")
    for title, d in ([(title, t[t["day"] == day]) for _, day, title in FAMILIES]
                     + [("Mean over the four matched day types", mean)]):
        coh, teth = d[d["group"] == "untethered"], d[d["group"] == "tethered"]
        say(f"\n{title}: untethered n = {len(coh)}")
        for col, label in cols:
            v = coh[col].to_numpy(float)
            parts = []
            for _, r in teth.sort_values("mouse").iterrows():
                name = f"{r['mouse'].replace('_', '.')} {r[col]:.2f}"
                if v.std() == 0:
                    parts.append(f"{name} (no z, every untethered mouse has {v[0]:g})")
                    continue
                z, pct = placement(r[col], v)
                parts.append(f"{name} (z {z:+.2f}, percentile {pct:.0f})")
            say(f"  {label}: untethered {v.mean():.2f}, SD {v.std(ddof=1):.2f}, "
                f"range {v.min():.2f} to {v.max():.2f}; " + "; ".join(parts))
        if "minutes_to_all_8" in d:
            m = coh["minutes_to_all_8"]
            say(f"  Minutes to reach all 8 arms: untethered {m.notna().sum()} of {len(m)} did, "
                f"median {m.median():.1f}; " + "; ".join(
                    f"{r['mouse'].replace('_', '.')} " + (
                        f"{r['minutes_to_all_8']:.1f}" if np.isfinite(r["minutes_to_all_8"])
                        else "did not") for _, r in teth.sort_values("mouse").iterrows()))


def describe(c, teth, say):
    for col, label in MEASURES:
        v = c[col].to_numpy(float)
        ceiling = f", {int((v == 8).sum())} of {len(v)} at 8" if col == "distinct_arms" else ""
        say(f"  {label.replace(chr(10), ' ')}: untethered mean {v.mean():.2f}, "
            f"SD {v.std(ddof=1):.2f}, median {np.median(v):g}, "
            f"range {v.min():g} to {v.max():g}{ceiling}")
        for _, r in teth.sort_values("mouse").iterrows():
            z, pct = placement(r[col], v)
            say(f"    {r['mouse'].replace('_', '.')}: {r[col]:.2f}, z = {z:+.2f}, "
                f"percentile {pct:.0f}")


def report(t, skipped, say):
    coh = t[t["group"] == "untethered"]
    say(f"Sessions used: {len(coh)} untethered ({coh['mouse'].nunique()} mice), "
        f"{(t['group'] == 'tethered').sum()} tethered (2 mice)")
    say(f"First {WINDOW_S / 60:g} min of the habituation; start-up rows left out: "
        f"median {int(t['startup_rows'].median())} per session")
    say("Untethered sessions per day: "
        + ", ".join(f"{d} {n}" for d, n in coh.groupby("day").size().items()))
    used = set(t["mouse"])
    never = sorted({m for m, _ in skipped} - used)
    if never:
        say(f"{len(never)} cohort mice have no timed habituation on any day "
            f"(no detailed visit log): {', '.join(never)}")
    partial = [(m, d) for m, d in skipped if m in used]
    if partial:
        say("No usable habituation log on these days: "
            + ", ".join(f"{m} {d}" for m, d in partial))
    say("\nExit rule of each tethered log, the 5th percentile of its visit lengths that shows it, "
        "and entries raw -> under the 15 frame rule:")
    for _, r in t[t["group"] == "tethered"].sort_values(["mouse", "date"]).iterrows():
        say(f"  {r['mouse'].replace('_', '.')} {r['day']} ({r['date']}): {r['exit_frames']} frames "
            f"(shortest visits {r['shortest_visits_frames']:.1f} frames); first 5 min "
            f"{r['entries_raw']} -> {r['entries']}, 15 min "
            f"{r['visits_15min_raw']} -> {r['visits_15min']}")
    say(f"  untethered logs: {sorted(coh['exit_frames'].unique())} frames, shortest visits "
        f"{coh['shortest_visits_frames'].min():.1f} to "
        f"{coh['shortest_visits_frames'].max():.1f} frames")
    say("\n== BY STIMULUS FAMILY")
    for title, c, teth in panels(t, True):
        say(f"\n{title}: untethered n = {len(c)}")
        describe(c, teth, say)
    say("\n== MEAN OVER ALL DAYS (each mouse's own days)")
    for _, c, teth in panels(t, False):
        say(f"untethered n = {len(c)}")
        describe(c, teth, say)
    # the same mean over only the four day types both groups ran
    four = t[t["day"].isin([d for _, d, _ in FAMILIES])]
    say("\n== MEAN OVER THE FOUR MATCHED DAY TYPES ONLY (check)")
    for _, c, teth in panels(four, False):
        say(f"untethered n = {len(c)}")
        describe(c, teth, say)


def cumulative_figures(t, folder, thesis):
    """The three figures with running totals, as steps and again with smoother lines."""
    for smooth, suffix in ((False, ""), (True, "_smoother_lines")):
        fig_cumulative_visits(t, os.path.join(folder, "fig_activity_cumulative_visits" + suffix),
                              thesis, smooth)
        fig_cumulative_arms(t, os.path.join(folder, "fig_activity_cumulative_arms" + suffix),
                            thesis, smooth)
        fig_overall(t, os.path.join(folder, "fig_activity_overall" + suffix), thesis, smooth)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data_dir", nargs="?", default="D:/AuditoryExperiments/8_arms_w_voc")
    parser.add_argument("--photometry", metavar="DIR")
    parser.add_argument("--paper-figures", metavar="DIR")
    args = parser.parse_args()
    photometry = args.photometry or os.path.join(os.path.dirname(
        os.path.normpath(args.data_dir)), "dopamine recordings")
    out = os.path.join(args.data_dir, "BATCH_ANALYSIS", "tethered_activity")
    os.makedirs(out, exist_ok=True)

    t, skipped = collect(args.data_dir, photometry)
    t.drop(columns=["start", "_visit_t", "_first_t"]).to_csv(
        os.path.join(out, "sessions.csv"), index=False)
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    report(t, skipped, say)
    report_block(t, say)
    report_overall(t, say)
    with open(os.path.join(out, "stats.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    figures = [("fig_activity_by_day_both", True, MEASURES),
               ("fig_activity_by_day_entries", True, MEASURES[1:]),
               ("fig_activity_mean_both", False, MEASURES),
               ("fig_activity_mean_entries", False, MEASURES[1:])]
    with plt.rc_context({"font.size": 8, "axes.titlesize": 10}):
        for name, by_day, measures in figures:
            draw(t, os.path.join(out, name), by_day, measures)
        cumulative_figures(t, out, thesis=False)
    if args.paper_figures:
        os.makedirs(args.paper_figures, exist_ok=True)
        with plt.rc_context({"font.family": "serif", "font.size": 7, "axes.titlesize": 7,
                             "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                             "pdf.fonttype": 42}):
            for name, by_day, measures in figures:
                draw(t, os.path.join(args.paper_figures, name), by_day, measures, thesis=True)
            cumulative_figures(t, args.paper_figures, thesis=True)
    print(f"\nAll outputs saved to:\n  {out}")


if __name__ == "__main__":
    main()
