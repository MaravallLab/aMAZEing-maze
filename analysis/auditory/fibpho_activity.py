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

The photometry sessions (2 to 5 December 2025) ran an earlier version of
the maze software. On 16 December, before the first cohort session that
has a detailed visit log, commit 13f26f8 raised the frames an arm must
stay empty before the mouse counts as having left it from 2 to 15. Under
the old rule a flicker of the tracking, which a patch cord makes more
likely, splits one visit into several entries. Logs written before that
date are therefore put under the new rule: two entries into the same arm
count as one when the gap between them is shorter than the 13 frames the
new rule adds (MERGE_GAP_S, at the camera's 30 frames a second). Each arm
is judged on its own, as the software does. The count without this step
is kept as entries_raw. Distinct arms cannot change with it.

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
    each as .png and .pdf; with --paper-figures DIR the four figures are
    also written to DIR in the thesis style (text width 426.79 pt)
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
# exit debounce raised from 2 to 15 frames on this date (commit 13f26f8)
EXIT_RULE_CHANGE = "2025-12-16"
MERGE_GAP_S = (15 - 2) / 30.0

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
    in_window = hab[(rel >= STARTUP_S) & (rel < WINDOW_S)]
    arms = in_window[in_window["ROI_visited"].isin(ROIS)]
    date = re.search(r"time_(\d{4}-\d{2}-\d{2})", folder).group(1)
    old_rule = date < EXIT_RULE_CHANGE
    return {"start": t0, "date": date, "old_exit_rule": old_rule,
            "distinct_arms": int(arms["ROI_visited"].nunique()),
            "entries": merged_entries(arms) if old_rule else int(len(arms)),
            "entries_raw": int(len(arms)),
            "startup_rows": int((rel < STARTUP_S).sum()),
            "log": os.path.relpath(dv_path, os.path.dirname(os.path.dirname(folder)))}


def merged_entries(arms):
    """Entries under the 15 frame exit rule: re-entries into one arm within MERGE_GAP_S are one."""
    n = 0
    for _, g in arms.groupby("ROI_visited"):
        on = g["sound_on_time"].to_numpy(float)
        order = np.argsort(on)
        on, off = on[order], (on + g["time_spent_seconds"].to_numpy(float))[order]
        n += 1 + int((on[1:] - np.maximum.accumulate(off)[:-1] >= MERGE_GAP_S).sum())
    return n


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


# -- text --------------------------------------------------------------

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
    old = t[t["old_exit_rule"]]
    say(f"\n{len(old)} sessions logged under the 2 frame exit rule "
        f"({', '.join(sorted(old['group'].unique()))}); re-entries into one arm within "
        f"{MERGE_GAP_S:.3f} s merged. Entries, raw -> merged:")
    for _, r in old.sort_values(["mouse", "date"]).iterrows():
        say(f"  {r['mouse'].replace('_', '.')} {r['day']}: {r['entries_raw']} -> {r['entries']}")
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
    t.drop(columns="start").to_csv(os.path.join(out, "sessions.csv"), index=False)
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    report(t, skipped, say)
    with open(os.path.join(out, "stats.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    figures = [("fig_activity_by_day_both", True, MEASURES),
               ("fig_activity_by_day_entries", True, MEASURES[1:]),
               ("fig_activity_mean_both", False, MEASURES),
               ("fig_activity_mean_entries", False, MEASURES[1:])]
    with plt.rc_context({"font.size": 8, "axes.titlesize": 10}):
        for name, by_day, measures in figures:
            draw(t, os.path.join(out, name), by_day, measures)
    if args.paper_figures:
        os.makedirs(args.paper_figures, exist_ok=True)
        with plt.rc_context({"font.family": "serif", "font.size": 7, "axes.titlesize": 7,
                             "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                             "pdf.fonttype": 42}):
            for name, by_day, measures in figures:
                draw(t, os.path.join(args.paper_figures, name), by_day, measures, thesis=True)
    print(f"\nAll outputs saved to:\n  {out}")


if __name__ == "__main__":
    main()
