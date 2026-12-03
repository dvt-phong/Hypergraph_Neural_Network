#!/usr/bin/env python3
"""Progress of the deep-baseline rerun (scripts/run_baselines_rerun.sh), checkpoint = best validation AUC.

    python3 scripts/baselines_progress.py                 # the last outputs/logs/rerun_*
    python3 scripts/baselines_progress.py --watch 60      # refresh every 60 s (Ctrl-C leaves)
    python3 scripts/baselines_progress.py --run cfin --epochs   # one run, every epoch of the current seed
    python3 scripts/baselines_progress.py --dir outputs/logs/rerun_03-12-2026_18-40

For every run: state, the seed being trained, its epoch and the validation AUC of every epoch so far
(best marked *), then one line per finished seed from results.csv (best epoch, val AUC and test AUC of
that checkpoint) and the mean ± std of the test AUC. Standard library only (any python3 >= 3.6).
"""
import argparse
import csv
import glob
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name, label, output folder, epochs trained (the authors'), same order as run_baselines_rerun.sh
RUNS = [
    ("cfin", "CFIN     XuetangX X59", "outputs/baselines/CFIN", 27),
    ("cfin_oulad", "CFIN     OULAD X55", "outputs/oulad/baselines/CFIN", 27),
    ("cfin_orig", "CFIN     XuetangX orig", "outputs/baselines/CFIN_orig", 27),
    ("catfhn", "CA-TFHN  XuetangX X59", "outputs/baselines/CA-TFHN", 15),
    ("catfhn_oulad", "CA-TFHN  OULAD X55", "outputs/oulad/baselines/CA-TFHN", 103),
    ("catfhn_orig", "CA-TFHN  XuetangX orig", "outputs/baselines/CA-TFHN_orig", 15),
    ("mstgcn", "MST-GCN  XuetangX X59", "outputs/baselines/MST-GCN", 8),
    ("mstgcn_oulad", "MST-GCN  OULAD X55", "outputs/oulad/baselines/MST-GCN", 8),
    ("mstgcn_orig", "MST-GCN  XuetangX orig", "outputs/baselines/MST-GCN_orig", 8),
]

RE_TEST = re.compile(r"\btest: auc=([0-9.]+)")
RE_BEST = re.compile(r"best epoch (\d+) \(valid-(?:result|auc)[ =]([0-9.]+)\)")
RE_EPOCH = re.compile(r"valid-(?:result|auc)[ =]([0-9.]+)")          # CFIN valid-result=, CA-TFHN valid-auc=, MST-GCN valid-auc
RE_DEAD = re.compile(r"dead model")
RE_PCT = re.compile(r"(\d{1,3})%\|")                                  # tqdm bar of the epoch in progress
RE_ERROR = re.compile(r"Traceback|Error|error:|Killed|CUDA out of memory")

COLOR = sys.stdout.isatty()


def paint(text, code):
    return "\033[%sm%s\033[0m" % (code, text) if COLOR else text


def latest_dir():
    dirs = [d for d in glob.glob(os.path.join(ROOT, "outputs", "logs", "rerun_*")) if os.path.isdir(d)]
    return max(dirs, key=os.path.getmtime) if dirs else None


def pid_alive(path):
    try:
        pid = int(open(path).read().strip())
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def read_status(run_dir):
    codes, all_done = {}, False
    path = os.path.join(run_dir, "status.txt")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"(\S+) exit=(\d+)", line)
            if m:
                codes[m.group(1)] = int(m.group(2))
            if "ALL DONE" in line:
                all_done = True
    return codes, all_done


def read_results(out_dir):
    path = os.path.join(ROOT, out_dir, "results.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [row for row in csv.DictReader(handle) if row.get("seed")]


def parse_log(path):
    """Epochs of the seed in progress (val AUC list), restarts, tqdm %, last error line."""
    state = {"epochs": [], "best": None, "restarts": 0, "pct": None, "error": None, "seeds_logged": 0}
    if not os.path.exists(path):
        return state
    text = open(path, encoding="utf-8", errors="replace").read()
    for line in re.split(r"[\r\n]+", text):
        if RE_TEST.search(line):                       # a seed finished: next epochs belong to the next seed
            state.update(epochs=[], best=None, restarts=0, pct=None, error=None)
            state["seeds_logged"] += 1
            continue
        m = RE_BEST.search(line)
        if m:
            state["best"] = (int(m.group(1)), float(m.group(2)))
            continue
        if RE_DEAD.search(line):                       # CA-TFHN re-initialises a dead model: epochs restart
            state["restarts"] += 1
            state["epochs"] = []
            continue
        m = RE_EPOCH.search(line)
        if m:
            state["epochs"].append(float(m.group(1)))
            state["pct"] = None
            continue
        m = RE_PCT.search(line)
        if m:
            state["pct"] = int(m.group(1))
        if RE_ERROR.search(line) and "dead" not in line:
            state["error"] = line.strip()[:160]
    return state


def ago(seconds):
    if seconds < 90:
        return "%d s" % seconds
    if seconds < 5400:
        return "%d min" % (seconds // 60)
    return "%.1f h" % (seconds / 3600)


def fmt_mean(values):
    if not values:
        return ""
    if len(values) == 1:
        return "%.4f" % values[0]
    return "%.4f ± %.4f" % (statistics.mean(values), statistics.stdev(values))


def gpu_lines():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    lines = []
    for row in out.strip().splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 4:
            lines.append("GPU %s: %s%% busy, %s / %s MiB" % tuple(parts))
    return lines


def report(run_dir, seeds, only, show_epochs):
    codes, all_done = read_status(run_dir)
    driver = pid_alive(os.path.join(run_dir, "driver.pid"))
    now = time.time()
    print(paint("Baseline rerun %s" % os.path.relpath(run_dir, ROOT), "1"),
          "| driver", paint("running", "32") if driver else ("finished" if all_done else paint("not running", "33")),
          "| %s" % time.strftime("%H:%M:%S"))
    print("Checkpoint scored = epoch of the best validation AUC (best_epoch); * marks it below.")
    for line in gpu_lines():
        print("  " + line)
    total_done, total = 0, 0
    for name, label, out_dir, n_epochs in RUNS:
        if only and name not in only:
            continue
        log = os.path.join(run_dir, name + ".log")
        rows = read_results(out_dir)
        state = parse_log(log)
        done = len(rows)
        total_done += min(done, seeds)
        total += seeds
        code = codes.get(name)
        if done >= seeds:
            tag = paint("DONE", "32")
        elif code is not None and code != 0:
            tag = paint("FAILED (exit %d)" % code, "31")
        elif code == 0:
            tag = paint("ENDED %d/%d seeds" % (done, seeds), "33")
        elif driver and os.path.exists(log):
            tag = paint("RUNNING", "36")
        elif os.path.exists(log):
            tag = paint("STOPPED", "31")
        else:
            tag = "not started"
        age = " | log updated %s ago" % ago(now - os.path.getmtime(log)) if os.path.exists(log) else ""
        print("\n%s  [%s]  %d/%d seeds%s" % (paint("%-24s" % label, "1"), tag, done, seeds, age))

        if done < seeds and code is None and os.path.exists(log):
            epochs = state["epochs"]
            line = "   now: seed %d/%d, epoch %d/%d" % (done + 1, seeds, min(len(epochs) + 1, n_epochs), n_epochs)
            if state["best"]:
                line = "   now: seed %d/%d, %d epochs trained, scoring the best epoch" % (done + 1, seeds, len(epochs))
            if state["pct"] is not None and not state["best"]:
                line += " (%d%% of the epoch)" % state["pct"]
            if state["restarts"]:
                line += ", %d restart(s) after a dead model" % state["restarts"]
            print(line)
            if epochs:
                best_i = max(range(len(epochs)), key=lambda i: epochs[i])
                print("   val AUC so far: last %.4f, best %.4f at epoch %d" % (epochs[-1], epochs[best_i], best_i + 1))
                shown = range(len(epochs)) if show_epochs else range(max(0, len(epochs) - 10), len(epochs))
                cells = ["%d:%.4f%s" % (i + 1, epochs[i], "*" if i == best_i else "") for i in shown]
                prefix = "   epochs " if show_epochs or len(epochs) <= 10 else "   last 10 "
                for start in range(0, len(cells), 8):
                    print((prefix if start == 0 else " " * len(prefix)) + "  ".join(cells[start:start + 8]))
        if state["error"] and done < seeds and not driver:
            print(paint("   last error line: " + state["error"], "31"))
        for row in rows:
            print("   seed %-6s best epoch %3s/%-3s  val AUC %s  test AUC %s%s" % (
                row["seed"], row.get("best_epoch", "?"), row.get("epochs_run", "?"),
                row.get("val_auc", "")[:6], row.get("test_auc", "")[:6],
                "  (%s restart)" % row["restarts"] if row.get("restarts") not in (None, "", "0") else ""))
        test = [float(r["test_auc"]) for r in rows if r.get("test_auc")]
        if test:
            print("   test AUC mean %s over %d seed(s)" % (fmt_mean(test), len(test)))
    print("\n" + paint("Total: %d/%d seeds finished" % (total_done, total), "1"))
    if all_done:
        print("ALL DONE. Summaries: %s, %s" % (os.path.join(os.path.relpath(run_dir, ROOT), "summary_xuetangx.log"),
                                               os.path.join(os.path.relpath(run_dir, ROOT), "summary_oulad.log")))
    elif not driver and total_done < total:
        print("The driver is not running and seeds are missing: see the FAILED / STOPPED runs and their .log.")
    return all_done or (not driver and total_done >= total)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", help="outputs/logs/rerun_<stamp> (default: the most recent)")
    parser.add_argument("--watch", type=int, default=0, help="refresh every N seconds")
    parser.add_argument("--run", nargs="*", default=[], help="only these runs (cfin cfin_oulad ... mstgcn_orig)")
    parser.add_argument("--epochs", action="store_true", help="every epoch of the seed in progress, not the last 10")
    parser.add_argument("--seeds", type=int, default=len(os.environ.get("SEEDS", "1 11 111 1111 11111").split()))
    args = parser.parse_args()
    run_dir = os.path.abspath(args.dir) if args.dir else latest_dir()
    if not run_dir or not os.path.isdir(run_dir):
        sys.exit("No outputs/logs/rerun_* yet: start the runs with  bash scripts/baselines.sh run")
    if not args.watch:
        report(run_dir, args.seeds, args.run, args.epochs)
        return
    try:
        while True:
            if sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            finished = report(run_dir, args.seeds, args.run, args.epochs)
            if finished:
                break
            print("\nRefresh every %d s, Ctrl-C to leave (the runs go on)." % args.watch)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
