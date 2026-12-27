"""Encodes every configuration of streams.txt with two builds and compares the streams and the reconstructions.

compare_streams.py BASE_APP PR_APP
"""
import concurrent.futures
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS = {"a": (320, 180, 40, 8, 0), "b": (640, 360, 40, 8, 0), "c": (1280, 720, 9, 8, 0), "t": (320, 180, 40, 10, 0),
         "s": (640, 360, 40, 8, 1)}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def encode(app, name, clip, frames, options, folder):
    stream, recon = f"{folder}/{name}.ivf", f"{folder}/{name}.yuv"
    command = [app, "-i", clip, "-n", frames, "-b", stream, "-o", recon, "--progress", "0", *options]
    run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if run.returncode or not os.path.getsize(stream):
        return f"failed ({run.returncode}): {run.stdout[-1500:]}", 0
    result = digest(stream), digest(recon)
    size = os.path.getsize(stream)
    os.remove(recon)
    return result, size


def main():
    base, pr = map(os.path.abspath, sys.argv[1:3])
    work = tempfile.mkdtemp()
    subprocess.run([os.environ.get("CC", "cc"), "-O2", f"{HERE}/clip.c", "-o", f"{work}/clip", "-lm"], check=True)
    for name, size in CLIPS.items():
        subprocess.run([f"{work}/clip", f"{work}/{name}.y4m", *map(str, size)], check=True)
    os.makedirs(f"{work}/base")
    os.makedirs(f"{work}/pr")
    with open(f"{HERE}/streams.txt") as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]

    def both(row):
        name, clip, frames, *options = row
        return [encode(app, name, f"{work}/{clip}.y4m", frames, options, f"{work}/{folder}")
                for app, folder in ((base, "base"), (pr, "pr"))]

    lines, bad = [], 0
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for row, ((a, size_a), (b, size_b)) in zip(rows, pool.map(both, rows)):
            state = "same"
            if isinstance(a, str) or isinstance(b, str):
                state = "ENCODER FAILED"
                print(row[0], "base:", a, "PR:", b)
            elif a != b:
                state = "DIFFERENT"
            bad += state != "same"
            lines.append(f"| {row[0]} | `{' '.join(row[3:])}` | {size_a} | {size_b} | {state} |")
    text = "\n".join([f"**Streams against master: {len(rows) - bad} of {len(rows)} identical**", "",
                      "| | Options | Bytes, master | Bytes, PR | |", "| --- | --- | --- | --- | --- |", *lines])
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    sys.exit(1 if bad or not rows else 0)


main()
