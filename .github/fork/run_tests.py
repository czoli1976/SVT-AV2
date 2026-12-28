"""Runs a GoogleTest binary in parallel groups. A test that aborts is recorded and the rest of its group goes on.

run_tests.py BINARY KNOWN_FAILURES. Fails if a test fails that KNOWN_FAILURES (one regular expression per line) does not
list. SHARD=2/6 in the environment runs the second of six equal parts of the tests.
"""
import collections
import concurrent.futures
import os
import re
import subprocess
import sys

GROUP = 40
GROUP_TIMEOUT = 3000  # seconds


def list_tests(binary):
    tests, suite = [], ""
    output = subprocess.run([binary, "--gtest_list_tests"], capture_output=True, text=True, check=True).stdout
    for line in output.splitlines():
        line = line.split("  #")[0].rstrip()
        if re.match(r"^[\w/]+\.$", line):
            suite = line
        elif line.startswith("  ") and suite:
            tests.append(suite + line.strip())
    return [t for t in tests if not re.search(r"(^|/|\.)DISABLED_", t)]


def run_group(binary, tests):
    results, logs = {}, {}
    while tests:
        command = [binary, "--gtest_filter=" + ":".join(tests)]
        try:
            run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=GROUP_TIMEOUT)
            output, code = run.stdout, run.returncode
        except subprocess.TimeoutExpired as e:
            output, code = e.stdout or b"", "timeout"
        text = output.decode(errors="replace")
        done = {}
        for state, name in re.findall(r"\[ +(OK|SKIPPED|FAILED) +\] ([^\s,]+)[^\n]*ms\)", text):
            done[name] = {"OK": "passed", "SKIPPED": "skipped", "FAILED": "failed"}[state]
        started = [t for t in re.findall(r"\[ RUN +\] (\S+)", text) if t in tests and t not in done]
        if code != 0 and started:
            done[started[-1]] = "timed out" if code == "timeout" else "aborted"
        done = {t: s for t, s in done.items() if t in tests}
        if not done:  # nothing ran
            done = {t: "did not run" for t in tests}
        for t, s in done.items():
            if s not in ("passed", "skipped"):
                logs[t] = text[-3000:]
        results.update(done)
        tests = [t for t in tests if t not in done]
    return results, logs


def main():
    binary, known_file = os.path.abspath(sys.argv[1]), sys.argv[2]
    with open(known_file) as f:
        known = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    shard, shards = map(int, os.environ.get("SHARD", "1/1").split("/"))
    if not 1 <= shard <= shards:
        sys.exit(f"SHARD={shard}/{shards}: no such part")
    tests = list_tests(binary)[shard - 1 :: shards]
    # Neighbours are often parameters of one slow test: spread them
    count = (len(tests) + GROUP - 1) // GROUP
    groups = [tests[i::count] for i in range(count)]
    results, logs = {}, {}
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        for done, log in pool.map(lambda g: run_group(binary, g), groups):
            results.update(done)
            logs.update(log)
            print(f"{len(results)}/{len(tests)}", flush=True)
    counts = collections.Counter(results.values())
    bad = sorted(t for t, s in results.items() if s not in ("passed", "skipped"))
    new = [t for t in bad if not any(re.fullmatch(k, t) for k in known)]
    lines = [f"**{os.path.basename(binary)}**: {len(tests)} tests, " + ", ".join(f"{n} {s}" for s, n in counts.items())]
    lines += [f"- known: {t} ({results[t]})" for t in bad if t not in new]
    lines += [f"- **NEW: {t} ({results[t]})**" for t in new]
    for t in new[:5]:
        print(f"::group::{t}\n{logs.get(t, '')}\n::endgroup::")
    print("\n".join(lines))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("\n".join(lines) + "\n\n")
    sys.exit(1 if new or len(results) != len(tests) or not tests else 0)


main()
