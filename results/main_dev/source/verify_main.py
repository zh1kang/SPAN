import json, hashlib, os, math, glob, subprocess
from datetime import datetime
R = "runs/main"
L = {e["name"]: e for e in json.load(open(f"{R}/ledger.json"))}
arms = ["ntp", "tst", "random_exact", "span_entropy", "span_shuffled"]
ids = ",".join(e["job_id"] for e in L.values())
sa = subprocess.run(["sacct", "-j", ids, "-X", "-n", "-P", "--format=JobID,State,ExitCode,ElapsedRaw,Start"], capture_output=True, text=True).stdout
S = {l.split("|")[0]: l.split("|") for l in sa.split()}
out = {}
for a in arms:
    for s in (0, 1, 2):
        n = f"{a}-s{s}"; d = f"{R}/{n}"
        m = json.load(open(f"{d}/run_manifest.json")); c = m["counters"]; ck = m["checkpoint"]
        h = hashlib.sha256()
        with open(f"{d}/{ck['file']}", "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
        rows = [json.loads(l) for l in open(f"{d}/metrics.jsonl")]
        tr = [r for r in rows if r.get("kind") == "train"]; ev = [r for r in rows if r.get("kind") == "eval"]
        bad = sum(1 for r in tr if not (math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"])))
        sw = next((r["step"] for i, r in enumerate(tr) if i and r["phase"] != tr[i-1]["phase"]), None)
        post = [r for r in tr if r["step"] > 500]
        gmax = max(post, key=lambda r: r["grad_norm"])
        spikes = 0; w = []
        for r in tr:
            if r["phase"] != "singleton": w = []; continue
            if len(w) == 100 and r["loss"] > 1.2 * sum(w) / 100: spikes += 1
            w = (w + [r["loss"]])[-100:]
        steps = [r["step"] for r in tr]
        j = S[L[n]["job_id"]]
        t0 = datetime.fromisoformat(m["timestamps"]["started"]); t1 = datetime.fromisoformat(m["timestamps"]["finished"])
        tc = m["resolved_config"]["training"]
        du = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
        out[n] = dict(
            status=m["status"], slurm=j[1], exit=j[2], job_s=int(j[3]), step_s=c["wall_time_s"], py_s=(t1 - t0).total_seconds(),
            hash_ok=L[n]["config_hash"] == m["config_hash"], seed=m["seed"], lr=tc["peak_lr"], ref=tc["reference_source_tokens"],
            ck_step=ck["step"], ck_ok=h.hexdigest() == ck["sha256"], opt=c["optimizer_steps"], g=c["grouped_optimizer_steps"], sg=c["singleton_optimizer_steps"],
            src=c["source_tokens"], uniq=c["unique_source_tokens"], pad=c["padding_positions"], blocks=c["blocks"], flops=c["compute_flops"],
            steps_contig=steps == list(range(1, len(steps) + 1)) and steps[-1] == c["optimizer_steps"],
            nonfinite=bad, switch=sw, gmax_after500=(round(gmax["grad_norm"], 3), gmax["step"]), spikes=spikes,
            evals=[(round(r["compute_fraction"], 5), r["step"], r["filtered"]["nll"], r["unfiltered"]["nll"], r["unfiltered"]["bits_per_byte"]) for r in ev],
            final_cf=m["evals"]["periodic"]["compute_fraction"], splits=list(m["evals"]["splits"]), bytes=du, jobs=len(m["jobs"]), input_s=c["input_time_s"],
            mem=c["peak_memory_allocated"])
print(json.dumps(out))
