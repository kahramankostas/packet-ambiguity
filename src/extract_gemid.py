#!/usr/bin/env python3
"""GeMID features for exactly the packets of an existing IoTDevID feature file.

    python src/extract_gemid.py --base data/aalto.csv.gz --pcaps DIR --devices devices/aalto.csv --out data/gemid/aalto.csv.gz [--window-min 15]

For every session the traffic to and from the device is written to a small pcap file, from the start of the session
to its last used packet. tshark reads this file, so stateful fields start at the beginning of the session."""
import argparse, csv, gzip, io, os, struct, subprocess, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import extract
G = ["dstport","dstport_class","http.chat","http.notification","http.request.method","ip.flags.df","ip.len","ip.proto","ip.ttl","srcport","srcport_class","tcp.ack","tcp.analysis.ack_rtt","tcp.analysis.bytes_in_flight","tcp.analysis.initial_rtt","tcp.analysis.push_bytes_sent","tcp.completeness","tcp.dstport","tcp.flags","tcp.flags.push","tcp.flags.str","tcp.flags.syn","tcp.hdr_len","tcp.len","tcp.nxtseq","tcp.srcport","tcp.stream","tcp.time_delta","tcp.time_relative","tcp.window_size","tcp.window_size_scalefactor","tcp.window_size_value","tls.record.length","udp.checksum.status","udp.dstport","udp.srcport","udp.time_delta","udp.time_relative"]
RAW = [c for c in G if c not in ("dstport","dstport_class","srcport","srcport_class")] + ["ipv6.hopopts.nxt"]
METHOD = {'DELETE':1,'GET':2,'M-SEARCH':3,'NOTIFY':4,'POST':5,'PUT':6,'SUBSCRIBE':7,'UNSUBSCRIBE':8,'HEAD':9}
FLAGS = {'·······AP··F':1,'·······AP···':2,'·······A·R··':3,'·······A··S·':4,'·······A···F':5,'·······A····':6,'·········R··':7,'··········S·':8,'····CE····S·':9,'····C··AP···':10,'···········F':11}
META = ["dataset","lab","session","group","unit_id","label","ts","pos","IP_proto","proto","Ether_type","dport_class","pck_size"]
TS = os.environ.get("TSHARK", "tshark")

def tshark(frames):
    """frames: [(ts, frame, wanted position or None)] -> table with one row per wanted packet"""
    with tempfile.NamedTemporaryFile(suffix=".pcap", delete=False) as f:
        f.write(struct.pack("<IHHiIII", 0xa1b2c3d4, 2, 4, 0, 0, 262144, 1))
        for ts, fr, _ in frames:
            s = int(ts); f.write(struct.pack("<IIII", s, min(999999, int(round((ts - s) * 1e6))), len(fr), len(fr))); f.write(fr)
    cmd = [TS, "-n", "-r", f.name, "-T", "fields", "-E", "separator=|", "-E", "occurrence=f", "-e", "frame.number"] + sum((["-e", c] for c in RAW), [])
    o = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8"); os.unlink(f.name)
    rows = [l.split("|") for l in o.stdout.splitlines()]
    pos = {i + 1: p for i, (_, _, p) in enumerate(frames) if p is not None}
    return [[pos[int(r[0])]] + r[1:] for r in rows if len(r) == len(RAW) + 1 and int(r[0]) in pos]

def clean(d):
    v = lambda c: pd.to_numeric(d[c].replace({"": np.nan, "True": "1", "False": "0"}), errors="coerce")
    o = pd.DataFrame(index=d.index)
    for c in RAW:
        if c == "http.request.method": o[c] = d[c].map(lambda x: METHOD.get(x, np.nan if x == "" else 0))
        elif c == "tcp.flags.str": o[c] = d[c].map(lambda x: FLAGS.get(x, np.nan if x == "" else 0))
        elif c == "tcp.flags": o[c] = d[c].map(lambda x: int(x, 16) if x else np.nan)
        elif c in ("http.chat", "http.notification"): o[c] = (d[c] != "").map({True: 1.0, False: np.nan})
        else: o[c] = v(c)
    o["dstport"], o["srcport"] = o["udp.dstport"].combine_first(o["tcp.dstport"]), o["udp.srcport"].combine_first(o["tcp.srcport"])
    for s in ("dstport", "srcport"): o[s + "_class"] = o[s].map(lambda p: 0 if np.isnan(p) else extract.port_class(int(p)))
    o["ip.len"] = o["ip.len"].combine_first(o["ipv6.hopopts.nxt"])
    return o[G].fillna(-9999)

def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--base", "--pcaps", "--devices", "--out")]; ap.add_argument("--window-min", type=float, default=0); a = ap.parse_args()
    b = pd.read_csv(a.base, usecols=META, low_memory=False); W = a.window_min * 60; root = Path(a.pcaps)
    last = b.groupby("session").pos.max().to_dict(); by = defaultdict(set)
    for s in last: by[s.split("|")[0]].add(s)
    macs = defaultdict(list)
    for r in csv.DictReader(open(a.devices, newline="", encoding="utf-8-sig")): macs[bytes.fromhex(r["mac"].strip().replace(":", "").replace("-", ""))].append(r)
    out = []; T = time.time(); pool = ThreadPoolExecutor(4); jobs = []
    for k, rel in enumerate(sorted(by)):
        look = {}; ses = {}; t0 = None
        def unit(m):
            if m not in look: look[m] = next((x["unit_id"] for x in macs.get(m, []) if not x.get("path_contains") or x["path_contains"] in "/" + rel), None)
            return look[m]
        try:
            for ts, fr in extract.packets(root / rel):
                if len(fr) < 14: continue
                if t0 is None: t0 = ts
                for m, sent in ((fr[6:12], True), (fr[:6], False)):
                    u = unit(m)
                    if u is None: continue
                    n = f"{rel}|{u}" + (f"|{int((ts - t0) // W)}" if W else "")
                    if n not in by[rel]: continue
                    e = ses.setdefault(n, [0, []])
                    if e[0] > last[n]: continue
                    e[1].append((ts, fr, e[0] if sent else None)); e[0] += sent
        except (ValueError, struct.error, IndexError) as x: print("read error", rel, x)
        for n, e in ses.items(): jobs.append((n, pool.submit(tshark, e[1])))
        ses = None
        if len(jobs) > 60 or k == len(by) - 1:
            for n, j in jobs: out += [[n] + r for r in j.result()]
            jobs = []
        if k % max(1, len(by) // 12) == 0: print(k + 1, "/", len(by), len(out), f"{time.time() - T:.0f}s", flush=True)
    d = pd.DataFrame(out, columns=["session", "pos"] + RAW); f = clean(d); f.insert(0, "pos", d.pos.values); f.insert(0, "session", d.session.values)
    r = b.merge(f, on=["session", "pos"], how="left", validate="one_to_one"); miss = r["ip.ttl"].isna().sum(); r[G] = r[G].fillna(-9999)
    v4 = r[(r.Ether_type == 2048) & (r["ip.len"] > 0)]; print("packets", len(r), "without tshark row", miss, "| ip.len equals pck_size:", round((v4["ip.len"] == v4.pck_size).mean(), 5), "of", len(v4), flush=True)
    r.to_csv(a.out, index=False, compression={"method": "gzip", "compresslevel": 4})

if __name__ == "__main__": main()
