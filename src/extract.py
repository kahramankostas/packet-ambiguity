#!/usr/bin/env python3
"""Extract the 30 IoTDevID packet features from pcap/pcapng files.

    python src/extract.py --dataset aalto --pcaps PATH --devices devices/aalto.csv --out data/aalto.csv.gz

--devices   CSV with the columns mac,label,unit_id,lab,path_contains
    label          device model (two units of the same model share one label)
    unit_id        physical unit, e.g. WeMoSwitch#1
    lab            network or lab, e.g. aalto, us, uk
    path_contains  if set, the row applies only to pcap files whose path contains this text
A session is one pcap file and one unit. With --window-min it is also split into fixed time windows.
--per-unit-file K keeps K windows per unit and pcap file. The choice is random with a fixed seed
and never looks at packet content. --max-packets limits the packets written per session.
--filelist reads only the listed files. --discover finds device MAC addresses in archives laid out
as .../<lab>/<device>/<activity>/x.pcap (Mon(IoT)r) and writes the --devices file.
The "group" column is the cross-validation group: lab and day for windowed data, session otherwise.
Needs only the Python standard library. Reads Ethernet captures (linktype 1)."""
import argparse, csv, gzip, math, struct, sys, time, zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

F = ["pck_size","Ether_type","LLC_ctrl","EAPOL_version","EAPOL_type","IP_ihl","IP_tos","IP_len","IP_flags","IP_DF","IP_ttl","IP_options","ICMP_code","TCP_dataofs","TCP_FIN","TCP_ACK","TCP_window","UDP_len","DHCP_options","BOOTP_hlen","BOOTP_flags","BOOTP_sname","BOOTP_file","BOOTP_options","DNS_qr","DNS_rd","DNS_qdcount","dport_class","payload_bytes","entropy"]
META = ["dataset","lab","session","group","unit_id","label","ts","pos","IP_proto","sport","dport","proto"]
PORTS = [0,53,67,68,80,123,443,1900,5353,49153]

def port_class(p):
    if p in PORTS: return PORTS.index(p) + 1
    return 11 if p <= 1023 else 12 if p <= 49151 else 13

def entropy(b):
    n = len(b)
    if not n: return 0.0
    return -sum(c / n * math.log(c / n, 2) for c in Counter(b).values()) + 0.0

def packets(path):
    """Yield (timestamp, frame) from a pcap or pcapng file."""
    with open(path, "rb", buffering=1 << 20) as f:
        h = f.read(4)
        if h == b"\x0a\x0d\x0d\x0a": yield from _pcapng(f); return
        order = {b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\xc3\xd4": (">", 1e6), b"\xa1\xb2\x3c\x4d": (">", 1e9)}
        if h not in order: raise ValueError("not a pcap file")
        e, div = order[h]; rest = f.read(20); link = struct.unpack(e + "I", rest[16:20])[0] & 0xffff
        if link != 1: raise ValueError(f"unsupported linktype {link}")
        s = struct.Struct(e + "IIII")
        while True:
            r = f.read(16)
            if len(r) < 16: return
            a, b, n, _ = s.unpack(r); d = f.read(n)
            if len(d) < n: return
            yield a + b / div, d

def _pcapng(f):
    f.seek(0); e = "<"; ifs = []
    while True:
        h = f.read(8)
        if len(h) < 8: return
        if h[:4] == b"\x0a\x0d\x0d\x0a":
            m = f.read(4); e = "<" if m == b"\x4d\x3c\x2b\x1a" else ">"
            n = struct.unpack(e + "I", h[4:])[0]; f.read(n - 12); ifs = []; continue
        t, n = struct.unpack(e + "II", h); b = f.read(n - 8)
        if len(b) < n - 8: return
        if t == 1:
            link = struct.unpack(e + "H", b[:2])[0]; res = 1e-6; o = 8
            while o + 4 <= len(b) - 4:
                c, l = struct.unpack(e + "HH", b[o:o + 4])
                if c == 0: break
                if c == 9: v = b[o + 4]; res = 2.0 ** -(v & 127) if v & 128 else 10.0 ** -v
                o += 4 + (l + 3) // 4 * 4
            ifs.append((link, res))
        elif t == 6:
            i, hi, lo, cap, _ = struct.unpack(e + "IIIII", b[:20])
            if ifs[i][0] == 1: yield ((hi << 32) | lo) * ifs[i][1], b[20:20 + cap]

U16 = struct.Struct(">H").unpack_from

def features(fr):
    """Return the feature dict, IP protocol, ports, protocol name and payload of one frame."""
    d = dict.fromkeys(F, 0); d["IP_flags"] = 1; d["BOOTP_flags"] = 1
    et = U16(fr, 12)[0]; pay = b""; pr = sp = dp = 0; name = "OTHER"
    if et == 0x8100: fr = fr[:12] + fr[16:]; et = U16(fr, 12)[0]
    if et < 1536:
        d["pck_size"] = et; name = "LLC"
        if len(fr) >= 17:
            d["LLC_ctrl"] = fr[16]
            pay = fr[17:14 + et]
            if fr[14:17] == b"\xaa\xaa\x03": pay = fr[22:14 + et]
        return d, 0, 0, 0, name, pay
    d["Ether_type"] = et
    if et == 0x888e:
        name = "EAPOL"; d["EAPOL_version"] = fr[14]; d["EAPOL_type"] = fr[15]; d["pck_size"] = U16(fr, 16)[0]
        return d, 0, 0, 0, name, b""
    if et == 0x0806: return d, 0, 0, 0, "ARP", b""
    if et == 0x0800 and len(fr) >= 34:
        ihl = fr[14] & 15; iplen = U16(fr, 16)[0]; ff = U16(fr, 20)[0]; pr = fr[23]; o = 14 + ihl * 4
        fl = ff >> 13; d.update(IP_ihl=ihl, IP_tos=fr[15], IP_len=iplen, pck_size=iplen, IP_flags={0: 2, 2: 3, 1: 4, 3: 30}.get(fl, 28 + fl), IP_DF=fl >> 1 & 1, IP_ttl=fr[22], IP_options=int(ihl > 5 and 0x94 in fr[34:o]))
        name = {1: "ICMP", 2: "IGMP", 6: "TCP", 17: "UDP"}.get(pr, "IP")
        if ff & 0x1fff: return d, pr, 0, 0, "IPfrag", fr[o:14 + iplen]
        end = 14 + iplen
    elif et == 0x86dd and len(fr) >= 54:
        nh = fr[20]; o = 54; end = 54 + U16(fr, 18)[0]; name = "IPv6"
        while nh in (0, 43, 60) and len(fr) >= o + 8: nh, o = fr[o], o + (fr[o + 1] + 1) * 8
        pr6 = nh; name = {58: "ICMPv6", 6: "TCP", 17: "UDP"}.get(nh, "IPv6")
        if nh == 58 and len(fr) > o and fr[o] in (133, 134, 135, 136):
            q = o + {133: 8, 134: 16}.get(fr[o], 24)
            if len(fr) >= q + 2: d["pck_size"] = fr[q + 1]
    else: return d, 0, 0, 0, name, b""
    p = pr or (pr6 if et == 0x86dd else 0)
    if p == 6 and len(fr) >= o + 20:
        sp, dp = U16(fr, o)[0], U16(fr, o + 2)[0]; off = fr[o + 12] >> 4; fg = fr[o + 13]
        d.update(TCP_dataofs=off, TCP_FIN=fg & 1, TCP_ACK=fg >> 4 & 1, TCP_window=U16(fr, o + 14)[0]); pay = fr[o + off * 4:end] or fr[max(end, o + off * 4):]
        if pay:
            if pay[0] == 22 and len(pay) > 5 and pay[1] == 3: name = "TLS_ClientHello" if pay[5] == 1 else "TLS"
            elif pay[0] in (20, 21, 23) and len(pay) > 2 and pay[1] == 3: name = "TLS"
            elif dp == 80 or sp == 80: name = "HTTP"
    elif p == 17 and len(fr) >= o + 8:
        sp, dp = U16(fr, o)[0], U16(fr, o + 2)[0]; d["UDP_len"] = U16(fr, o + 4)[0]; pay = fr[o + 8:]
        if et == 0x86dd: d["pck_size"] = d["UDP_len"]
        body = fr[o + 8:end]; pp = {sp, dp}
        if pp & {67, 68} and len(body) >= 236:
            name = "DHCP"; bf = U16(body, 10)[0]
            d.update(BOOTP_hlen=body[2], BOOTP_flags=3 if bf & 0x8000 else 2, BOOTP_sname=1, BOOTP_file=1, BOOTP_options=1)
            i = 240
            while i + 2 < len(body) and body[i] != 255:
                if body[i] == 0: i += 1; continue
                if body[i] == 53: d["DHCP_options"] = body[i + 2]; break
                i += 2 + body[i + 1]
        elif pp & {53, 5353} and len(body) >= 12:
            name = "MDNS" if 5353 in pp else "DNS"
            d.update(DNS_qr=body[2] >> 7, DNS_rd=body[2] & 1, DNS_qdcount=U16(body, 4)[0])
        elif 1900 in pp: name = "SSDP"
        elif 123 in pp: name = "NTP"
    elif p == 1 and len(fr) >= o + 8: d["ICMP_code"] = fr[o + 1]; pay = fr[o + 8:end]
    elif p == 2: pay = fr[o:end]
    d["dport_class"] = port_class(dp)
    return d, pr, sp, dp, name, pay

def finish(d, pay):
    if not d["dport_class"]: d["dport_class"] = 1
    d["payload_bytes"] = len(pay); d["entropy"] = entropy(pay); return d

def discover(root, files, out):
    """Find the MAC address that is specific to each device folder."""
    cnt, tot = {}, Counter()
    for p in files:
        q = p.relative_to(root).parts
        if len(q) < 4: continue
        k = q[-4], q[-3]; tot[k] += 1
        try: m = {fr[6:12] for _, fr in packets(p) if len(fr) >= 14}
        except (ValueError, struct.error, IndexError): continue
        for x in m: cnt.setdefault(k, Counter())[x] += 1
    with open(out, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(["mac", "label", "unit_id", "lab", "path_contains", "share_in_folder", "share_elsewhere"])
        for k in sorted(tot):
            c = cnt.get(k, Counter()); best = None; cand = []
            for m, n in c.most_common(12):
                own = n / tot[k]; oth = max([cnt[j][m] / tot[j] for j in cnt if j != k and j[0] == k[0]] or [0])
                cand.append((own - oth, m))
                if best is None or own - oth > best[1] - best[2]: best = (m, own, oth)
            if best is None: print("no MAC found:", k); continue
            w.writerow([best[0].hex(":"), k[1], f"{k[0]}:{k[1]}", k[0], f"/{k[0]}/{k[1]}/", round(best[1], 3), round(best[2], 3)])
            rival = [m.hex(':') for v, m in cand if m != best[0] and v >= best[1] - best[2] - .2]
            if rival: print("CHECK BY HAND:", k, "chosen", best[0].hex(":"), "other candidates", rival)
            elif best[1] < .8 or best[2] > .2: print("CHECK BY HAND:", k, best[0].hex(":"), "share in folder", round(best[1], 2), "share elsewhere", round(best[2], 2))
    print("written:", out)

def main():
    a = argparse.ArgumentParser(); a.add_argument("--dataset", default=""); a.add_argument("--pcaps", required=True); a.add_argument("--devices", required=True); a.add_argument("--out")
    a.add_argument("--window-min", type=float, default=0); a.add_argument("--max-packets", type=int, default=0); a.add_argument("--per-unit-file", type=int, default=0)
    a.add_argument("--filelist"); a.add_argument("--discover", action="store_true"); a = a.parse_args()
    root = Path(a.pcaps)
    if a.filelist:
        with open(a.filelist, encoding="utf-8-sig") as f: files = [root / l.strip() for l in f if l.strip()]
        miss = [p for p in files if not p.exists()]; files = [p for p in files if p.exists()]
        if miss: print("MISSING files:", len(miss), "example:", miss[0])
    else: files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".pcap", ".pcapng", ".cap"))
    print(len(files), "pcap", flush=True)
    if not files: sys.exit("no pcap files: check --pcaps")
    if a.discover: discover(root, files, a.devices); return
    if not (a.out and a.dataset): sys.exit("--dataset and --out are required")
    dev = {}
    with open(a.devices, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f): dev.setdefault(bytes.fromhex(r["mac"].strip().replace(":", "").replace("-", "")), []).append(r)
    unknown = Counter(); bad = []; K = a.per_unit_file; W = a.window_min * 60; npk = nses = 0; T = time.time()
    with gzip.open(a.out, "wt", newline="", compresslevel=4) as g, open(a.out + ".sessions.csv", "w", newline="", encoding="utf8") as h:
        w = csv.writer(g); w.writerow(META + F); hs = csv.writer(h); hs.writerow(["session", "group", "n_packets", "label", "unit_id", "lab", "t_first", "t_last"])
        for k, p in enumerate(files):
            rel = p.relative_to(root).as_posix(); t0 = None; look = {}; ses = {}; out_ = set(); per = {}; tot = 0
            try:
                for ts, fr in packets(p):
                    tot += 1
                    if len(fr) < 14: continue
                    if t0 is None: t0 = ts
                    m = fr[6:12]
                    if m not in look: look[m] = next((x for x in dev.get(m, []) if not x.get("path_contains") or x["path_contains"] in "/" + rel), None)
                    r = look[m]
                    if r is None: unknown[m] += 1; continue
                    key = (r["unit_id"], int((ts - t0) // W) if W else 0)
                    if key in out_: continue
                    e = ses.get(key)
                    if e is None:
                        s = f"{rel}|{key[0]}" + (f"|{key[1]}" if W else ""); hsh = zlib.crc32(s.encode())
                        if K:
                            q = per.setdefault(key[0], [])
                            if len(q) >= K:
                                worst = max(q)
                                if hsh >= worst[0]: out_.add(key); continue
                                q.remove(worst); out_.add(worst[1]); del ses[worst[1]]
                            q.append((hsh, key))
                        grp = f"{r['lab']}|{datetime.fromtimestamp(ts, timezone.utc):%Y-%m-%d}" if W else s
                        e = ses[key] = [s, grp, r, 0, ts, ts, []]
                    if not a.max_packets or e[3] < a.max_packets: e[6].append((ts, fr))
                    e[3] += 1; e[5] = ts
            except (ValueError, struct.error, IndexError) as x: bad.append((rel, repr(x)))
            for s, grp, r, n, ta, tb, buf in ses.values():
                hs.writerow([s, grp, n, r["label"], r["unit_id"], r["lab"], f"{ta:.6f}", f"{tb:.6f}"]); nses += 1
                for i, (ts, fr) in enumerate(buf):
                    try: d, pr, sp, dp, nm, pay = features(fr)
                    except (struct.error, IndexError): continue
                    finish(d, pay); npk += 1
                    w.writerow([a.dataset, r["lab"], s, grp, r["unit_id"], r["label"], f"{ts:.6f}", i, pr, sp, dp, nm] + [round(d[c], 9) if c == "entropy" else d[c] for c in F])
            if len(files) < 100 or k % 200 == 0: print(f"{k + 1}/{len(files)} {rel} read {tot} packets, {time.time() - T:.0f} s", flush=True)
    print("sessions", nses, "packets written", npk); print("unmatched MAC addresses (top 25):", [(m.hex(":"), n) for m, n in unknown.most_common(25)]); print("unreadable or truncated files:", len(bad), bad[:20])

if __name__ == "__main__": main()
