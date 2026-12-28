#!/usr/bin/env python3
"""Choose the Mon(IoT)r captures: device folders present in both labs, at most 60 captures per device
and lab, balanced over activities. The choice uses a hash of the path, not the packet content.

    python src/moniotr_filelist.py PATH_TO_MONIOTR data/moniotr_files.txt

PATH_TO_MONIOTR is the folder that contains iot-data/."""
import sys
import zlib
from collections import defaultdict
from pathlib import Path

LIMIT = 60
PCAP_HEADER = 24  # bytes; files of this size hold no packets


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    found = defaultdict(lambda: defaultdict(list))
    for lab in ("us", "uk"):
        for p in (root / "iot-data" / lab).glob("*/*/*.pcap"):
            if p.stat().st_size > PCAP_HEADER:
                rel = p.relative_to(root).as_posix()
                found[lab, p.parts[-3]][p.parts[-2]].append((zlib.crc32(rel.encode()), rel))
    common = {d for lab, d in found if lab == "us"} & {d for lab, d in found if lab == "uk"}
    chosen = []
    for (lab, device), activities in sorted(found.items()):
        if device not in common:
            continue
        ranked = [sorted(v) for _, v in sorted(activities.items())]
        picks, i = [], 0
        while len(picks) < LIMIT and any(len(v) > i for v in ranked):
            picks += [v[i][1] for v in ranked if len(v) > i]
            i += 1
        chosen += picks[:LIMIT]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(chosen) + "\n")
    print(len(common), "device folders in both labs,", len(chosen), "captures")


if __name__ == "__main__":
    main()
