"""Feature set for a run: set the variable FEATURES to iotdevid (default), iotdevid_noentropy,
gemid or gemid_stable.

iotdevid_noentropy leaves out the payload entropy, which can identify single units of a model.

gemid_stable leaves out the GeMID features that change with the connection or the clock."""
import os
from extract import F as IOTDEVID
GEMID = ["dstport","dstport_class","http.chat","http.notification","http.request.method","ip.flags.df","ip.len","ip.proto","ip.ttl","srcport","srcport_class","tcp.ack","tcp.analysis.ack_rtt","tcp.analysis.bytes_in_flight","tcp.analysis.initial_rtt","tcp.analysis.push_bytes_sent","tcp.completeness","tcp.dstport","tcp.flags","tcp.flags.push","tcp.flags.str","tcp.flags.syn","tcp.hdr_len","tcp.len","tcp.nxtseq","tcp.srcport","tcp.stream","tcp.time_delta","tcp.time_relative","tcp.window_size","tcp.window_size_scalefactor","tcp.window_size_value","tls.record.length","udp.checksum.status","udp.dstport","udp.srcport","udp.time_delta","udp.time_relative"]
PER_CONNECTION = ["tcp.ack","tcp.nxtseq","tcp.stream","tcp.time_delta","tcp.time_relative","udp.time_delta","udp.time_relative","tcp.analysis.ack_rtt","tcp.analysis.initial_rtt","tcp.analysis.bytes_in_flight","srcport","tcp.srcport","udp.srcport"]
F = {"iotdevid": IOTDEVID, "iotdevid_noentropy": [c for c in IOTDEVID if c != "entropy"], "gemid": GEMID, "gemid_stable": [c for c in GEMID if c not in PER_CONNECTION]}[os.environ.get("FEATURES", "iotdevid")]
