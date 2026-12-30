# The Hitchhiker's Guide to `packet-ambiguity`

> **DON'T PANIC.**
>
> *A beginner-friendly, code-alongside-paper field manual for **"More Data Will Not Tell Them Apart: Packet Ambiguity Limits IoT Device Identification"** (Kahraman Kostas, IEEE Networking Letters, manuscript in preparation).*

---

## 0. Before You Board: What Is This Whole Thing About?

Imagine you are a network administrator trying to figure out which smart-home (IoT) devices are connected to your Wi-Fi—smart plugs, cameras, door sensors, hubs—just by looking at **one network packet at a time** (no IP addresses, no MAC addresses, just packet header fields, port categories, payload length, and payload entropy).

When a machine learning classifier gets a low F1 score on some devices, the standard reflex in the literature is:
> *"Oh, class imbalance! That device doesn't have enough packets. Let's collect more traffic, oversample with SMOTE/ROS, or generate synthetic packets with CTGAN!"*

**This paper challenges that reflex.** Take a look at two real examples from the Aalto dataset ([results/ambiguity/aalto/devices.csv](results/ambiguity/aalto/devices.csv)):

| Device | Total Packets | Ambiguous Packets | Device F1 |
|---|---:|---:|---:|
| `HomeMaticPlug` | **639** (tiny!) | **4.4%** | **0.978** (near-perfect) |
| `D-LinkSensor` | **6,633** (10× larger!) | **75.0%** | **0.427** (poor) |
| `D-LinkSiren` | **6,289** | **72.0%** | **0.379** (poor) |
| `D-LinkWaterSensor` | **6,538** | **74.4%** | **0.377** (poor) |

Why does a plug with 639 packets get almost 98% F1, while three D-Link sensors with over 6,000 packets each cannot break 43%?

**Because of Packet Ambiguity:** many network packets (like an ARP request, an empty TCP ACK, or an NTP time query) produce the **exact same feature vector** across multiple devices—especially devices from the same vendor sharing firmware. If two devices send identical feature vectors, no single-packet classifier in the universe can tell them apart, and **more data (real or synthetic) will not make identical vectors separable.**

---

## 1. The Rosetta Stone: Paper ↔ Code Map

Use this table whenever you are reading [main.pdf](main.pdf) and want to jump straight to the exact code that computes a formula, table, or figure.

| Paper Section / Artifact | What the Paper Does | Exact Code Location | Pre-Computed Results |
|---|---|---|---|
| **Sec. II, Eq. (1)** — Device Ambiguity $A_d$ | Fraction of device $d$'s training packets whose vector is shared with $\ge 1$ other device | [src/common.py#L22](src/common.py#L22), [src/common.py#L47-L50](src/common.py#L47-L50), [src/ambiguity.py#L63-L64](src/ambiguity.py#L63-L64) | `results/ambiguity/*/devices.csv` |
| **Sec. II, Eq. (2)** — Accuracy Ceiling $C$ | Upper bound on any deterministic single-packet classifier | [src/ambiguity.py#L82](src/ambiguity.py#L82) | `results/ambiguity/*/summary.json` |
| **Sec. III-A** — Datasets & Sampling | Extracting 30 features, 15-min windows, 300-packet cap, Mon(IoT)r balanced selection | [src/extract.py](src/extract.py), [src/moniotr_filelist.py](src/moniotr_filelist.py) | `devices/*.csv` |
| **Sec. III-B** — Models & Leakage-Free CV | 100-tree RF / XGBoost, session- or day-grouped 5-fold CV, removing devices with $<5$ sessions | [src/common.py#L26-L70](src/common.py#L26-L70) | — |
| **Sec. IV-A & IV-B** — **Table I & Fig. 1** | Ambiguity share, accuracy vs. ceiling, error share, Spearman & partial Spearman + 4,000-bootstrap CIs | [src/ambiguity.py](src/ambiguity.py), [src/make_outputs.py#L34-L72](src/make_outputs.py#L34-L72) | [outputs/results.tex](outputs/results.tex), [outputs/devices.pdf](outputs/devices.pdf) |
| **Sec. IV-C** — **Fig. 2** (Where More Data Helps) | Training on 10%–100% of sessions; tracking accuracy separately on ambiguous vs. unambiguous test packets | [src/volume.py](src/volume.py), [src/make_outputs.py#L75-L91](src/make_outputs.py#L75-L91) | `results/volume/*/volume.csv`, [outputs/volume.pdf](outputs/volume.pdf) |
| **Sec. IV-D** — **Table II** (Interventions & Sessions) | ROS, SMOTE, `cap_1000`, `drop_ambiguous`, `drop_random`, `majority_relabel` + session log-prob pooling | [src/interventions.py](src/interventions.py), [src/make_outputs.py#L49-L54](src/make_outputs.py#L49-L54) | `results/interventions/*/interventions.csv`, [outputs/interventions.tex](outputs/interventions.tex) |
| **Sec. IV-D (end)** — **Fig. 3** (CTGAN & Impossible Packets) | CTGAN, ROS, SMOTE and undersampling at 7 target sizes + checking for impossible simultaneous TCP+UDP packets | [src/augmentation.py](src/augmentation.py), `figure3()` in [src/make_outputs.py](src/make_outputs.py) | `results/augmentation/*.csv` |
| **Sec. V-B** — GeMID Feature Check | Re-running with 25 stable GeMID features extracted via `tshark` | [src/extract_gemid.py](src/extract_gemid.py), [src/featureset.py](src/featureset.py) | `results/gemid_check/*` |
| **Sec. V-B** — Cross-Lab / Cross-Year Check | Train in US → test in UK (and vice versa); UNSW 2016 ↔ UNSW 2018 | [src/ambiguity.py#L47-L60](src/ambiguity.py#L47-L60), [run_all.sh#L18-L22](run_all.sh#L18-L22) | `results/ambiguity/{us_to_uk,uk_to_us,unsw2016_to_2018,unsw2018_to_2016}/` |

---

## 2. Parallel Deep Dive: Reading the Paper Through the Code

### Chapter 1: The Math of Ambiguity (Paper Section II)

In the paper, each packet $i$ has a 30-dimensional feature vector $x_i$ and true device label $y_i$.
For a training set $\mathcal{T}$, let $\mathcal{D}(v) = \{y_i : i \in \mathcal{T},\; x_i = v\}$ be the set of distinct devices that sent feature vector $v$.

1. **Ambiguous Packet:** Vector $v$ is ambiguous if $|\mathcal{D}(v)| > 1$ (more than one device produced that exact vector).
2. **Device Ambiguity $A_d$ (Eq. 1):**
   $$A_d = \frac{|\{i \in \mathcal{T} : y_i = d,\; |\mathcal{D}(x_i)| > 1\}|}{|\{i \in \mathcal{T} : y_i = d\}|}$$
3. **Accuracy Ceiling $C$ (Eq. 2):** Any deterministic single-packet classifier must output the *same* class for the *same* vector $v$. The best it can ever do on vector $v$ is guess the device $d$ that sent $v$ most often ($\max_d n_{v,d}$):
   $$C = \frac{1}{N} \sum_v \max_d n_{v,d}$$

**How the code implements this in 4 lines of Python:**
Instead of comparing 30-column tuples slowly, [src/common.py#L22](src/common.py#L22) hashes every packet's 30-feature row into a 64-bit integer `h`:
```python
# src/common.py
d["h"] = pd.util.hash_pandas_object(d[F], index=False).values

def ambiguous_vectors(train):
    n = train.groupby("h").label.nunique()
    return n[n > 1].index
```
And then [src/ambiguity.py#L63-L82](src/ambiguity.py#L63-L82) computes $A_d$ on the training fold and $C$ on the full capture:
```python
# Device ambiguity A_d (Eq. 1) on the training fold:
shared = ambiguous_vectors(tr)
amb_share.append(tr.h.isin(shared).groupby(tr.label).mean())

# Optimistic accuracy ceiling C (Eq. 2) on the complete capture:
ceiling = d.groupby("h").label.agg(lambda s: s.value_counts().iloc[0]).sum() / len(d)
```

> [!TIP]
> **Why does the paper call $C$ an "optimistic" ceiling?**
> Look at the line for `ceiling` above: if a feature vector appears only *once* in the entire dataset, `value_counts().iloc[0]` is `1`, so it counts as 100% solvable—even though a real model might never have seen it during training! That makes $C$ a hard *upper* bound.

---

### Chapter 2: Turning Raw PCAPs into Clean, Leakage-Free Datasets (Paper Section III)

#### Step 2.1 — Zero-Dependency PCAP Parsing ([src/extract.py](src/extract.py))
Most IoT security repos rely on heavy libraries like Scapy or PyShark, which can take hours on large captures. Here, `extract.py` parses binary `.pcap` and `.pcapng` files directly using Python's built-in `struct` module—zero external dependencies!

For each Ethernet frame (linktype `1`), `features(fr)` extracts the **30 IoTDevID features** (`F` in [src/extract.py#L23](src/extract.py#L23)):
- **Link / L2:** `pck_size`, `Ether_type`, `LLC_ctrl`, `EAPOL_version`, `EAPOL_type`
- **IP / ICMP:** `IP_ihl`, `IP_tos`, `IP_len`, `IP_flags`, `IP_DF`, `IP_ttl`, `IP_options`, `ICMP_code`
- **TCP / UDP:** `TCP_dataofs`, `TCP_FIN`, `TCP_ACK`, `TCP_window`, `UDP_len`, `dport_class` (bucketed into 13 classes: 10 common ports `0, 53, 67, 68, 80, 123, 443, 1900, 5353, 49153`, plus well-known/registered/dynamic)
- **DHCP / BOOTP / DNS:** `DHCP_options`, `BOOTP_hlen`, `BOOTP_flags`, `BOOTP_sname`, `BOOTP_file`, `BOOTP_options`, `DNS_qr`, `DNS_rd`, `DNS_qdcount`
- **Payload:** `payload_bytes`, `entropy` (Shannon entropy of payload bytes)

Notice what is **deliberately excluded**: MAC addresses, IP addresses, and timestamps—so the classifier cannot "cheat" by memorizing network identifiers.

#### Step 2.2 — Deterministic, Content-Blind Sampling
Large captures (CIC, UNSW, Mon(IoT)r) have millions of packets. To sample fairly without peeking at packet contents:
- **Mon(IoT)r ([src/moniotr_filelist.py](src/moniotr_filelist.py)):** Finds device models present in **both** `us` and `uk` labs, ranks captures per activity by `zlib.crc32(relative_path)`, and round-robins across activities up to `LIMIT = 60` captures per device per lab.
- **CIC & UNSW ([src/extract.py#L198-L212](src/extract.py#L198-L212)):** Splits each file into 15-minute windows (`--window-min 15`), keeps at most `K` windows per unit per file (`--per-unit-file 1` or `2`) chosen by lowest `zlib.crc32` of the window ID, and caps each session/window at 300 packets (`--max-packets 300`).

#### Step 2.3 — Preventing Data Leakage in Cross-Validation ([src/common.py#L37-L44](src/common.py#L37-L44))
A classic pitfall in packet classification is randomly splitting packets into train/test—which puts consecutive packets from the same burst in both train and test, inflating accuracy. Look at how `folds()` avoids this:
```python
def folds(d, repeat):
    """Yield (train, test). Whole sessions, or whole days for windowed data, stay in one fold."""
    s = sessions(d)
    cv = StratifiedKFold if s.group.is_unique else StratifiedGroupKFold
    cv = cv(min(5, s.group.nunique()), shuffle=True, random_state=repeat)
    for _, te in cv.split(s, s.label, s.group):
        m = d.session.isin(set(s.index[te]))
        yield d[~m].reset_index(drop=True), d[m].reset_index(drop=True)
```
- For **Aalto & Mon(IoT)r**, `group == session`, so entire sessions stay together.
- For **CIC & UNSW**, `group == "<lab>|<YYYY-MM-DD>"`, so **entire days** stay together!
- Devices with fewer than `MIN_SESSIONS = 5` sessions are dropped (`drop_rare()`).

---

### Chapter 3: Experiment 1 — Ambiguity vs. Volume (Paper Sec. IV-A & IV-B, Table I, Fig. 1)

**Script:** [src/ambiguity.py](src/ambiguity.py)

For every repeat and fold, `ambiguity.py`:
1. Computes `shared = ambiguous_vectors(tr)` strictly from the **training** fold (no peeking at test labels!).
2. Trains a 100-tree `RandomForestClassifier` (or `XGBClassifier` with `--model xgb`).
3. Predicts on `te` and records whether each test packet was ambiguous (`te.h.isin(shared)`) and whether the prediction was right (`ok`).
4. Computes per-device `devices.csv` (`packets`, `ambiguity`, `f1`) and four Spearman rank correlations with 95% bootstrap confidence intervals (`bootstrap_ci` resamples devices 4,000 times):
   - `ambiguity`: $\rho(A_d, \text{F1}_d)$
   - `volume`: $\rho(\text{packets}_d, \text{F1}_d)$
   - `ambiguity_given_volume`: partial rank correlation (`partial_spearman` regresses out the linear effect of volume ranks)
   - `volume_given_ambiguity`: partial rank correlation controlling for ambiguity

**What the results prove ([outputs/results.tex](outputs/results.tex)):**
- **10% to 54%** of test packets are ambiguous, yet they cause **54% to 95%** of all classification errors.
- Models are already **0.8 to 5.4 percentage points** away from the theoretical ceiling $C$ (e.g., UNSW 2016: **85.0%** accuracy vs. **85.8%** ceiling).
- **Ambiguity strongly predicts failure** ($\rho = -0.63$ to $-0.80$, every 95% CI excludes zero), even after controlling for packet volume (shifts by at most 0.08).
- **Volume is inconsistent:** near zero in Aalto ($0.00$) and CIC ($-0.01, +0.02$), weak in Mon(IoT)r after controlling for ambiguity ($+0.12, -0.09$), and only consistently positive in UNSW ($+0.54, +0.50$).
- **Not a Random Forest quirk:** Running `--model xgb` on Aalto, UNSW 2016, and UNSW 2018 gives nearly identical correlations ($-0.81, -0.81, -0.76$).

---

### Chapter 4: Experiment 2 — Where Does More Data Actually Help? (Paper Sec. IV-C, Fig. 2)

**Script:** [src/volume.py](src/volume.py)

Here is the clever experimental design in `volume.py`:
1. First, decide which test packets are ambiguous using the **full** training fold (`amb = te.h.isin(ambiguous_vectors(full)).values`). Keeping this definition fixed lets us compare apples to apples as training data grows!
2. Subsample each device's training sessions to `FRACTIONS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)` (an 8×–10× increase in packet volume from smallest to largest).
3. Track `accuracy_unambiguous` and `accuracy_ambiguous` separately.

**Result:** Look at [outputs/volume.pdf](outputs/volume.pdf) (built by `figure2()` in [src/make_outputs.py#L75-L91](src/make_outputs.py#L75-L91), which intentionally gives both panels the exact same y-axis span of `0.16` so you can visually compare the slopes!):
- **Unambiguous packets** climb steadily by **+2.4 to +8.7 points**, reaching **0.89–0.99**.
- **Ambiguous packets** barely budge (**+0.8 to +4.9 points**) and plateau between **0.48 and 0.57**.
- *Takeaway:* More training data mainly polishes the packets that were already separable.

---

### Chapter 5: Experiment 3 — Augmentation, Cleaning & The Session-Level Secret (Paper Sec. IV-D, Table II)

**Script:** [src/interventions.py](src/interventions.py)

Only the **training fold** is modified (`training_sets()` tests 7 variants using a fast `DecisionTreeClassifier`, plus a Random Forest sanity check on Aalto in `results/interventions/aalto_rf/`):

| Variant | What It Does to Training Fold | Effect on Packet Macro F1 (Table II) | Why? |
|---|---|---|---|
| `base` | Unmodified real training fold | Baseline (66.0%–87.4%) | Preserves true class priors on shared vectors |
| `ros` | Random OverSampling to equalize class counts | **$-0.4$ to $-4.8$ pts** | Distorts true frequencies on ambiguous vectors |
| `smote` | Synthetic minority oversampling | **$-0.9$ to $-4.7$ pts** | Same prior distortion + interpolates discrete headers |
| `cap_1000` | Random undersampling down to 1,000 packets/device | **$-1.5$ to $-5.6$ pts** | Throws away frequency information & data |
| `drop_ambiguous` | Deletes all ambiguous packets from training | **$-4.3$ to $-13.5$ pts** (worst!) | Ambiguous packets *still arrive at test time*, now unseen |
| `drop_random` | Deletes the exact same number of *random* packets | **$-0.6$ to $+0.1$ pts** | Proves `drop_ambiguous`'s crash isn't just from smaller size |
| `majority_relabel` | Relabels every ambiguous packet to its most frequent device | **$-0.1$ to $+0.1$ pts** | Proves single-packet trees just pick the majority class anyway |

#### The Plot Twist: `session_correct()` ([src/interventions.py#L37-L41](src/interventions.py#L37-L41))
```python
def session_correct(te, proba, classes):
    """Combine the class probabilities of all packets in a session."""
    g = pd.DataFrame(np.log(proba + 1e-2)).groupby(te.session.values).sum()
    pred = pd.Series(classes[g.values.argmax(1)], index=g.index)
    return pred == te.groupby("session").label.first().reindex(g.index)
```
When you pool log-probabilities across all packets in a session:
- On Aalto, accuracy leaps from **68.8% (single packet)** to **96.5% (session)**!
- **`majority_relabel` exposes a subtle trap:** it barely changed single-packet Macro F1 (`0.0` pts), **yet it crashes session accuracy by 1.2 to 20.2 points** (on Aalto: from **96.5% down to 76.3%**) because forcing ambiguous packets to 100% confidence on one device destroys the calibrated probability distribution needed when combining evidence across packets.
- *Takeaway:* **Keep ambiguous packets in your training data, and combine predictions over a session.**

#### The CTGAN Reality Check ([src/augmentation.py](src/augmentation.py))
- Every device in the Aalto training folds is brought to the same number of packets (1,000 to 12,000), on the exact CV folds of Table II. CTGAN gives almost the same Macro F1 as undersampling alone (difference at most **0.1 points**). With 12,000 packets per device it reaches **66.0%**, the same as with no change ([results/augmentation/scores.csv](results/augmentation/scores.csv)). ROS and SMOTE stay 4.6 to 5.0 points lower from 4,000 packets on.
- Why? Only **0.02%** of the generated packets have a feature vector that occurs in the real training data, compared with **83%** of the real test packets.
- Worse, `check()` counts the packets with `(x.TCP_dataofs > 0) & (x.UDP_len > 0)`: **16%** of the generated packets have BOTH a TCP header length and a UDP length, which never happens in the real packets ([results/augmentation/generated.csv](results/augmentation/generated.csv)).

---

### Chapter 6: Robustness Checks & Limitations (Paper Sec. V-B)

1. **Different Feature Set — GeMID ([src/extract_gemid.py](src/extract_gemid.py), [src/featureset.py](src/featureset.py)):**
   Uses `tshark` to extract 38 GeMID features for the *exact same packets* already selected in `data/*.csv.gz`. Switching `FEATURES=gemid_stable` drops 13 connection/clock-specific features (TCP ack/nxtseq, stream ID, time deltas, RTT, source ports) that artificially make every packet look unique. With the remaining **25 stable features**, the story holds across all 7 captures: ambiguity–F1 correlation stays **$-0.47$ to $-0.91$** (no CI includes zero), `drop_ambiguous` hurts in all 7 captures, and ROS/SMOTE hurt in 6 of 7.
2. **Cross-Lab & Cross-Year Generalization (`--train-lab` / `--test-lab`):**
   When training in Mon(IoT)r US and testing in UK (or UNSW 2016 ↔ 2018), ambiguity–F1 correlations weaken (`-0.16` to `-0.71`, three of four CIs cross zero) because **network/firmware domain shift** introduces a second, separate source of errors that within-network packet ambiguity does not measure.

---

## 3. Beginner's Hands-On Flight Manual (How to Run Everything)

```mermaid
flowchart LR
    L0["Level 0: Zero Data\n(2 min)\nRebuild figures & tables\nfrom included results/"] --> L1["Level 1: One Dataset\n(15 min)\nDownload Aalto PCAPs\nExtract & run 3 scripts"]
    L1 --> L2["Level 2: Full Paper\n(Hours)\nAdd CIC, UNSW, Mon(IoT)r\nRun bash run_all.sh"]
    L2 --> L3["Level 3: Side Quests\n(Optional)\nGeMID (tshark) &\nCTGAN (sdv<2)"]
```

### Step 0: Environment Setup (Python 3.10)

Open a terminal in the repository root (`packet-ambiguity/`):

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux (Bash):**
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### Level 0: Instant Verification (No PCAPs Needed!)

Because all experiment outputs are already committed in `results/`, you can verify your setup and regenerate the exact LaTeX tables and PDF figures from the paper right now:

```bash
python src/make_outputs.py
```

Check `outputs/`—you will see freshly generated [outputs/results.tex](outputs/results.tex), [outputs/interventions.tex](outputs/interventions.tex), [outputs/devices.pdf](outputs/devices.pdf), and [outputs/volume.pdf](outputs/volume.pdf).

---

### Level 1: Your First Real Run (Start with Aalto)

Aalto (IoT Sentinel) is the smallest, cleanest dataset (~108k packets, no windowing needed, no data-sharing agreement).

1. **Download** the Aalto setup captures from the IoT Sentinel / Aalto University page linked in [README.md](README.md) and unzip them to, say, `PATH/captures_IoT-Sentinel`.
2. **Extract the 30 IoTDevID features:**
   ```bash
   python src/extract.py --dataset aalto --pcaps PATH/captures_IoT-Sentinel --devices devices/aalto.csv --out data/aalto.csv.gz
   ```
   *What this creates:* `data/aalto.csv.gz` (packets + 30 features) and `data/aalto.csv.gz.sessions.csv` (session summary).
3. **Run the three core experiments on Aalto:**
   ```bash
   python src/ambiguity.py     data/aalto.csv.gz results/my_aalto/ambiguity --repeats 5
   python src/volume.py        data/aalto.csv.gz results/my_aalto/volume
   python src/interventions.py data/aalto.csv.gz results/my_aalto/interventions
   ```
4. **Inspect what you got:**
   - `results/my_aalto/ambiguity/summary.json` → Compare `accuracy`, `ceiling`, and `spearman_with_f1` with row 1 of Table I!
   - `results/my_aalto/ambiguity/devices.csv` → Sort by `ambiguity` and spot `HomeMaticPlug` vs. `D-Link*`!
   - `results/my_aalto/volume/volume.csv` → Compare `accuracy_unambiguous` vs. `accuracy_ambiguous` from `0.1` to `1.0`.
   - `results/my_aalto/interventions/interventions.csv` → Compare `macro_f1` vs. `session_accuracy`.

---

### Level 2: Reproducing the Full Paper (All 7 Captures)

1. **Extract CIC & UNSW** (replace `PATH` with your local folder):
   ```bash
   python src/extract.py --dataset cic_idle   --pcaps PATH/CIC/IDLE/pcaps   --devices devices/cic.csv      --out data/cic_idle.csv.gz   --per-unit-file 2 --window-min 15 --max-packets 300
   python src/extract.py --dataset cic_active --pcaps PATH/CIC/Active/pcaps --devices devices/cic.csv      --out data/cic_active.csv.gz --per-unit-file 2 --window-min 15 --max-packets 300
   python src/extract.py --dataset unsw2016   --pcaps PATH/UNSW2016         --devices devices/unsw2016.csv --out data/unsw2016.csv.gz   --per-unit-file 1 --window-min 15 --max-packets 300
   python src/extract.py --dataset unsw2018   --pcaps PATH/UNSW2018         --devices devices/unsw2018.csv --out data/unsw2018.csv.gz   --per-unit-file 2 --window-min 15 --max-packets 300
   ```
2. **Extract Mon(IoT)r** (3 steps—requires data-sharing agreement from Northeastern):
   ```bash
   python src/moniotr_filelist.py PATH/MoniotrPublic data/moniotr_files.txt
   python src/extract.py --discover --pcaps PATH/MoniotrPublic --filelist data/moniotr_files.txt --devices devices/moniotr.csv
   ```
   > [!WARNING]
   > **Manual Fix Required Before Step 3 of Mon(IoT)r:**
   > Open `devices/moniotr.csv` and check rows flagged with `CHECK BY HAND`. Specifically, for `uk/t-philips-hub`, replace the auto-chosen MAC with the candidate starting with `ec:b5:fa`. Then run:
   ```bash
   python src/extract.py --dataset moniotr --pcaps PATH/MoniotrPublic --filelist data/moniotr_files.txt --devices devices/moniotr.csv --out data/moniotr.csv.gz --max-packets 300
   ```
3. **Run everything:**
   ```bash
   bash run_all.sh
   ```
   *(On Windows, run `run_all.sh` inside Git Bash or WSL, or run the individual `python src/...` commands from [run_all.sh](run_all.sh) directly in PowerShell.)*

---

### Level 3: Optional Side Quests (GeMID & CTGAN)

#### Side Quest A — GeMID Feature Check (`tshark` required)
1. Install Wireshark / `tshark` (paper used v3.6.2) and ensure `tshark` is on your `PATH` (or set `TSHARK=/path/to/tshark`).
2. Extract GeMID features aligned packet-for-packet with `data/aalto.csv.gz`:
   ```bash
   python src/extract_gemid.py --base data/aalto.csv.gz --pcaps PATH/captures_IoT-Sentinel --devices devices/aalto.csv --out data/gemid/aalto.csv.gz
   ```
   *(Add `--window-min 15` when extracting CIC or UNSW.)*
3. Run ambiguity & interventions with `FEATURES=gemid_stable`:
   - **Bash:**
     ```bash
     FEATURES=gemid_stable python src/ambiguity.py data/gemid/aalto.csv.gz results/gemid_check/ambiguity/aalto --repeats 5
     FEATURES=gemid_stable python src/interventions.py data/gemid/aalto.csv.gz results/gemid_check/interventions/aalto
     ```
   - **Windows PowerShell:**
     ```powershell
     $env:FEATURES="gemid_stable"
     python src/ambiguity.py data/gemid/aalto.csv.gz results/gemid_check/ambiguity/aalto --repeats 5
     python src/interventions.py data/gemid/aalto.csv.gz results/gemid_check/interventions/aalto
     Remove-Item Env:FEATURES
     ```

#### Side Quest B — CTGAN Augmentation Check (own environment)
```bash
pip install -r requirements-ctgan.txt   # separate environment, needs PyTorch, about three hours on four cores
python src/augmentation.py data/aalto.csv.gz results/my_augmentation --repeats 2 --epochs 300 --workers 4
```
*(Checkpoint-friendly: generated synthetic files are cached in `results/my_augmentation/generated/`, so if interrupted it resumes where it left off!)*

---

## 4. Hitchhiker's Survival Tips & Gotchas

> [!CAUTION]
> **1. Folder layout changes random window sampling!**
> In `extract.py`, `--per-unit-file` selects windows using `zlib.crc32` of the **relative file path** below `--pcaps`. For UNSW 2018, the paper's files lived inside a subfolder named `Benign Data`; all other datasets had PCAPs directly inside `--pcaps`. Changing the folder hierarchy gives a different (still valid, just slightly different) random sample.

> [!NOTE]
> **2. Why is `data/` empty in Git?**
> Raw network captures and extracted feature tables are not redistributed due to dataset licenses and file sizes. `results/` *is* included so every table and figure can be audited immediately.

> [!TIP]
> **3. Want to test Packet Ambiguity on YOUR OWN IoT dataset?**
> Follow the paper's 3-step checklist (Section V-A) before touching SMOTE or collecting more data:
> 1. Hash your training feature vectors (`pd.util.hash_pandas_object(df[F], index=False)`) and measure device ambiguity $A_d$.
> 2. Compute the accuracy ceiling $C$ (`df.groupby("h").label.agg(lambda s: s.value_counts().iloc[0]).sum() / len(df)`).
> 3. If your model's accuracy is already close to $C$, **stop collecting/oversampling single packets**—instead, engineer richer features or pool predictions across a session!

---

*So long, and thanks for all the packets.*
