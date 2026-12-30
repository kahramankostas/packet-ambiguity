# Packet ambiguity in IoT device identification

Code and results for the letter "More Data Will Not Tell Them Apart: Packet Ambiguity Limits IoT Device
Identification" (Kahraman Kostas, manuscript in preparation for IEEE Networking Letters).

A packet is ambiguous when several devices send packets with the same feature vector. The code measures
ambiguity, compares it with the amount of data per device, and tests whether more data, oversampling or
cleaning can reduce the errors that it causes.

<table>
  <tr>
    <td valign="middle">
      <strong>Don't Panic!</strong> New to IoT traffic analysis or packet ambiguity?<br><br>
      Start with the <a href="HITCHHIKERS_GUIDE.md">Hitchhiker's Guide to IoT Packet Ambiguity</a> for a plain-language, intuition-first walkthrough.
    </td>
    <td width="320" align="center" valign="middle">
      <a href="HITCHHIKERS_GUIDE.md">
        <img src="dontpanic.png" alt="Don't Panic - Hitchhiker's Guide to IoT Packet Ambiguity" width="260">
      </a>
    </td>
  </tr>
</table>

## Contents

| Path | Purpose |
|---|---|
| `HITCHHIKERS_GUIDE.md` | **Don't Panic!** A beginner-friendly, intuition-first guide to IoT packet ambiguity |
| `src/extract.py` | Extracts the 30 IoTDevID features from pcap files |
| `src/moniotr_filelist.py` | Chooses the Mon(IoT)r captures used in the letter |
| `src/ambiguity.py` | Ambiguity, accuracy limit and correlations (Table I, Fig. 1) |
| `src/volume.py` | Effect of more training data (Fig. 2) |
| `src/interventions.py` | Oversampling, capping and cleaning (Table II) |
| `src/augmentation.py` | CTGAN compared with undersampling, ROS and SMOTE on Aalto (Fig. 3) |
| `src/make_outputs.py` | Builds the figures and the table rows from `results/` |
| `src/extract_gemid.py`, `src/featureset.py` | The check with GeMID features (Section V-B) |
| `src/common.py` | Loading, cross-validation splits and models |
| `devices/` | MAC address, model and unit of each device |
| `results/` | Result files behind the tables and figures |

## Install

We used Python 3.10.

```
pip install -r requirements.txt
```

## Get the data

| Source | Part used | Where |
|---|---|---|
| Aalto (IoT Sentinel) | All setup captures | Paper: [10.1109/ICDCS.2017.283](https://doi.org/10.1109/ICDCS.2017.283) |
| Mon(IoT)r | `iot-data/us` and `iot-data/uk` (data-sharing agreement needed) | [Project page](https://moniotrlab.khoury.northeastern.edu/publications/imc19/) |
| CIC IoT 2022 | Idle and Active | [Project page](https://www.unb.ca/cic/datasets/iotdataset-2022.html) |
| UNSW 2016 | Daily traces | [Project page](https://iotanalytics.unsw.edu.au/iottraces.html) |
| UNSW 2018 | Benign traces | [Project page](https://iotanalytics.unsw.edu.au/attack-data.html) |

## Extract the features

Replace `PATH` with your own folder.

```
python src/extract.py --dataset aalto --pcaps PATH/captures_IoT-Sentinel --devices devices/aalto.csv --out data/aalto.csv.gz

W="--window-min 15 --max-packets 300"
python src/extract.py --dataset cic_idle   --pcaps PATH/CIC/IDLE/pcaps   --devices devices/cic.csv      --out data/cic_idle.csv.gz   --per-unit-file 2 $W
python src/extract.py --dataset cic_active --pcaps PATH/CIC/Active/pcaps --devices devices/cic.csv      --out data/cic_active.csv.gz --per-unit-file 2 $W
python src/extract.py --dataset unsw2016   --pcaps PATH/UNSW2016         --devices devices/unsw2016.csv --out data/unsw2016.csv.gz   --per-unit-file 1 $W
python src/extract.py --dataset unsw2018   --pcaps PATH/UNSW2018         --devices devices/unsw2018.csv --out data/unsw2018.csv.gz   --per-unit-file 2 $W
```

The random choice of windows depends on the file paths below `--pcaps`. The UNSW 2018 files were in a
subfolder named `Benign Data`; all other files were directly in the given folder. A different layout gives a
different random sample.

Mon(IoT)r needs two more steps, because its device list is built from the captures:

```
python src/moniotr_filelist.py PATH/MoniotrPublic data/moniotr_files.txt
python src/extract.py --discover --pcaps PATH/MoniotrPublic --filelist data/moniotr_files.txt --devices devices/moniotr.csv
python src/extract.py --dataset moniotr --pcaps PATH/MoniotrPublic --filelist data/moniotr_files.txt --devices devices/moniotr.csv --out data/moniotr.csv.gz --max-packets 300
```

Check the rows that `--discover` marks with `CHECK BY HAND`. For `uk/t-philips-hub` the automatic choice was
wrong. The correct address is the listed candidate that starts with `ec:b5:fa`.

## Run the experiments

```
bash run_all.sh
```

This writes to `results/` and builds the figures and table rows in `outputs/`. To rebuild only the figures
and tables from the included results, run `python src/make_outputs.py`.

## Check with GeMID features

This check is not part of `run_all.sh`. It needs [tshark](https://www.wireshark.org/) (we used 3.6.2) and the
feature files of the main experiments, because it uses exactly the same packets.

```
mkdir -p data/gemid
python src/extract_gemid.py --base data/aalto.csv.gz --pcaps PATH/captures_IoT-Sentinel --devices devices/aalto.csv --out data/gemid/aalto.csv.gz
FEATURES=gemid_stable python src/ambiguity.py data/gemid/aalto.csv.gz results/gemid_check/ambiguity/aalto --repeats 5
FEATURES=gemid_stable python src/interventions.py data/gemid/aalto.csv.gz results/gemid_check/interventions/aalto
```

Add `--window-min 15` to the extraction for CIC and UNSW. The other options are the same as in `run_all.sh`.
`gemid_stable` uses 25 of the 38 GeMID features. It leaves out 13 features that change with the connection or the
clock, such as TCP sequence numbers and time differences.

## Check without payload entropy

Payload entropy can hide ambiguity: some plugs in CIC repeat messages that differ between units of the same model, so
their packets look unique. This check is not part of the submitted letter and not part of `run_all.sh`.

```
FEATURES=iotdevid_noentropy python src/ambiguity.py data/aalto.csv.gz results/no_entropy/ambiguity/aalto --repeats 1
```

`volume.py` and `interventions.py` work in the same way. The included results use one repeat and a forest that adds up its
trees one by one to save memory, so a new run can differ slightly. Without entropy, 25% to 68% of the test packets are
ambiguous and cause 77% to 98% of the errors.

## CTGAN test (Fig. 3)

This test is not part of `run_all.sh`, because it needs PyTorch and about three hours on four cores. Use a separate
environment:

```
python3.10 -m venv ctgan-env && ctgan-env/bin/pip install -r requirements-ctgan.txt
ctgan-env/bin/python src/augmentation.py data/aalto.csv.gz results/augmentation
python src/make_outputs.py
```

It uses the folds and the decision tree of Table II. One CTGAN is trained per device and fold with the default
settings of the library. The generated packets are kept in `results/augmentation/generated`, and an interrupted
run continues from there.

| File in `results/augmentation/` | Content |
|---|---|
| `scores.csv` | Macro F1 per method and target size (mean of two repeats); `none` is the unchanged training data |
| `folds.csv` | The same for every fold |
| `generated.csv` | Per device and fold: how many generated packets have a vector that is new, is ambiguous, or has both TCP and UDP fields |

## Notes

- A session (Aalto, Mon(IoT)r) or a day (CIC, UNSW) never appears in both training and test data.
- Devices with fewer than five sessions are removed.
- Four UNSW 2018 addresses were missing from the published lists. We identified them from their own traffic:
  a second Belkin Wemo switch, a Chromecast Ultra, a Google Home and a Withings scale.

## Citation

```bibtex
@unpublished{kostas_packet_ambiguity,
  author = {Kostas, Kahraman},
  title  = {More Data Will Not Tell Them Apart: Packet Ambiguity Limits {IoT} Device Identification},
  note   = {Manuscript in preparation}
}
```

## Contact

Kahraman Kostas, Gümüşhane University, kahramankostas@gumushane.edu.tr
