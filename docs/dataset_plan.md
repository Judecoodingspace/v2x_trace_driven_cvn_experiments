# Public V2X Dataset Plan for DQI Validation

Updated: 2026-05-27

## Current Project Scan

The project currently contains the requested experiment directories and no downloaded raw trace files.

Existing raw-data landing directories:

| Dataset | Local raw path | Status |
|---|---|---|
| Berlin V2X | `data/raw/BerlinV2X/` | empty, awaiting manual download |
| BME v2xdatasets | `data/raw/BME_v2xdatasets/` | empty, awaiting manual download |
| SEE-V2X | `data/raw/SEE_V2X/` | empty, awaiting manual download |

No experiment metrics, processed datasets, trained models, or generated figures are present. The next step is therefore dataset acquisition and field auditing, not model training.

## Dataset 1: Berlin V2X

Source pages:

- Official support repository: <https://github.com/fraunhoferhhi/BerlinV2X>
- Hugging Face mirror/documentation page: <https://huggingface.co/datasets/rodrihgh/BerlinV2X>
- IEEE DataPort dataset page linked by the official repository: <https://ieee-dataport.org/open-access/berlin-v2x>

Manual download plan:

1. Open the IEEE DataPort page and log in with an IEEE account if required.
2. Download the official Berlin V2X archive or the merged parquet files.
3. If IEEE DataPort access is unavailable, check the Hugging Face dataset page for accessible parquet mirrors.
4. Place the downloaded files under `data/raw/BerlinV2X/` without editing them.

Expected files and fields:

| Expected source | Fields relevant to DQI/QoS |
|---|---|
| `cellular_dataframe.parquet` | SNR, RSRP, RSRQ, RSSI, assigned RBs, transport block size, DL/UL MCS, UL Tx power, DL/UL bandwidth or frequency metadata |
| `sidelink_dataframe.parquet` | SNR, RSRP, RSRQ, RSSI, noise power, Rx power, Rx gain, packet reception information |
| iperf traces | DL/UL datarate, jitter |
| ping traces | delay |
| GPS traces | latitude, longitude, altitude, velocity, heading |
| metadata | scenario, operator, drive type, target datarate, direction |

DQI use:

- SNR feature `gamma`: direct SNR if present; otherwise derive from Rx power and noise power when both are available.
- Signal-strength feature `xi`: RSSI, RSRP, or Rx power.
- Bandwidth/resource feature `B`: bandwidth from RRC metadata, assigned resource blocks, transport block size, or fixed scenario bandwidth.
- Channel coherence indicator `rho`: short-window stability score from SNR/RSSI/Rx-power variance, optionally combined with velocity or heading changes.
- Primary targets: normalized datarate, packet success proxy from sidelink reception, or physics-inspired pseudo-label `Norm(B log2(1 + SNR)) * rho`.

Risks and fallback:

- Cellular measurements are partly V2N/V2I rather than pure V2V, so claims must say "public real V2X trace-driven validation", not self-built V2V SDR validation.
- QoS and PHY fields may have different sampling rates. The first processing script must resample with an explicit timestamp policy.
- If packet success cannot be reconstructed, start with throughput regression and correlation against datarate/jitter/delay.

## Dataset 2: BME v2xdatasets

Source pages:

- Official repository: <https://github.com/BMEAutomatedDrive/v2xdatasets>
- Dataset DOI cited by BME pages: <https://doi.org/10.5281/zenodo.8429962>
- BME Traffic Lab description: <https://traffic.bme.hu/2023/10/06/measurement-of-v2x-communication-on-the-hungarian-m0-motorway-using-pki-technology/>

Manual download plan:

1. Open the GitHub repository and follow its external dataset link, or open the DOI page.
2. Download the large measurement archive, reported by the source pages as multi-GB data.
3. Extract it under `data/raw/BME_v2xdatasets/`, preserving the original section, vehicle, and `Rx.json`/`Tx.json` structure.
4. Keep a note of the exact archive name, DOI page, and download date in a later `data/raw/BME_v2xdatasets/README.local.md`.

Expected files and fields:

| Expected source | Fields relevant to DQI/QoS |
|---|---|
| `Rx.json` | received CAM/DENM and RSU messages, packet timestamps, PHY parameters |
| `Tx.json` | transmitted awareness messages, packet timestamps |
| PHY layer fields | channel number, MCS, Rx power, Rx noise |
| protocol fields | GeoNetworking, BTP, ETSI ITS message type |
| CAM fields | vehicle position, speed, heading when present |

DQI use:

- SNR feature `gamma`: derive as `Rx power - Rx noise` when both are in dB-like units and units are confirmed.
- Signal-strength feature `xi`: Rx power.
- Bandwidth/resource feature `B`: channel number, MCS, and fixed ITS-G5 channel assumptions as resource proxies. If exact bandwidth is absent, record it as a proxy rather than a measured bandwidth.
- Channel coherence indicator `rho`: short-window packet reception stability, inter-arrival stability, speed change, and position-derived link stability.
- Primary target: packet success probability reconstructed by matching Tx and Rx messages across vehicles when IDs and timestamps permit.

Risks and fallback:

- The dataset is packet-message oriented and may not provide throughput directly.
- Matching Tx and Rx messages across vehicles may require careful timestamp tolerance and message ID validation.
- If cross-vehicle matching is unreliable, use packet reception density or Rx-power/noise physical pseudo-labels only as secondary evidence.

## Dataset 3: SEE-V2X

Source page:

- UCR project page with paper, code, and dataset links: <https://cisl.ucr.edu/SEE-V2X/>

Manual download plan:

1. Open the UCR SEE-V2X page.
2. Use the page's `Dataset` link, currently hosted through Google Drive according to the project page.
3. Download the archive manually if access is granted.
4. Extract it under `data/raw/SEE_V2X/`, preserving scenario names and trace categories.

Expected files and fields:

| Expected source | Fields relevant to DQI/QoS |
|---|---|
| application-layer network traces | throughput, latency, packet loss, jitter |
| C-V2X MAC traces | scheduling/resource-allocation behavior |
| USRP B210 captures | sidelink control information and lower-layer evidence |
| experiment metadata | indoor/outdoor setting, application scenario, packet size, priority, transmit pattern |
| GNSS fields where available | vehicle coordinates for application-emulation scenarios |

DQI use:

- Primary use is external C-V2X/USRP-related QoS validation and trace-driven QoS prediction support.
- If PHY signal-quality fields are not exposed, do not force it into the first DQI supervised training pipeline.
- Use throughput, latency, and packet loss as validation targets or downstream QoS metrics after Berlin/BME field mapping is stable.

Risks and fallback:

- This is a 2025 dataset and may require Google Drive access or permission.
- Field names and file formats must be audited after download.
- The paper revision should describe SEE-V2X as public real C-V2X trace evidence, not as the authors' own USRP testbed.

## Unified DQI Field Mapping Target

The first processed dataset should expose one row per `(dataset, scenario, link_id, channel_id, timestamp)` where possible:

| Unified field | Meaning | Berlin source | BME source | SEE-V2X source |
|---|---|---|---|---|
| `timestamp` | aligned sample time | parquet timestamp | packet timestamp | trace timestamp |
| `dataset` | source dataset name | constant | constant | constant |
| `scenario` | drive or experiment scenario | metadata | section/route | scenario directory/metadata |
| `link_id` | vehicle/link identifier | car/operator/link | Tx/Rx vehicle pair | participant pair |
| `channel_id` | candidate channel/resource | cell/frequency/sidelink resource | channel number | resource/scheduling ID if available |
| `snr_db` | SNR feature `gamma` | SNR | Rx power minus Rx noise | only if exposed |
| `rx_power_dbm` | signal-strength feature `xi` | RSSI/RSRP/Rx power | Rx power | only if exposed |
| `bandwidth_mhz` | bandwidth/resource feature `B` | bandwidth/RBs/fixed bandwidth | fixed ITS-G5/proxy | scenario/resource proxy |
| `cci` | channel coherence indicator `rho` | short-window stability plus speed | packet/link stability plus speed | optional stability proxy |
| `throughput_mbps` | QoS target | iperf datarate | derived packet rate if valid | application trace |
| `packet_success` | QoS target | sidelink PER proxy | Tx/Rx matched success | packet loss complement |
| `delay_ms` | QoS target | ping delay | optional message latency | latency trace |
| `jitter_ms` | QoS target | iperf jitter | optional inter-arrival jitter | jitter trace |

## Acquisition Priority

1. Berlin V2X first, because it already documents both PHY quality fields and QoS measurements in analysis-ready parquet files.
2. BME v2xdatasets second, because it is closer to ITS-G5 packet-level V2X and can support packet success reconstruction.
3. SEE-V2X third, because it is valuable for C-V2X and USRP-related evidence but may not expose the exact DQI input fields needed for the first supervised DQI training run.

