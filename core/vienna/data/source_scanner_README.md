# 📡 Scanner Measurement Data (LTE & 5G)

This folder contains **post-processed scanner-based drive-test measurements** collected across Vienna using professional radio-frequency (RF) scanning equipment.
The data provide high-resolution, network-side observations for Long Term Evolution (LTE) and fifth-generation New Radio (5G~NR).

---

## 🧭 Coordinate system

- **System:** WGS~84
- **EPSG:** 4326

---

## 📋 Measurement overview

### LTE

- **Reference signals:** Cell-specific reference signals (CRS)
- **Detections:** Multiple cells per snapshot
- **Columns:**
  `measurement_id`, `time`, `latitude`, `longitude`,
  `rsrp`, `rsrq`, `rssi`, `cinr`,
  `operator`, `frequency`, `channel_number`, `pci`,
  `cell_id`, `enb_id`, `sector_id`

- **Identifier semantics:**
  LTE cell metadata can be merged **directly via `cell_id`**, which is network-reported and stable.

---

### 5G~NR (scanner)

- **Reference signals:** Synchronization signal block (SSB)
- **Detections:** Multiple physical cell identifiers (PCIs) and beams per snapshot
- **Columns:**
  `measurement_id`, `time`, `latitude`, `longitude`,
  `beam_index`,
  `rsrp`, `rsrq`, `rssi`, `sinr`,
  `operator`, `frequency`, `channel_number`, `pci`,
  `cell_id`, `gnb_id`, `sector_id`,
  `cell_id_dummy`, `gnb_id_dummy`

#### Auxiliary identifiers (5G~NR only)

In non-standalone (NSA) deployments, physical NR cell identifiers are not reliably exposed by all systems.
Dataset-internal identifiers are therefore provided where reliable estimates are available:

- `cell_id_dummy`: inferred NR cell instance
- `gnb_id_dummy`: inferred base-station grouping (gNodeB, gNB)

Estimated 5G~NR cell metadata (and dummy IDs) are **only available for operator “A”**.
For other operators or unmatched measurements, dummy identifiers are `NULL`.

---

## 📝 Notes

- All timestamps are stored as `datetime64[ns]` in **Coordinated Universal Time (UTC)**.
- Scanner measurements are snapshot-based; a single `measurement_id` may contain multiple detected cells and/or beams.
- All signal metrics are logarithmic (dBm, dB).
- **Signal-quality ratio convention:** `cinr` is reported **only for LTE scanner measurements**. All other signal-quality ratios in this repository (including 5G~NR scanner and handset logs) are reported as **`sinr`**.

---

## 📄 License

This folder contains dataset documentation and measurement data that are released under  
**Creative Commons Attribution 4.0 International (CC BY 4.0)**. See the repository root for the full licensing statement and citation instructions.
