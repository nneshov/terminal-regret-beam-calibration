# Independent raw Vienna preprocessing check

On 8 December 2026, an independent local run of `workflow.py prepare-vienna` used the original `scanner_data_5g.csv` with SHA-256 `a8afb7aa81eaf622d93ba0f7e6e83edfc4c484445834690470c1667df53b0883`. The command reconstructed all nine supplied prepared partitions. The attached result contains 126 array comparisons, 1,103,692 elements and absolute tolerance 1e-10. This is a reproduction of existing data construction, not a new independent measurement or model validation.

The full source ZIP was unavailable from the Zenodo endpoint during that run; the hash-matched original scanner CSV was already available locally. The source bytes and preparation rules are specified in `historical/encore6g_sensors_stage2/data/preparation_metadata.json`.
