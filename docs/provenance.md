# Source inventory

| Component | Source revision |
|---|---|
| Training and evaluation, archived primary evidence | e50d6adc7c6fa33a04a7a7ababb0a6d140cf1404 |
| Statistical engine and tests | 9d65b0f |
| Cross-dataset tables and analysis | cc71e2e678f28d73047c6b2cd6ec086a8e028946 |

The research snapshot adapts paths, output locations and seed selection, replaces Git-dependent reads with local intermediate files and adds compact verification. The training records omit host and machine-specific path fields. SHA256SUMS is a byte-integrity inventory. It does not certify historical training by itself.

## Collaboration and release records

See the [archive guide](collaboration/README.md) for counting rules and verification boundaries. The [file inventory](collaboration/artifact_provenance.csv) maps every research CSV to a source digest and transformation. Run python scripts/verify_provenance.py from the repository root with NumPy installed to verify the published inventory and recompute the supplementary estimates.
