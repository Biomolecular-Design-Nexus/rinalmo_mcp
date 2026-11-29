# RiNALMo MCP — fine-tuned checkpoints

Installed 2026-11-29 into `<rinalmo_mcp>/weights/` (13 GB), from the official
Zenodo release [record 15043668](https://zenodo.org/records/15043668) linked
by the upstream RiNALMo README.

Downloaded with `wget`. Note that `curl` is refused by Zenodo's edge from this
network with `403 ... unusual traffic from your network`, while `wget` gets
`200 OK` — if a download script fails here, try `wget` before assuming the
host is blocked.

## Files

| File | Size | Task slot |
|------|------|-----------|
| `rinalmo_giga_ss_bprna_ft.pt` | 2.60 GB | `RINALMO_SS_CHECKPOINT` |
| `rinalmo_giga_ncrna_class_0_noise_ft.pt` | 2.61 GB | `RINALMO_NCRNA_CHECKPOINT` |
| `rinalmo_giga_splice_donor_ft.pt` | 2.60 GB | `RINALMO_SPLICE_DONOR_CHECKPOINT` |
| `rinalmo_giga_splice_acceptor_ft.pt` | 2.60 GB | `RINALMO_SPLICE_ACCEPTOR_CHECKPOINT` |
| `rinalmo_giga_mrl_ft.pt` | 2.60 GB | `RINALMO_RIBOSOME_LOADING_CHECKPOINT` |

All five paths are set in the `env` block of the `rinalmo` entry in
`~/.claude.json`. `weights/` sits inside the install root, so the existing
path containment covers it with no `RINALMO_ALLOWED_ROOTS` change.

## Verified

Through MCP `tools/call` on a yeast tRNA-Phe (76 nt), `use_mock=False`:

| Tool | Time | Output |
|------|------|--------|
| `predict_secondary_structure` | 32 s | contact matrix, incl. a 1-72 pair (acceptor stem) |
| `classify_rna_sequences` task=`ncrna` | 25 s | class index 4, p~1.0 |
| `classify_rna_sequences` task=`splice_site` | 16 s | binary prediction 0 |
| `classify_rna_sequences` task=`ribosome_loading` | 7 s | regression value 4.561 |

These confirm the checkpoints load and each head returns correctly shaped
output. A tRNA is not a meaningful input for the splice-site or
ribosome-loading models, so the values themselves carry no biological
reading.

## Not available

- **Expression / translation efficiency.** The Zenodo record holds 18 files
  and none is an expression head, so `RINALMO_EXPRESSION_CHECKPOINT` cannot
  be satisfied from the official release. That task will keep failing with
  `No fine-tuned checkpoint configured for expression`.
- **ncRNA class names.** The head has 88 classes
  (`train_ncrna_classification.py --n_classes` default 88) and
  `classify_rna_sequences` treats the class map as optional, falling back to
  `class_0 ... class_87`. No class-map JSON ships with the MCP or the Zenodo
  record, so index to family-name resolution needs the label ordering of the
  dataset the head was trained on. None was invented here.

## Alternative secondary-structure heads

The release also carries nine family-specific archiveII heads (5S, 16S, 23S,
tRNA, tmRNA, RNaseP, SRP, telomerase, group I intron), 2.60 GB each, not
downloaded. The general bpRNA head was chosen because the MCP exposes a
single `RINALMO_SS_CHECKPOINT` slot. To use a family-specific one, download
it into `weights/` and repoint that variable:

```bash
wget -O <rinalmo_mcp>/weights/rinalmo_giga_ss_archiveII-tRNA_ft.pt \
  "https://zenodo.org/records/15043668/files/rinalmo_giga_ss_archiveII-tRNA_ft.pt?download=1"
```
