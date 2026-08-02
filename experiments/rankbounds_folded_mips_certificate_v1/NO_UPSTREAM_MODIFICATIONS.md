# No upstream modifications

This experiment treats both source experiments and the authoritative GGUF as
immutable, read-only inputs. All new code, tables, plots, databases,
checkpoints, caches, and temporary files are confined to:

`C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_folded_mips_certificate_v1`

The `provenance/*_before.json` and `provenance/*_after.json` manifests bind
every accessible file outside that directory by SHA-256. Empty inaccessible
pytest/temp directory entries are recorded separately and checked by metadata;
they contain no files according to recursive `cmd /s` enumeration.

The model is opened only through read-only GGUF/memmap readers. The complete
GGUF is not copied. Source experiments are never regenerated, formatted, or
used as output locations.

