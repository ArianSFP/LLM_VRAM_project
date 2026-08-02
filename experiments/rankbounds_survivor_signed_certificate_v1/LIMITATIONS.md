# Limitations

The current protocol-compliance audit is recorded in
`PROTOCOL_LIMITATIONS_AUDIT.md` and
`artifacts/protocol_limitations_audit.csv`. Entries there are explicitly
`not_evaluated` or `not_independently_rerun`; they are not negative results and
cannot authorize opening the test split.

- Evidence is continuous dequantized-Q8 Grade B2, never authoritative dynamic-Q8 Grade C.
- Only final selected routed-expert down residuals are uncertain.
- The validation corpus contains 32 positions from four whole sequences.
- Static full-candidate databases are projected from measured candidate-major pilots.
- Search indices and CPU/GPU repair or scheduling are intentionally absent.
- A token proof does not certify hidden, recurrent, or KV state.
- Unresolved positions remain uncertified; no unavailable value is replaced by zero.
- Recursive repository enumeration encountered nine pre-existing inaccessible
  pytest-cache directories. Accessible file-content manifests are retained,
  but the strict isolation verifier correctly fails closed on these errors.
- A transient non-`-B` audit import created 16 new bytecode files inside two
  source experiments. Every path was absent from the before manifest and was
  removed after timestamp/inventory checks; final content hashes are audited,
  but the transient outside-WORK_DIR write is recorded as a protocol incident.
