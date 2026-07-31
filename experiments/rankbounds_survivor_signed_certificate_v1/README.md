# Survivor signed certificate experiment

This isolated experiment corrects the deployment evidence contract of the
folded-MIPS pilot.  It evaluates only continuous dequantized-Q8,
final-selected-expert-down, full-vocabulary greedy-token certification.

The deployable path receives `h0`, selected expert IDs, routing weights,
captured down inputs, static factor cores, and outward proof metadata.  Exact
`full_hidden`, `correction_hidden`, target logits, and target labels are kept in
a separate post-hoc audit path and can never issue a Grade-B2 certificate.

See `REPORT.md` for results and `MATHEMATICAL_CONTRACT.md` for the proof
contract.

The genuine validation result is negative. Both evaluated true expert-side
bases, at ranks 0, 4, 8, 16, and 32, left all 248,319 competitors unresolved
on all 32 validation positions. The revised continuation gate therefore
failed and every survivor-only refinement remained explicitly not run. The
test split was not opened.

The experiment also records five uncompleted protocol items in
`PROTOCOL_LIMITATIONS_AUDIT.md`. Consequently the conservative primary verdict
is `SCIENTIFICALLY BLOCKED`, while the measured hidden-side coarse screen is
separately classified as mathematically/economically ineffective.
