# Folded-head audit

The GGUF graph has no output bias. Its positive RMSNorm denominator is common
to every vocabulary row, and the explicit continuous head and folded
`g_j^T h` argmax agreed on 96/96 train/validation positions. The new-method
test split was not opened.
