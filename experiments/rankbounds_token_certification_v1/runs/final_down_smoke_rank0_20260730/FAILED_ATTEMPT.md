# Failed attempt

This first genuine rank-0 final-down smoke was terminated by the external
600-second command timeout before a scientific result was written.

- The authenticated trace and model verification completed.
- `basis_training.json` and `resolved_config.json` were written.
- The unembedding row-norm cache completed, but the original implementation
  then treated a very large coordinate-certificate blocker set one token at a
  time.
- No `summary.json`, certification row, or evidence claim was produced.
- No Python child process remained after timeout.

The successor implementation vectorizes Q8 row norms and coordinate pairwise
bounds in bounded contiguous chunks, and uses the target kernel's reconstructed
dynamic-Q8 activation rather than the raw captured F32 activation.
