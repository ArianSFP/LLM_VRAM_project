# Frozen Test Attempt

The validation gate passed and the operating point was frozen and authorized. The one-shot controller then recorded the test-open claim before invoking the runner, as designed.

The runner failed while importing the authenticated source cascade because Python resolved the bare module name `progressive_direct_d` to the WORK_DIR module, which does not export the source symbol `DirectDContainmentError`. This occurred before the test loader was installed or called. Consequently, zero test sequences, positions, logits, or proof inputs were materialized and no held-out result is reported.

The claim remains consumed. The experiment does not bypass or reset the one-shot guard.
