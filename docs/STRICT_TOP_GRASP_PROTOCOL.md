# Strict top-camera grasp protocol

**Deferred on 2026-11-15 by user instruction.** Do not launch this ablation as
the current main task. Use [the fixed dual-camera protocol](DUAL_CAMERA_PROTOCOL.md).
The descriptions below document the earlier experiment, not the current path.

This ablation compares the two requested Agent modes under the same sensor
contract:

```text
pre-contact grasp decision:       top RGB-D only
post-contact reconstruction:      top + wrist_right
left wrist:                       manipulation only
```

The words “pre-contact” and “post-contact” describe camera routing, not a
separate hand-coded localization method. The Agent still chooses the grasp in
both `code-as-policies` and `direct-agent`; local IK, collision checks, contact
and lift registration are execution guards. A camera image is hidden from the
Agent if it is outside the declared contract.

After the top-only grasp decision has been made, the right wrist is parked and
one synchronized right-wrist reference is recorded for the held reconstruction
stream. This record is not used to choose the grasp. Subsequent held views must
pass independent RGB/RGB-D registration before they count toward reconstruction
or grasp success. A failure named `lift_registration_recovery_exhausted`
therefore means “the object was not independently registered after closing,”
not “the Agent failed to localize the tabletop object.”

The output manifest must contain `grasp_cameras=["top"]`,
`reconstruction_cameras=["top", "wrist_right"]`, and the chosen policy. Runs
with `candidate` or with the default all-camera grasp contract are infrastructure
or historical comparisons and are excluded from the strict policy table.
