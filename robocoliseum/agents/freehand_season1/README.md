# Freehand_1215_AutoFrame

Streamlined geometry-and-physics FreeHand robot harness built on a zero-magic-float URDF + multi-view stereo spine:

- Multi-view ray-carved 3D hull geometry (`cad.measure`) with minor-axis gripper jaw alignment (`grasp_yaw_rad`).
- Rigid flange-bound distal frame (`frame="held"`, `calibrate_held_tip`) shared across kinematics, motion preview, and 3D collision envelopes.
- Contact-aware SE(3) execution (`contact=True`), Jacobian-scaled compliant yield with elastic unload and 4-direction tangent recentering, impulse strike mode (`touch_probe(..., impulse=True)`), and slip/wedge proprioceptive watchdogs.
- Native runtime `detailed_instruction` task-card injection and pluggable `portal` / `curobo` obstacle-avoidance planning.
