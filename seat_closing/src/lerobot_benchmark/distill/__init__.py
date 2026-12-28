"""DAgger distillation of the deployed vision policy (DiT) into a privileged-state TCP7 teacher.

The teacher is a `tcp_state_teacher` checkpoint of the vendored toilet_seat_rl project (Agent(96 -> 7)), so its
`tcp_ppo.py` can start from it and anchor to it. See docs/notes/distill.md.
"""
