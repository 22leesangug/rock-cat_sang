"""Learned stand-ins for the simulator: a surrogate (design -> curve) and a world model
(design, current curve, edit -> next curve). Both are trained on real openMotor data and are
only ever used to train / pre-screen; every reported result is evaluated on the real simulator."""
