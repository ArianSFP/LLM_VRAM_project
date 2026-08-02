# Mathematical contract

For selected expert `e` in layer `l`, the directional row is `D = R^T q`, where `q` is the routed-aggregate margin adjoint before route weighting. The signed local effect is `delta_m = w * D^T x_down`, using authenticated captured materialized selected `x_down`. The identity `q_selected = w * q_aggregate` must hold bit-exactly, and the route weight is applied exactly once.
