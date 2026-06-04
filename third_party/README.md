# Third-party Dependencies

This directory contains the SCIP and PySCIPOpt forks used by the
reward-aware branching pipeline.

## SCIP

`scip-v601-rb` extends SCIP 6.0.1 with solver-side support for evaluating
branching actions by their immediate effect on child-node lower bounds. This
makes it possible to attach reward signals to branching decisions without
turning reward computation into a separate offline approximation problem.

The fork supports multiple reward-evaluation paths used in different parts of
the pipeline:

- active evaluation through the same branching path used at inference time;
- isolated probing for reward computation without mutating the active LP state;
- persistent probing for cheaper repeated reward evaluations at a node;
- reward-aware variants of classical branching behavior, especially relpscost.

At a high level, this turns SCIP from a solver that only executes branching
rules into a solver that can also expose supervised reward information for
branching decisions.

## PySCIPOpt

`pyscipopt-v149-rb` exposes the modified SCIP functionality to Python. It
provides the hooks needed by trajectory collection, learned-policy evaluation,
and auxiliary-action generation.

The Python layer adds access to reward-aware branching operations, classical
policy helpers, and the solver state needed to build multi-policy branching
trajectories. It also adapts PySCIPOpt 1.4.9 to the SCIP 6.0.1 interface used by
this project.

Together, the two forks form the low-level interface between SCIP search and the
learning pipeline.
