#!/usr/bin/env python

from clock_simulation import (
    SimulatedClock,
    SimulatedLatency,
    SimulatedStream,
    run_timebase_estimator,
    simulate_messages,
)
from timebase_estimator import (
    MICROSECOND,
    MILLISECOND,
    SECOND,
    Link,
    TimebaseEstimator,
)


def main() -> None:
    # Node 0 is the main controller, nodes 1 and 2 are coprocessors, and node 3
    # is a camera that only streams to node 1
    clocks = [
        SimulatedClock(0, 0.0, 2.0, 60 * SECOND, 0.0),
        SimulatedClock(-412_700 * MILLISECOND, 35.0, 8.0, 40 * SECOND, 0.3),
        SimulatedClock(1_234_500 * MILLISECOND, -48.0, 12.0, 55 * SECOND, 1.7),
        SimulatedClock(77_100 * MILLISECOND, 20.0, 15.0, 30 * SECOND, 4.0),
    ]
    streams = [
        SimulatedStream(0, 1, 100.0, 40 * MICROSECOND),
        SimulatedStream(1, 0, 100.0, 40 * MICROSECOND),
        SimulatedStream(0, 2, 50.0, 60 * MICROSECOND),
        SimulatedStream(2, 0, 50.0, 60 * MICROSECOND),
        SimulatedStream(1, 2, 20.0, 90 * MICROSECOND),
        SimulatedStream(2, 1, 20.0, 90 * MICROSECOND),
        SimulatedStream(3, 1, 60.0, 30 * MICROSECOND),
    ]
    duration = 10 * SECOND
    messages = simulate_messages(clocks, streams, SimulatedLatency(), duration, 1)

    # Each link keeps about one second of messages in each direction. The
    # camera's minimum latency is a guess, since one-way traffic can't
    # distinguish it from the clock offset.
    links = [
        Link(0, 1, 100, 100, 50 * MICROSECOND),
        Link(0, 2, 50, 50, 50 * MICROSECOND),
        Link(1, 2, 20, 20, 50 * MICROSECOND),
        Link(3, 1, 60, 0, 50 * MICROSECOND),
    ]
    estimator = TimebaseEstimator(len(clocks), links)

    run = run_timebase_estimator(
        estimator, clocks, messages, duration, 20 * MILLISECOND, 2 * SECOND
    )

    print(f"{run.updates} updates, {run.failures} solver failures")
    print("Error mapping each node's time onto node 0's clock:")
    for node in range(1, len(clocks)):
        error = run.errors[node]
        print(
            f"  node {node}: mean {error.mean / MICROSECOND:.1f} µs, "
            f"RMS {error.rms / MICROSECOND:.1f} µs, "
            f"max {error.max / MICROSECOND:.1f} µs"
        )
    print("Final drift of node 0's clock relative to each node's clock:")
    for node in range(1, len(clocks)):
        print(
            f"  node {node}: {run.final_drifts[node]:.1f} ppm "
            f"(true {run.true_final_drifts[node]:.1f} ppm)"
        )
    print("Minimum latency of each link:")
    for i, link in enumerate(links):
        print(f"  {link.a} ↔ {link.b}: {estimator.min_latency(i) / MICROSECOND:.1f} µs")


if __name__ == "__main__":
    main()
