import pytest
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

clocks = [
    SimulatedClock(0, 0.0, 2.0, 60 * SECOND, 0.0),
    SimulatedClock(-412_700 * MILLISECOND, 35.0, 8.0, 40 * SECOND, 0.3),
    SimulatedClock(1_234_500 * MILLISECOND, -48.0, 12.0, 55 * SECOND, 1.7),
]
duration = 10 * SECOND
update_period = 20 * MILLISECOND
warmup = 2 * SECOND


def test_timebase_estimator_two_way_links() -> None:
    streams = [
        SimulatedStream(0, 1, 100.0, 40 * MICROSECOND),
        SimulatedStream(1, 0, 100.0, 40 * MICROSECOND),
        SimulatedStream(0, 2, 50.0, 60 * MICROSECOND),
        SimulatedStream(2, 0, 50.0, 60 * MICROSECOND),
        SimulatedStream(1, 2, 20.0, 90 * MICROSECOND),
        SimulatedStream(2, 1, 20.0, 90 * MICROSECOND),
    ]
    messages = simulate_messages(clocks, streams, SimulatedLatency(), duration, 1)

    links = [
        Link(0, 1, 100, 100, 50 * MICROSECOND),
        Link(0, 2, 50, 50, 50 * MICROSECOND),
        Link(1, 2, 20, 20, 50 * MICROSECOND),
    ]
    estimator = TimebaseEstimator(len(clocks), links)

    run = run_timebase_estimator(
        estimator, clocks, messages, duration, update_period, warmup
    )

    assert run.failures == 0
    for node in range(1, len(clocks)):
        assert run.errors[node].rms < 10 * MICROSECOND
        assert run.errors[node].max < 40 * MICROSECOND
    for link in range(len(links)):
        assert (
            estimator.min_latency(link)
            > streams[2 * link].min_latency - 5 * MICROSECOND
        )
        assert (
            estimator.min_latency(link)
            < streams[2 * link].min_latency + 15 * MICROSECOND
        )


def test_timebase_estimator_one_way_link() -> None:
    streams = [
        SimulatedStream(0, 1, 100.0, 40 * MICROSECOND),
        SimulatedStream(1, 0, 100.0, 40 * MICROSECOND),
        SimulatedStream(2, 1, 60.0, 30 * MICROSECOND),
    ]
    messages = simulate_messages(clocks, streams, SimulatedLatency(), duration, 2)

    # Node 2's offset relies on the nominal minimum latency, so its error is the
    # nominal minimum latency's error plus the estimation error
    latency_error = 20 * MICROSECOND
    links = [
        Link(0, 1, 100, 100, 50 * MICROSECOND),
        Link(2, 1, 60, 0, streams[2].min_latency + latency_error),
    ]
    estimator = TimebaseEstimator(len(clocks), links)

    run = run_timebase_estimator(
        estimator, clocks, messages, duration, update_period, warmup
    )

    assert run.failures == 0
    assert run.errors[1].rms < 10 * MICROSECOND
    assert run.errors[2].mean < -latency_error + 10 * MICROSECOND
    assert run.errors[2].mean > -latency_error - 10 * MICROSECOND


def test_timebase_estimator_latency_spikes() -> None:
    streams = [
        SimulatedStream(0, 1, 100.0, 40 * MICROSECOND),
        SimulatedStream(1, 0, 100.0, 40 * MICROSECOND),
        SimulatedStream(0, 2, 50.0, 60 * MICROSECOND),
        SimulatedStream(2, 0, 50.0, 60 * MICROSECOND),
    ]
    messages = simulate_messages(
        clocks,
        streams,
        SimulatedLatency(tail_mean=150 * MICROSECOND, spike_probability=0.3),
        duration,
        3,
    )

    links = [
        Link(0, 1, 100, 100, 50 * MICROSECOND),
        Link(0, 2, 50, 50, 50 * MICROSECOND),
    ]
    estimator = TimebaseEstimator(len(clocks), links)

    run = run_timebase_estimator(
        estimator, clocks, messages, duration, update_period, warmup
    )

    assert run.failures == 0
    for node in range(1, len(clocks)):
        assert run.errors[node].rms < 15 * MICROSECOND
        assert run.errors[node].max < 60 * MICROSECOND


def test_timebase_estimator_message_without_link() -> None:
    links = [Link(0, 1, 10, 0, 50 * MICROSECOND)]
    estimator = TimebaseEstimator(2, links)

    with pytest.raises(ValueError):
        estimator.add_message(1, 0, 0, 0)
