import math
import random
from dataclasses import dataclass, field

from sleipnir.optimization import ExitStatus
from timebase_estimator import MICROSECOND, SECOND, TimebaseEstimator


@dataclass(frozen=True)
class SimulatedClock:
    """
    A simulated free-running clock.

    Attributes:
        offset: The local time at true time zero in nanoseconds.
        drift: The mean drift relative to true time in ppm.
        drift_amplitude: The amplitude of the sinusoidal drift variation (e.g.,
            from temperature) in ppm.
        drift_period: The period of the sinusoidal drift variation in
            nanoseconds.
        drift_phase: The phase of the sinusoidal drift variation in radians.
    """

    offset: int
    drift: float
    drift_amplitude: float
    drift_period: int
    drift_phase: float

    def local_time(self, time: int) -> int:
        """
        Returns the local time in nanoseconds at a true time.

        Args:
            time: The true time in nanoseconds.
        """
        # Local time is the integral of 1 + 1e-6 (d + A sin(2πt/P + φ))
        w = 2.0 * math.pi / self.drift_period
        drift_integral = self.drift * time + self.drift_amplitude / w * (
            math.cos(self.drift_phase) - math.cos(w * time + self.drift_phase)
        )
        return time + self.offset + round(1e-6 * drift_integral)


@dataclass(frozen=True)
class SimulatedStream:
    """
    A simulated one-way message stream between two nodes.

    Attributes:
        source: The node that sends the messages.
        destination: The node that receives the messages.
        rate: The send rate in Hz.
        min_latency: The true minimum latency in nanoseconds.
    """

    source: int
    destination: int
    rate: float
    min_latency: int


@dataclass(frozen=True)
class SimulatedMessage:
    """
    A simulated message.

    Attributes:
        arrival_time: The true time the message arrived in nanoseconds.
        source: The node that sent the message.
        destination: The node that received the message.
        send_time: The send time on the source's clock in nanoseconds.
        receive_time: The receive time on the destination's clock in
            nanoseconds.
    """

    arrival_time: int
    source: int
    destination: int
    send_time: int
    receive_time: int


@dataclass(frozen=True)
class SimulatedLatency:
    """
    Simulated network latency above each stream's minimum latency.

    Attributes:
        tail_mean: The mean of the exponentially distributed latency in
            nanoseconds.
        spike_probability: The probability of a latency spike.
        spike_min: The minimum extra latency of a spike in nanoseconds.
        spike_max: The maximum extra latency of a spike in nanoseconds.
    """

    tail_mean: int = 150 * MICROSECOND
    spike_probability: float = 0.02
    spike_min: int = 1_000 * MICROSECOND
    spike_max: int = 10_000 * MICROSECOND


def simulate_messages(
    clocks: list[SimulatedClock],
    streams: list[SimulatedStream],
    latency: SimulatedLatency,
    duration: int,
    seed: int,
) -> list[SimulatedMessage]:
    """
    Returns the messages sent by the streams over the duration, sorted by
    arrival time.

    Args:
        clocks: The node clocks.
        streams: The message streams.
        latency: The latency distribution.
        duration: The duration in nanoseconds.
        seed: The random number generator seed.
    """
    rng = random.Random(seed)
    messages = []

    for stream in streams:
        count = int(duration / SECOND * stream.rate)
        phase = rng.random()

        # Send at the stream's rate with scheduling jitter
        send_times = sorted(
            round((k + phase + rng.uniform(-0.2, 0.2)) / stream.rate * SECOND)
            for k in range(count)
        )

        for send_time in send_times:
            message_latency = stream.min_latency + round(
                rng.expovariate(1.0 / latency.tail_mean)
            )
            if rng.random() < latency.spike_probability:
                message_latency += round(
                    rng.uniform(latency.spike_min, latency.spike_max)
                )
            arrival_time = send_time + message_latency

            messages.append(
                SimulatedMessage(
                    arrival_time=arrival_time,
                    source=stream.source,
                    destination=stream.destination,
                    send_time=clocks[stream.source].local_time(send_time),
                    receive_time=clocks[stream.destination].local_time(arrival_time),
                )
            )

    messages.sort(key=lambda message: message.arrival_time)
    return messages


@dataclass
class TimebaseError:
    """
    Error statistics of a node's mapping onto node 0's clock in nanoseconds.

    Attributes:
        mean: The mean error.
        rms: The root mean square error.
        max: The maximum absolute error.
    """

    mean: int = 0
    rms: int = 0
    max: int = 0


@dataclass
class TimebaseEstimatorRun:
    """
    The result of running a TimebaseEstimator on simulated messages.

    Attributes:
        errors: The error of each node's mapping onto node 0's clock, evaluated
            at the node's current time after every update past the warmup.
        final_drifts: The estimated drift of node 0's clock relative to each
            node's clock at the end in ppm.
        true_final_drifts: The true drift of node 0's clock relative to each
            node's clock at the end in ppm.
        updates: The number of updates.
        failures: The number of updates where the solver failed.
    """

    errors: list[TimebaseError] = field(default_factory=list)
    final_drifts: list[float] = field(default_factory=list)
    true_final_drifts: list[float] = field(default_factory=list)
    updates: int = 0
    failures: int = 0


def run_timebase_estimator(
    estimator: TimebaseEstimator,
    clocks: list[SimulatedClock],
    messages: list[SimulatedMessage],
    duration: int,
    update_period: int,
    warmup: int,
) -> TimebaseEstimatorRun:
    """
    Feeds simulated messages to a TimebaseEstimator as they arrive and updates
    it at a fixed period.

    Args:
        estimator: The estimator.
        clocks: The node clocks.
        messages: The messages, sorted by arrival time.
        duration: The duration in nanoseconds.
        update_period: The time between updates in nanoseconds.
        warmup: The time before errors are recorded in nanoseconds.
    """
    run = TimebaseEstimatorRun(errors=[TimebaseError() for _ in clocks])
    error_sums = [0] * len(clocks)
    squared_error_sums = [0] * len(clocks)
    samples = 0

    next_message = 0
    num_updates = duration // update_period
    for update in range(1, num_updates + 1):
        time = update * update_period

        while (
            next_message < len(messages) and messages[next_message].arrival_time <= time
        ):
            message = messages[next_message]
            estimator.add_message(
                message.source,
                message.destination,
                message.send_time,
                message.receive_time,
            )
            next_message += 1

        run.updates += 1
        if estimator.update(clocks[0].local_time(time)) != ExitStatus.SUCCESS:
            run.failures += 1

        if time < warmup:
            continue

        samples += 1
        for node, clock in enumerate(clocks):
            error = estimator.to_reference(node, clock.local_time(time)) - clocks[
                0
            ].local_time(time)
            error_sums[node] += error
            squared_error_sums[node] += error * error
            run.errors[node].max = max(run.errors[node].max, abs(error))

    for node, stats in enumerate(run.errors):
        stats.mean = round(error_sums[node] / samples)
        stats.rms = round(math.sqrt(squared_error_sums[node] / samples))

    # The drift of node 0's clock relative to node i's clock at the last update
    # is dτ₀/dtᵢ − 1 = (1 + 1e-6 d₀(t))/(1 + 1e-6 dᵢ(t)) − 1
    end_time = num_updates * update_period

    def clock_drift(clock: SimulatedClock) -> float:
        return clock.drift + clock.drift_amplitude * math.sin(
            2.0 * math.pi * end_time / clock.drift_period + clock.drift_phase
        )

    for node, clock in enumerate(clocks):
        run.final_drifts.append(estimator.drift(node))
        run.true_final_drifts.append(
            1e6
            * (
                (1.0 + 1e-6 * clock_drift(clocks[0]))
                / (1.0 + 1e-6 * clock_drift(clock))
                - 1.0
            )
        )

    return run
