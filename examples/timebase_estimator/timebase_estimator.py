from collections import deque
from dataclasses import dataclass

from sleipnir.autodiff import Real
from sleipnir.optimization import ExitStatus, Problem

# Times are integers in nanoseconds, like time.monotonic_ns(). These are the
# nanoseconds in each unit.
MICROSECOND = 1_000
MILLISECOND = 1_000_000
SECOND = 1_000_000_000


@dataclass(frozen=True)
class Link:
    """
    A network link between two nodes.

    Attributes:
        a: The first node.
        b: The second node.
        a_to_b_capacity: The number of most recent a → b messages to estimate
            from.
        b_to_a_capacity: The number of most recent b → a messages to estimate
            from.
        nominal_min_latency: The expected minimum one-way latency in
            nanoseconds.
    """

    a: int
    b: int
    a_to_b_capacity: int
    b_to_a_capacity: int
    nominal_min_latency: int


@dataclass(frozen=True)
class TimebaseEstimatorConfig:
    """
    TimebaseEstimator tuning.

    Attributes:
        latency_tail_mean: Mean latency above the link's minimum latency in
            nanoseconds.
        offset_stddev: Standard deviation of the offset change between updates
            in nanoseconds.
        drift_stddev: Standard deviation of the drift change between updates in
            ppm.
        min_latency_stddev: Standard deviation of the minimum latency around its
            nominal value in nanoseconds.
        max_drift: Maximum drift between any node's clock and node 0's clock in
            ppm.
    """

    latency_tail_mean: int = 150 * MICROSECOND
    offset_stddev: int = 50 * MICROSECOND
    drift_stddev: float = 5.0
    min_latency_stddev: int = 100 * MICROSECOND
    max_drift: float = 500.0


class _MessageSlots:
    """Per-message parameters for one direction of a link."""

    def __init__(
        self, problem: Problem, source: int, destination: int, link: int, capacity: int
    ) -> None:
        self.source = source
        self.destination = destination
        self.link = link
        self.capacity = capacity
        self.messages: deque[tuple[int, int]] = deque(maxlen=capacity)

        # 1e6 (r + θ̄_destination − s − θ̄_source) in µs
        self.offset = problem.real_parameter(capacity)

        # s − source anchor in seconds
        self.send_time = problem.real_parameter(capacity)

        # r − destination anchor in seconds
        self.receive_time = problem.real_parameter(capacity)

        # 1 for a slot holding a message, 0 for an empty slot
        self.weight = problem.real_parameter(capacity)


class TimebaseEstimator:
    """
    This class estimates the map from each node's local clock to node 0's clock
    from timestamped network messages between nodes.

    A message sent at local time s on its source and received at local time r on
    its destination took at least the link's minimum latency to arrive, so once
    both times are mapped onto node 0's clock, their difference bounds the
    clock offset between the two nodes. Every update finds each node's offset
    and drift relative to node 0 over a sliding window of recent messages, along
    with each link's minimum latency.

    Links with traffic in both directions determine the offset under the
    assumption that both directions have the same minimum latency. Links with
    traffic in one direction can't distinguish offset from latency, so they rely
    on Link.nominal_min_latency, and its error becomes offset error.
    """

    def __init__(
        self,
        num_nodes: int,
        links: list[Link],
        config: TimebaseEstimatorConfig | None = None,
    ) -> None:
        """
        Constructs a TimebaseEstimator.

        Args:
            num_nodes: The number of nodes, including node 0.
            links: The network links between nodes. Every node must be
                connected to node 0 through links.
            config: The estimator tuning. Defaults to TimebaseEstimatorConfig().
        """
        if config is None:
            config = TimebaseEstimatorConfig()

        self.__problem = Problem()

        # Offset correction at each node's anchor in µs (node 0 excluded)
        self.__offset_correction_var = self.__problem.real_decision_variable(
            num_nodes - 1
        )

        # Drift in ppm (node 0 excluded)
        self.__drift_var = self.__problem.real_decision_variable(num_nodes - 1)

        # Previous update's drift in ppm (node 0 excluded)
        self.__prev_drift = self.__problem.real_parameter(num_nodes - 1)

        # Minimum latency of each link in µs
        self.__min_latency_var = self.__problem.real_decision_variable(len(links))

        self.__slots: list[_MessageSlots] = []

        # Coarse offset from local time to node 0's time in ns
        self.__coarse_offset = [0] * num_nodes

        # Local time each node's offset correction applies at in ns
        self.__anchor = [0] * num_nodes

        self.__initialized = [False] * num_nodes
        self.__initialized[0] = True

        # Estimates from the last update, indexed by node or link, with times in
        # ns
        self.__offset_correction = [0] * num_nodes
        self.__drift = [0.0] * num_nodes
        self.__min_latency = [link.nominal_min_latency for link in links]

        def correction(node: int, time_from_anchor: Real) -> Real:
            """
            Maps node's local time t to node 0's clock, relative to the coarse
            offset, in µs:

              1e6 (τ₀(t) − t − θ̄) = δθ + ω (t − c)

            where δθ is the offset correction, ω is the drift, and c is the
            anchor. Node 0 is the reference, so its correction is zero.
            """
            if node == 0:
                return Real(0.0)
            return (
                self.__offset_correction_var[node - 1]
                + self.__drift_var[node - 1] * time_from_anchor
            )

        J = Real(0.0)

        for link_index, link in enumerate(links):
            for source, destination, capacity in (
                (link.a, link.b, link.a_to_b_capacity),
                (link.b, link.a, link.b_to_a_capacity),
            ):
                if capacity == 0:
                    continue

                slots = _MessageSlots(
                    self.__problem, source, destination, link_index, capacity
                )
                self.__slots.append(slots)

                for k in range(capacity):
                    # The latency beyond the link's minimum latency, which is
                    # the receive time minus the send time on node 0's clock
                    # minus the minimum latency
                    excess_latency = (
                        slots.offset[k]
                        + correction(destination, slots.receive_time[k])
                        - correction(source, slots.send_time[k])
                        - self.__min_latency_var[link_index]
                    )
                    self.__problem.subject_to(excess_latency >= 0.0)

                    # Negative log-likelihood of exponentially distributed
                    # excess latency
                    J += (
                        slots.weight[k]
                        * excess_latency
                        / (config.latency_tail_mean / MICROSECOND)
                    )

            # Prior on the minimum latency
            nominal = link.nominal_min_latency / MICROSECOND
            latency_error = self.__min_latency_var[link_index] - nominal
            J += (
                latency_error
                * latency_error
                / (config.min_latency_stddev / MICROSECOND) ** 2
            )
            self.__problem.subject_to(self.__min_latency_var[link_index] >= 0.0)
            self.__min_latency_var[link_index].set_value(nominal)

        # Arrival cost on the change since the previous update. Each update
        # moves the offset correction into the coarse offset, so the predicted
        # correction is zero.
        for i in range(num_nodes - 1):
            J += (
                self.__offset_correction_var[i]
                * self.__offset_correction_var[i]
                / (config.offset_stddev / MICROSECOND) ** 2
            )

            drift_change = self.__drift_var[i] - self.__prev_drift[i]
            J += drift_change * drift_change / config.drift_stddev**2

            self.__problem.subject_to(-config.max_drift <= self.__drift_var[i])
            self.__problem.subject_to(self.__drift_var[i] <= config.max_drift)

        self.__problem.minimize(J)

    def add_message(
        self, source: int, destination: int, send_time: int, receive_time: int
    ) -> None:
        """
        Records a message.

        Args:
            source: The node that sent the message.
            destination: The node that received the message.
            send_time: The send time on the source's clock in nanoseconds.
            receive_time: The receive time on the destination's clock in
                nanoseconds.
        Raises:
            ValueError: No link connects source and destination.
        """
        for slots in self.__slots:
            if slots.source != source or slots.destination != destination:
                continue

            # The first message between a connected node and an unconnected
            # node sets the unconnected node's coarse offset as if the message
            # had no latency
            if self.__initialized[source] and not self.__initialized[destination]:
                self.__coarse_offset[destination] = (
                    send_time - receive_time
                ) + self.__coarse_offset[source]
                self.__anchor[destination] = receive_time
                self.__initialized[destination] = True
            elif not self.__initialized[source] and self.__initialized[destination]:
                self.__coarse_offset[source] = (
                    receive_time - send_time
                ) + self.__coarse_offset[destination]
                self.__anchor[source] = send_time
                self.__initialized[source] = True

            slots.messages.append((send_time, receive_time))
            return

        raise ValueError("No link from source to destination.")

    def update(self, reference_time: int) -> ExitStatus:
        """
        Updates the estimate from the recorded messages.

        Args:
            reference_time: The current time on node 0's clock in
                nanoseconds.
        Returns:
            The solver's exit status.
        """
        # Move each node's anchor to the present and fold the offset correction
        # there into the coarse offset. This keeps the decision variables near
        # zero and the send and receive times near the anchors, so the problem
        # stays well-scaled no matter how far apart the clocks are.
        for i in range(1, len(self.__initialized)):
            if not self.__initialized[i]:
                continue

            # The node's current local time solves
            # to_reference(i, t) = reference_time. The offset barely changes
            # with t, so evaluating it at the coarse guess is accurate to well
            # under a nanosecond.
            guess = reference_time - self.__coarse_offset[i]
            local_time = reference_time - (self.to_reference(i, guess) - guess)
            self.__coarse_offset[i] = self.to_reference(i, local_time) - local_time
            self.__anchor[i] = local_time
            self.__offset_correction[i] = 0

            self.__offset_correction_var[i - 1].set_value(0.0)
            self.__prev_drift[i - 1].set_value(self.__drift[i])

        for slots in self.__slots:
            # Messages are only informative once both nodes are connected to
            # node 0
            active = (
                self.__initialized[slots.source]
                and self.__initialized[slots.destination]
            )
            coarse_offset_difference = (
                self.__coarse_offset[slots.destination]
                - self.__coarse_offset[slots.source]
            )

            for k in range(slots.capacity):
                if active and k < len(slots.messages):
                    send_time, receive_time = slots.messages[k]
                    slots.offset[k].set_value(
                        ((receive_time - send_time) + coarse_offset_difference)
                        / MICROSECOND
                    )
                    slots.send_time[k].set_value(
                        (send_time - self.__anchor[slots.source]) / SECOND
                    )
                    slots.receive_time[k].set_value(
                        (receive_time - self.__anchor[slots.destination]) / SECOND
                    )
                    slots.weight[k].set_value(1.0)
                else:
                    # An empty slot's constraint is far from active and has no
                    # cost
                    slots.offset[k].set_value(1e6)
                    slots.send_time[k].set_value(0.0)
                    slots.receive_time[k].set_value(0.0)
                    slots.weight[k].set_value(0.0)

        status = self.__problem.solve()

        for i in range(1, len(self.__initialized)):
            self.__offset_correction[i] = round(
                self.__offset_correction_var.value(i - 1) * MICROSECOND
            )
            self.__drift[i] = self.__drift_var.value(i - 1)
        for link in range(len(self.__min_latency)):
            self.__min_latency[link] = round(
                self.__min_latency_var.value(link) * MICROSECOND
            )

        return status

    def is_initialized(self, node: int) -> bool:
        """
        Returns true if node has been connected to node 0 by messages.

        Args:
            node: The node.
        """
        return self.__initialized[node]

    def to_reference(self, node: int, local_time: int) -> int:
        """
        Maps a time on a node's clock onto node 0's clock.

        Args:
            node: The node.
            local_time: The time on the node's clock in nanoseconds.
        Returns:
            The time on node 0's clock in nanoseconds.
        """
        return (
            local_time
            + self.__coarse_offset[node]
            + self.__offset_correction[node]
            + round(1e-6 * self.__drift[node] * (local_time - self.__anchor[node]))
        )

    def drift(self, node: int) -> float:
        """
        Returns the drift of node 0's clock relative to a node's clock in ppm.

        Args:
            node: The node.
        """
        return self.__drift[node]

    def min_latency(self, link: int) -> int:
        """
        Returns the estimated minimum latency of a link in nanoseconds.

        Args:
            link: The index of the link in the constructor's list of links.
        """
        return self.__min_latency[link]
