import numpy as np
import pandas as pd

class MultiPathSimulation:
    def __init__(self, steps=170, mean_arrival=70, burstiness=0.5, seed=42):
        self.steps = steps
        self.mean_arrival = mean_arrival
        self.burstiness = burstiness
        np.random.seed(seed)

        # Equal baseline propagation delays & comparable capacities (No fixed fast/slow path)
        self.base_latencies = [16.0, 17.0, 18.0]
        self.capacities = [100, 100, 100]

    def run(
        self,
        strategy="Adaptive ML Routing",
        inject_path=None,
        inject_start=40,
        inject_end=80,
        inject_delay=45.0,
    ):
        records = []
        event_logs = []

        # Unbiased Q-table initialization (Agent has zero prior bias toward any path)
        q_values = np.array([-20.0, -20.0, -20.0])
        alpha = 0.50        # Fast adaptation on active path
        probe_alpha = 0.30  # Responsive telemetry probing on alternate paths

        prev_path = None
        total_switches = 0

        if inject_path is not None:
            event_logs.append({
                "Step": inject_start,
                "Type": "⚠️ CONGESTION INJECTED",
                "Details": f"User injected +{inject_delay:.0f} ms congestion on Path {inject_path} (Steps {inject_start} to {inject_end})"
            })

        # Phase shifts so different paths naturally become fastest at different intervals
        phase_shifts = [0.0, 2.1, 4.2]

        for step in range(self.steps):
            # Generate arrival traffic with sinusoidal burstiness
            burst_wave = 1.0 + self.burstiness * np.sin(2 * np.pi * step / 50.0)
            arrivals = max(10, int(np.random.poisson(self.mean_arrival * burst_wave)))

            # Calculate dynamic path latencies with shifting background cross-traffic
            path_latencies = []
            for p in range(3):
                # Dynamic background traffic wave unique to each path
                cross_traffic = 14.0 * (1.0 + np.sin(2 * np.pi * step / 75.0 + phase_shifts[p]))
                load_factor = (arrivals / self.capacities[p]) * 6.0
                jitter = np.random.normal(0, 1.3)
                lat = max(6.0, self.base_latencies[p] + cross_traffic + load_factor + jitter)

                # Apply manual congestion injection if active in this step window
                if inject_path == p and (inject_start <= step <= inject_end):
                    lat += inject_delay

                path_latencies.append(round(lat, 2))

            # Select Path based on Strategy
            if strategy == "Static Round-Robin":
                selected_path = step % 3
                reason = "Fixed cyclic sequence (Blind to dynamic load)"
            else:
                # Adaptive ML (Unbiased Telemetry-Guided Q-Learning)
                selected_path = int(np.argmax(q_values))
                reason = f"Lowest estimated delay ({path_latencies[selected_path]} ms)"

            # Track Path Switches
            switched = False
            if prev_path is not None and selected_path != prev_path:
                total_switches += 1
                switched = True
                if strategy == "Adaptive ML Routing":
                    event_logs.append({
                        "Step": step,
                        "Type": "🔀 PATH SWITCH",
                        "Details": f"Shifted Path {prev_path} ➔ Path {selected_path} | Path {prev_path}: {path_latencies[prev_path]} ms, Path {selected_path}: {path_latencies[selected_path]} ms"
                    })

            if inject_path is not None and step == inject_end + 1:
                event_logs.append({
                    "Step": step,
                    "Type": "✅ CONGESTION CLEARED",
                    "Details": f"Manual congestion on Path {inject_path} ended; telemetry probes monitoring recovery"
                })

            prev_path = selected_path
            effective_latency = path_latencies[selected_path]

            # Calculate Packet Drops (Buffer overflow when latency spikes severely)
            dropped_pkts = 0
            if effective_latency > 55.0:
                overflow_ratio = min(0.45, (effective_latency - 55.0) / 100.0)
                dropped_pkts = int(arrivals * overflow_ratio)

            # 1. Direct Q-value update for the chosen active path
            reward = -effective_latency - (dropped_pkts * 2.0)
            q_values[selected_path] = q_values[selected_path] + alpha * (reward - q_values[selected_path])

            # 2. Active Telemetry Probing update for unselected paths
            for p in range(3):
                if p != selected_path:
                    probe_reward = -path_latencies[p]
                    q_values[p] = q_values[p] + probe_alpha * (probe_reward - q_values[p])

            records.append({
                "step": step,
                "arrival_pkts": arrivals,
                "path_0_lat": path_latencies[0],
                "path_1_lat": path_latencies[1],
                "path_2_lat": path_latencies[2],
                "selected_path": f"Path {selected_path}",
                "selected_path_id": selected_path,
                "effective_latency": effective_latency,
                "dropped_pkts": dropped_pkts,
                "switched": switched,
                "reason": reason
            })

        df = pd.DataFrame(records)
        logs_df = pd.DataFrame(event_logs)
        return df, logs_df, total_switches