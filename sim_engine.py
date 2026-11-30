import numpy as np
import pandas as pd

class MultiPathSimulation:
    def __init__(self, steps=150, mean_arrival=80, burstiness=0.5, seed=42):
        self.steps = steps
        self.mean_arrival = mean_arrival
        self.burstiness = burstiness
        np.random.seed(seed)

    def run(
        self,
        strategy="Adaptive ML Routing",
        primary_path=0,
        inject_path=None,
        inject_start=40,
        inject_end=90,
        inject_delay=55.0,
    ):
        records = []
        event_logs = []

        # Assign clean distinct tiers based on user-selected Primary (Base Fast) Path
        other_paths = [p for p in [0, 1, 2] if p != primary_path]
        medium_path = other_paths[0]
        slow_path = other_paths[1]

        base_latencies = [0.0, 0.0, 0.0]
        capacities = [100, 100, 100]

        base_latencies[primary_path] = 12.0   # Base Fast (~16-18 ms with load)
        capacities[primary_path] = 120

        base_latencies[medium_path] = 25.0    # Medium Backup (~30-33 ms with load)
        capacities[medium_path] = 100

        base_latencies[slow_path] = 42.0      # Slow Backup (~48-52 ms with load)
        capacities[slow_path] = 80

        # Unbiased Q-table initialization
        q_values = np.array([-20.0, -20.0, -20.0])
        alpha = 0.50        # Fast adaptation on active path
        probe_alpha = 0.25  # Telemetry probe learning rate for alternate paths

        prev_path = None
        total_switches = 0

        if inject_path is not None:
            event_logs.append({
                "Step": inject_start,
                "Type": "⚠️ CONGESTION INJECTED",
                "Details": f"User injected +{inject_delay:.0f} ms congestion on Path {inject_path} (Steps {inject_start} to {inject_end})"
            })

        for step in range(self.steps):
            # Generate arrival traffic with sinusoidal burstiness
            burst_wave = 1.0 + self.burstiness * np.sin(2 * np.pi * step / 50.0)
            arrivals = max(10, int(np.random.poisson(self.mean_arrival * burst_wave)))

            # Calculate clean, distinct path latencies
            path_latencies = []
            for p in range(3):
                load_factor = (arrivals / capacities[p]) * 7.0
                jitter = np.random.normal(0, 1.2)
                lat = max(5.0, base_latencies[p] + load_factor + jitter)

                # Apply manual congestion injection if active in this step window
                if inject_path == p and (inject_start <= step <= inject_end):
                    lat += inject_delay

                path_latencies.append(round(lat, 2))

            # Select Path based on Strategy
            if strategy == "Static Round-Robin":
                selected_path = step % 3
                reason = "Fixed cyclic sequence (Blind to congestion)"
            else:
                # Adaptive ML (Telemetry-Guided Q-Learning)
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
                    "Details": f"Manual congestion on Path {inject_path} ended; telemetry probes detecting recovery"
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