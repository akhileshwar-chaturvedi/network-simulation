import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sim_engine import MultiPathSimulation

st.set_page_config(page_title="Multi-Path Network Traffic Simulation", layout="wide")

# Sidebar Controls
st.sidebar.header("Simulation Settings")

steps = st.sidebar.slider("Simulation Steps", min_value=50, max_value=300, value=150, step=10)
mean_arrival = st.sidebar.slider("Mean Arrival Packets", min_value=20, max_value=200, value=80, step=10)
burstiness = st.sidebar.slider("Burstiness Amplitude", min_value=0.0, max_value=1.5, value=0.5, step=0.1)

strategy = st.sidebar.radio(
    "Routing Strategy",
    options=["Adaptive ML Routing", "Static Round-Robin"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚠️ Manual Congestion Injection")
target_path_label = st.sidebar.selectbox(
    "Inject Congestion On",
    options=["None", "Path 0", "Path 1", "Path 2"],
    index=2  # Default Path 1 selected for easy demo
)

inject_path = None if target_path_label == "None" else int(target_path_label.split()[-1])

if inject_path is not None:
    inject_delay = st.sidebar.slider("Extra Congestion Delay (ms)", min_value=15, max_value=120, value=55, step=5)
    inject_range = st.sidebar.slider(
        "Congestion Window (Steps)",
        min_value=0,
        max_value=steps,
        value=(min(40, steps - 20), min(90, steps))
    )
    inject_start, inject_end = inject_range
else:
    inject_delay = 0
    inject_start, inject_end = 0, 0

run_btn = st.sidebar.button("🚀 Run Simulation", type="primary", use_container_width=True)

# Run Simulation
sim = MultiPathSimulation(steps=steps, mean_arrival=mean_arrival, burstiness=burstiness)
df, logs_df, total_switches = sim.run(
    strategy=strategy,
    inject_path=inject_path,
    inject_start=inject_start,
    inject_end=inject_end,
    inject_delay=float(inject_delay)
)

# Header
st.title("Multi-Path Network Traffic Simulation")
st.caption("3-Path Adaptive ML Re-evaluation per Interval (Offline Reinforcement Engine)")

if inject_path is not None:
    st.warning(
        f"**Active Scenario:** Manual congestion of **+{inject_delay} ms** injected on **Path {inject_path}** from **Step {inject_start} to {inject_end}**."
    )

# Top KPI Cards
avg_lat = df["effective_latency"].mean()
p95_lat = df["effective_latency"].quantile(0.95)
drop_rate = (df["dropped_pkts"].sum() / df["arrival_pkts"].sum()) * 100

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Avg Latency", f"{avg_lat:.2f} ms")
col2.metric("P95 Latency", f"{p95_lat:.2f} ms")
col3.metric("Packet Drop Rate", f"{drop_rate:.2f}%")
col4.metric("Path Switches", f"{total_switches}")
col5.metric("Strategy", "Adaptive ML" if "ML" in strategy else "Round-Robin")

# Chart 1: End-to-End Latency vs Individual Paths
st.subheader("End-to-End Latency vs Individual Paths")

fig_line = go.Figure()

# Individual Path Dashed Lines
fig_line.add_trace(go.Scatter(
    x=df["step"], y=df["path_0_lat"], name="Path 0 (Base Fast)",
    line=dict(color="#3b82f6", width=1.5, dash="dot")
))
fig_line.add_trace(go.Scatter(
    x=df["step"], y=df["path_1_lat"], name="Path 1 (Medium)",
    line=dict(color="#f59e0b", width=1.5, dash="dot")
))
fig_line.add_trace(go.Scatter(
    x=df["step"], y=df["path_2_lat"], name="Path 2 (Slow)",
    line=dict(color="#a855f7", width=1.5, dash="dot")
))

# Observed Latency Solid Green Line
fig_line.add_trace(go.Scatter(
    x=df["step"], y=df["effective_latency"], name="Observed Latency (Chosen Path)",
    line=dict(color="#22c55e", width=3)
))

# Highlight Path Switch Moments with Red Star Markers
switch_df = df[df["switched"] == True]
if not switch_df.empty and "ML" in strategy:
    fig_line.add_trace(go.Scatter(
        x=switch_df["step"],
        y=switch_df["effective_latency"],
        mode="markers",
        name="ML Path Switch Event",
        marker=dict(color="#ef4444", size=11, symbol="star")
    ))

# Highlight Manual Congestion Zone
if inject_path is not None:
    fig_line.add_vrect(
        x0=inject_start, x1=inject_end,
        fillcolor="rgba(239, 68, 68, 0.15)",
        layer="below", line_width=1, line_dash="dash", line_color="#ef4444",
        annotation_text=f"⚠️ Congestion on Path {inject_path} (+{inject_delay}ms)",
        annotation_position="top left"
    )

fig_line.update_layout(
    template="plotly_dark",
    xaxis_title="Simulation Step",
    yaxis_title="Latency (ms)",
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig_line, use_container_width=True)

# Chart 2: Dynamic Path Re-evaluation Schedule
st.subheader("Dynamic Path Re-evaluation Schedule")

fig_scatter = px.scatter(
    df,
    x="step",
    y="selected_path",
    size="arrival_pkts",
    color="effective_latency",
    color_continuous_scale="Blues_r",
    hover_data=["arrival_pkts", "effective_latency", "reason"],
    category_orders={"selected_path": ["Path 2", "Path 1", "Path 0"]},
    template="plotly_dark",
    height=350
)

if inject_path is not None:
    fig_scatter.add_vrect(
        x0=inject_start, x1=inject_end,
        fillcolor="rgba(239, 68, 68, 0.15)",
        layer="below", line_width=1, line_dash="dash", line_color="#ef4444"
    )

st.plotly_chart(fig_scatter, use_container_width=True)

# Section 3: Explicit Routing Event Log Table
st.subheader("📋 Live Routing Decision & Congestion Event Log")
if not logs_df.empty:
    st.dataframe(logs_df, use_container_width=True, hide_index=True)
else:
    st.info("No path switches or manual congestion events occurred in this run.")