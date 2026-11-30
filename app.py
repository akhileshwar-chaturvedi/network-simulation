import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sim_engine import MultiPathSimulation

st.set_page_config(page_title="Multi-Path ML Traffic Simulation", layout="wide")

st.title("Multi-Path Network Traffic Simulation")
st.caption("3-Path Adaptive ML Re-evaluation per Interval (Telemetry-Guided Q-Learning Engine)")

# Sidebar Controls
st.sidebar.header("Simulation Settings")
steps = st.sidebar.slider("Simulation Steps", min_value=50, max_value=300, value=150, step=10)
mean_arrival = st.sidebar.slider("Mean Arrival Packets", min_value=20, max_value=200, value=80, step=10)
burstiness = st.sidebar.slider("Burstiness Amplitude", min_value=0.0, max_value=1.5, value=0.50, step=0.05)

st.sidebar.subheader("Path Hierarchy & Strategy")
primary_choice = st.sidebar.selectbox(
    "Primary (Base Fast) Path",
    options=["Path 0", "Path 1", "Path 2"],
    index=0
)
primary_id = int(primary_choice.split()[-1])

strategy = st.sidebar.radio(
    "Routing Strategy",
    options=["Adaptive ML Routing", "Static Round-Robin"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚠️ Manual Congestion Injection")
inject_option = st.sidebar.selectbox(
    "Inject Congestion On",
    options=["None", "Path 0", "Path 1", "Path 2"],
    index=1
)

inject_path = None if inject_option == "None" else int(inject_option.split()[-1])
inject_delay = st.sidebar.slider("Extra Congestion Delay (ms)", min_value=15, max_value=120, value=55, step=5)
inject_window = st.sidebar.slider(
    "Congestion Window (Steps)",
    min_value=0,
    max_value=steps,
    value=(min(40, steps), min(90, steps))
)

st.sidebar.button("🚀 Run Simulation", use_container_width=True)

# Run Simulation
sim = MultiPathSimulation(steps=steps, mean_arrival=mean_arrival, burstiness=burstiness)
df, logs_df, total_switches = sim.run(
    strategy=strategy,
    primary_path=primary_id,
    inject_path=inject_path,
    inject_start=inject_window[0],
    inject_end=inject_window[1],
    inject_delay=float(inject_delay)
)

# Active Scenario Banner
if inject_path is not None:
    st.warning(
        f"**Active Scenario:** Primary Path = **{primary_choice}** | Manual congestion of **+{inject_delay} ms** injected on **Path {inject_path}** from **Step {inject_window[0]} to {inject_window[1]}**."
    )
else:
    st.info(f"**Active Scenario:** Primary Path = **{primary_choice}** | Normal background bursty traffic (No manual congestion injected).")

# KPI Metrics Row
avg_lat = df["effective_latency"].mean()
p95_lat = df["effective_latency"].quantile(0.95)
total_arrivals = df["arrival_pkts"].sum()
total_drops = df["dropped_pkts"].sum()
drop_rate = (total_drops / total_arrivals * 100) if total_arrivals > 0 else 0.0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Avg Latency", f"{avg_lat:.2f} ms")
col2.metric("P95 Latency", f"{p95_lat:.2f} ms")
col3.metric("Packet Drop Rate", f"{drop_rate:.2f}%")
col4.metric("Path Switches", f"{total_switches}")
col5.metric("Strategy", "Adaptive ML" if "Adaptive" in strategy else "Round-Robin")

# Dynamic Role Labels for Legend
other_paths = [p for p in [0, 1, 2] if p != primary_id]
role_labels = {
    primary_id: f"Path {primary_id} (Primary Fast)",
    other_paths[0]: f"Path {other_paths[0]} (Medium Backup)",
    other_paths[1]: f"Path {other_paths[1]} (Slow Backup)",
}

# Main Chart: End-to-End Latency vs Individual Paths
st.subheader("End-to-End Latency vs Individual Paths")
fig = go.Figure()

path_colors = ["#636EFA", "#FFA15A", "#AB63FA"]
for p in range(3):
    fig.add_trace(go.Scatter(
        x=df["step"],
        y=df[f"path_{p}_lat"],
        mode="lines",
        name=role_labels[p],
        line=dict(color=path_colors[p], width=1.4, dash="dot")
    ))

fig.add_trace(go.Scatter(
    x=df["step"],
    y=df["effective_latency"],
    mode="lines",
    name="Observed Latency (Chosen Path)",
    line=dict(color="#00CC96", width=2.8)
))

# Highlight Path Switch Events with Red Stars
switch_df = df[df["switched"] == True]
if not switch_df.empty and strategy == "Adaptive ML Routing":
    fig.add_trace(go.Scatter(
        x=switch_df["step"],
        y=switch_df["effective_latency"],
        mode="markers",
        name="ML Path Switch Event",
        marker=dict(color="#FF4B4B", size=10, symbol="star")
    ))

# Highlight Congestion Zone on Chart
if inject_path is not None:
    fig.add_vrect(
        x0=inject_window[0],
        x1=inject_window[1],
        fillcolor="rgba(255, 75, 75, 0.14)",
        layer="below",
        line_width=1,
        line_dash="dash",
        line_color="rgba(255, 75, 75, 0.5)",
        annotation_text=f"⚠️ Congestion on Path {inject_path} (+{inject_delay}ms)",
        annotation_position="top left",
        annotation_font_color="#FF9F9F"
    )

fig.update_layout(
    template="plotly_dark",
    xaxis_title="Simulation Step",
    yaxis_title="Latency (ms)",
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=20, r=20, t=40, b=20)
)
st.plotly_chart(fig, use_container_width=True)

# Secondary Chart: Dynamic Path Selection Schedule
st.subheader("Dynamic Path Re-evaluation Schedule")
fig2 = px.scatter(
    df,
    x="step",
    y="selected_path",
    size="arrival_pkts",
    color="effective_latency",
    color_continuous_scale="RdYlGn_r",
    category_orders={"selected_path": ["Path 0", "Path 1", "Path 2"]},
    labels={"step": "Simulation Step", "selected_path": "Selected Path"},
    template="plotly_dark",
    height=260
)

if inject_path is not None:
    fig2.add_vrect(
        x0=inject_window[0],
        x1=inject_window[1],
        fillcolor="rgba(255, 75, 75, 0.14)",
        layer="below",
        line_width=1,
        line_dash="dash",
        line_color="rgba(255, 75, 75, 0.5)"
    )

fig2.update_layout(margin=dict(l=20, r=20, t=10, b=20))
st.plotly_chart(fig2, use_container_width=True)

# Routing Event Log Table
st.subheader("📋 Live Routing Decision & Congestion Event Log")
if not logs_df.empty:
    st.dataframe(logs_df, use_container_width=True, hide_index=True)
else:
    st.write("No path switches or manual congestion events occurred in this run.")