import numpy as np, pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="ICU Bed & Patient Monitor", layout="wide")

VITALS = ["heart_rate", "spo2", "systolic_bp", "diastolic_bp"]
WARDS = {"ICU-A": 10, "ICU-B": 9, "ICU-C": 9, "ICU-D": 8}
RECOVERY = {"ICU-A": 6, "ICU-B": 8, "ICU-C": 10, "ICU-D": 12}
COLORS = {"Critical": "#D55E00", "Occupied": "#009E73", "Free": "#BBBBBB"}
ward_list = sorted(WARDS)


@st.cache_data
def load_data():
    rng = np.random.default_rng(42)
    pat = pd.DataFrame({"ward": np.repeat(list(WARDS), list(WARDS.values()))})
    n = len(pat)
    pat["bed_no"] = pat.groupby("ward").cumcount() + 1
    pat["patient_id"] = "P" + pd.Series(range(1, n + 1)).astype(str).str.zfill(3)
    pat["recovery_days"] = (pat.ward.map(RECOVERY) + rng.normal(0, 1.5, n)).round().clip(lower=2)
    pat["length_of_stay"] = (pat.recovery_days - 1 + rng.normal(0, 1, n)).round().clip(lower=1)
    pat["hr0"], pat["sp0"], pat["sbp0"] = rng.normal(85, 10, n), rng.normal(96, 1.5, n), rng.normal(120, 12, n)
    pat["unstable"] = rng.random(n) < 0.2

    df = pat.merge(pd.DataFrame({"hour": range(24)}), how="cross")
    m = len(df)
    late = df.unstable & (df.hour > 14)
    df["heart_rate"] = rng.normal(df.hr0, 5) * np.where(late, 1.6, 1)
    df["spo2"] = rng.normal(df.sp0, 1) - np.where(late, 6, 0)
    df["systolic_bp"] = rng.normal(df.sbp0, 6)
    df["diastolic_bp"] = df.systolic_bp * 0.65 + rng.normal(0, 3, m)
    df["timestamp"] = pd.Timestamp("2026-11-01") + pd.to_timedelta(df.hour, unit="h")
    df = df.drop(columns=["hr0", "sp0", "sbp0", "unstable"])

    df[VITALS] = df[VITALS].mask(rng.random((m, 4)) < 0.04)
    df.loc[rng.choice(m, 8, replace=False), "heart_rate"] = rng.choice([300, 0, 250], 8)
    df.loc[rng.choice(m, 6, replace=False), "spo2"] = rng.choice([120, 0], 6)
    df[VITALS] = df[VITALS].round(1)

    # cleaning
    df = df.sort_values(["patient_id", "timestamp"])
    lo = pd.Series({"heart_rate": 30, "spo2": 70, "systolic_bp": 60, "diastolic_bp": 30})
    hi = pd.Series({"heart_rate": 220, "spo2": 100, "systolic_bp": 220, "diastolic_bp": 130})
    df[VITALS] = df[VITALS].mask((df[VITALS] < lo) | (df[VITALS] > hi))
    df[VITALS] = df.groupby("patient_id")[VITALS].transform(lambda s: s.interpolate(limit_direction="both"))
    df[VITALS] = df[VITALS].fillna(df[VITALS].median())
    return df


df = load_data()
ids = sorted(df.patient_id.unique())
worst = df[df.hour == 23].nsmallest(1, "spo2").patient_id.iloc[0]


def bed_map_data(hour, spo2_thr, hr_thr, sbp_thr):
    beds = pd.MultiIndex.from_product([ward_list, range(1, 11)], names=["ward", "bed_no"]).to_frame(index=False)
    g = beds.merge(df[df.hour == hour], on=["ward", "bed_no"], how="left")
    alert = (g.spo2 < spo2_thr) | (g.heart_rate > hr_thr) | (g.systolic_bp < sbp_thr)
    g["status"] = np.select([g.patient_id.isna(), alert], ["Free", "Critical"], "Occupied")
    g["x"] = (g.bed_no - 1) % 5 + g.ward.map({w: i * 6 for i, w in enumerate(ward_list)})
    g["y"] = -((g.bed_no - 1) // 5)
    g["label"] = "B" + g.bed_no.astype(str)
    return g.reset_index(drop=True)


def draw_map(g):
    fig = px.scatter(g, x="x", y="y", color="status", text="label", color_discrete_map=COLORS,
                     custom_data=["patient_id"],
                     hover_data={"ward": True, "patient_id": True, "heart_rate": True, "spo2": True,
                                 "systolic_bp": True, "x": False, "y": False, "label": False},
                     height=350, title="ICU Bed Occupancy Map (click a bed)")
    fig.update_traces(marker=dict(symbol="square", size=42), textposition="middle center")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, range=[-1.7, 1.6])
    fig.update_layout(annotations=[dict(x=x, y=1.2, text=f"<b>{w}</b>", showarrow=False)
                                   for w, x in g.groupby("ward").x.mean().items()])
    return fig


def vitals_plot(pid, col, thr):
    p = df[df.patient_id == pid]
    fig = px.line(p, x="timestamp", y=col, markers=True, height=300, title=f"{pid}: {col}")
    fig.add_hline(y=thr, line_dash="dash", line_color="#D55E00", annotation_text=f"alert {thr}")
    return fig


# ---------------- UI ----------------
st.title("ICU Bed & Patient Monitor")

if "patient" not in st.session_state:
    st.session_state.patient = worst

with st.sidebar:
    st.header("Filters")
    wards = st.multiselect("Ward", ward_list, default=ward_list)
    spo2_thr = st.slider("SpO2 alert below (%)", 85, 98, 92)
    hr_thr = st.slider("Heart rate alert above (bpm)", 90, 160, 120)
    sbp_thr = st.slider("Systolic BP alert below (mmHg)", 70, 110, 90)
    hour = st.slider("Hour of day", 0, 23, 23)
    st.selectbox("Patient ID (type to search, or click a bed)", ids, key="patient")

g_all = bed_map_data(hour, spo2_thr, hr_thr, sbp_thr)
g = g_all[g_all.ward.isin(wards)].reset_index(drop=True)
occ = int((g.status != "Free").sum())
crit = g[g.status == "Critical"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Occupied", f"{occ}/{len(g)}")
c2.metric("Free", len(g) - occ)
c3.metric("Critical", len(crit))
c4.metric("Avg SpO2", f"{g.spo2.mean():.1f}%")

if len(crit):
    names_ = ", ".join(crit.patient_id)
    st.error(f"EMERGENCY: {names_} need attention!")
    st.toast(f"EMERGENCY! Critical patients: {names_}", icon="🚨")
else:
    st.success("All patients stable")

event = st.plotly_chart(draw_map(g), width="stretch",
                        on_select="rerun", selection_mode="points", key="bedmap")
pts = event.selection.points if event and event.selection else []
if pts and pts[0].get("customdata"):
    clicked = pts[0]["customdata"][0]
    if clicked in ids and clicked != st.session_state.patient:
        st.session_state.patient = clicked
        st.rerun()

st.plotly_chart(vitals_plot(st.session_state.patient, "heart_rate", hr_thr), width="stretch")
st.plotly_chart(vitals_plot(st.session_state.patient, "spo2", spo2_thr), width="stretch")
st.caption("Privacy: only anonymous patient IDs are shown. Data is synthetic.")
