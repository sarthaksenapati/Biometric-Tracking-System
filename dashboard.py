"""Monitoring dashboard.

    python -m streamlit run dashboard.py

Set DASHBOARD_ACCESS_CODE to require a code. Live video stays in the tracker window.
"""

import hmac
import os
import time
from datetime import datetime

import streamlit as st

from core.appearance import COLOURS
from core.search import search_by_image
from storage.db import Database

REFRESH_S = 2
STALE_S = 10
SCOPES = {"Last hour": 1, "Last 24 hours": 24, "Last 7 days": 24 * 7}

st.set_page_config(page_title="Biometric Tracker", page_icon="🎯", layout="wide")


def require_access_code():
    code = os.environ.get("DASHBOARD_ACCESS_CODE")
    if not code or st.session_state.get("authed"):
        return
    st.title("Restricted dashboard")
    entered = st.text_input("Access code", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), code.encode()):
            st.session_state["authed"] = True
            st.rerun()
        time.sleep(1)
        st.error("Incorrect access code.")
    st.stop()


require_access_code()


@st.cache_resource
def get_db():
    return Database()


@st.cache_resource(show_spinner="Loading the face model…")
def get_face_model():
    from models.face_model import FaceRecognizer
    return FaceRecognizer()


db = get_db()


def ago(ts: float) -> str:
    s = max(0, time.time() - ts)
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if s >= size:
            return f"{s / size:.0f} {unit} ago"
    return f"{s:.0f} s ago"


def when(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%d %b %H:%M:%S")


def clothing(row) -> str:
    return " / ".join(c or "–" for c in (row["upper"], row["lower"]))


def sightings_table(rows):
    st.dataframe([{"Time": when(r["ts"]), "Person": r["person"], "Location": r["location"],
                   "Clothing (upper / lower)": clothing(r),
                   "Confidence": f"{r['confidence']:.0%}" if r["known"] else "–",
                   "Identified by": r["source"]} for r in rows],
                 hide_index=True, use_container_width=True)


@st.fragment(run_every=REFRESH_S)
def live_view():
    state = db.live_state()
    if state is None:
        st.info("The tracker has not run yet. Start it with `python run_tracker_multi.py`.")
        return
    stale = time.time() - state["written_at"] > STALE_S
    if stale:
        st.error(f"The tracker is not running. This is its last report, "
                 f"from {ago(state['written_at'])}.")
    if not state["body_matching"]:
        st.warning("Body matching is off. Run `python -m scripts.download_weights`.")

    cameras, active = state["cameras"], state["active_people"]
    online = 0 if stale else sum(c["online"] for c in cameras)
    columns = st.columns(4)
    columns[0].metric("People, last 5 min", 0 if stale else len(active))
    columns[1].metric("Cameras online", f"{online} / {len(cameras)}")
    columns[2].metric("Open alerts", len(db.alerts(open_only=True)))
    columns[3].metric("Enrolled people", len(db.list_persons()))

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Last known positions" if stale else "Active people")
        if active:
            st.dataframe([{"Person": p["name"], "Location": p["location"],
                           "Last seen": ago(p["last_seen"]),
                           "Clothing (upper / lower)": clothing(p),
                           "Confidence": f"{p['confidence']:.0%}" if p["known"] else "–"}
                          for p in active], hide_index=True, use_container_width=True)
        else:
            st.caption("Nobody seen in the last few minutes.")
    with right:
        st.subheader("Cameras")
        for c in cameras:
            up = c["online"] and not stale
            st.write("🟢" if up else "🔴", c["location"], "online" if up else "offline")

    st.subheader("Moves between cameras")
    moves = db.handoffs(since=time.time() - 86400, limit=20)
    if moves:
        st.dataframe([{"Time": when(m["ts"]), "Person": m["person"], "From": m["from_loc"],
                       "To": m["to_loc"], "Gap": f"{m['elapsed_s']:.0f} s"} for m in moves],
                     hide_index=True, use_container_width=True)
    else:
        st.caption("None in the last 24 hours.")


def search_view():
    st.subheader("Search by photo")
    photo = st.file_uploader("Photo of one person's face. It is not stored.",
                             type=["jpg", "jpeg", "png"])
    if photo:
        found = search_by_image(photo.getvalue(), get_face_model(), db)
        if found["status"] == "match":
            st.success("Best match found")
            st.metric("Person", found["person"], f"similarity {found['score']:.2f}",
                      delta_color="off")
            if found["sightings"]:
                sightings_table(found["sightings"])
            else:
                st.caption("Enrolled, but not seen in the last 7 days.")
        else:
            st.warning({"bad_image": "That file is not a readable image under 10 MB.",
                        "no_face": "No clear face was found in that photo.",
                        "no_match": "Nobody enrolled matches that photo."}[found["status"]])

    st.subheader("Search sightings")
    latest = db.last_seen()
    c = st.columns(5)
    person = c[0].selectbox("Person", ["Anyone"] + sorted(r["person"] for r in latest))
    location = c[1].selectbox("Location",
                              ["Anywhere"] + sorted({r["location"]
                                                     for r in db.sightings(limit=5000)}))
    upper = c[2].selectbox("Upper clothing", ["Any", *COLOURS])
    lower = c[3].selectbox("Lower clothing", ["Any", *COLOURS])
    scope = c[4].selectbox("When", list(SCOPES), index=1)
    rows = db.sightings(
        person=None if person == "Anyone" else person,
        location=None if location == "Anywhere" else location,
        upper=None if upper == "Any" else upper, lower=None if lower == "Any" else lower,
        since=time.time() - SCOPES[scope] * 3600, limit=200)
    if rows:
        st.caption(f"{len(rows)} sightings, newest first"
                   + (" (first 200)" if len(rows) == 200 else ""))
        sightings_table(rows)
    else:
        st.info("No sightings match.")


def people_view():
    st.subheader("Name an unknown person")
    st.caption("Naming someone saves their face and body data. Only do this with their consent.")
    unknown = (db.live_state() or {}).get("unknown_people", [])
    ready = [u["label"] for u in unknown if u["ready"]]
    if ready:
        with st.form("name", clear_on_submit=True):
            label = st.selectbox("Unknown person", ready)
            name = st.text_input("Name")
            if st.form_submit_button("Enrol") and name.strip():
                result = db.wait_for_command(db.send_command("name", label=label, name=name))
                if result and result.startswith("OK"):
                    st.success(result)
                else:
                    st.error(result or "The tracker did not answer. Is it running?")
    else:
        st.caption("Nobody has enough clear face samples yet.")

    st.subheader("Enrolled people")
    people = db.list_persons()
    if not people:
        st.caption("Nobody yet. Use `python -m backend.register`, or name someone above.")
        return
    st.dataframe([{"Name": p["name"], "Enrolled": when(p["created_at"]),
                   "Data": ", ".join(p["modalities"])} for p in people],
                 hide_index=True, use_container_width=True)
    with st.expander("Erase a person"):
        who = st.selectbox("Person to erase", [p["name"] for p in people])
        sure = st.checkbox("Permanently delete their face, body, gait and location history")
        if st.button("Erase", disabled=not sure):
            db.delete_person(who)
            st.rerun()


@st.fragment(run_every=REFRESH_S)
def alerts_view():
    rows = db.alerts(limit=100)
    if not rows:
        st.caption("No alerts in the last 7 days.")
        return
    st.dataframe([{"Status": "Resolved" if a["resolved_at"] else "🔴 Open",
                   "Severity": a["severity"], "Alert": a["message"],
                   "Raised": when(a["raised_at"]),
                   "Resolved": when(a["resolved_at"]) if a["resolved_at"] else "–"}
                  for a in rows], hide_index=True, use_container_width=True)


st.title("Biometric Tracker")
tabs = st.tabs(["Live", "Search", "People", "Alerts"])
for tab, view in zip(tabs, (live_view, search_view, people_view, alerts_view)):
    with tab:
        view()
