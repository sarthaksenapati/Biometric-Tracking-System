"""Monitoring dashboard.

    python -m streamlit run dashboard.py

Set DASHBOARD_ACCESS_CODE to require a code. Live video stays in the tracker window.
"""

import hmac
import os
import time
from html import escape

import streamlit as st

import dashboard_ui as ui
from core.appearance import COLOURS
from core.search import search_by_image
from storage.db import Database

REFRESH_S = 2
STALE_S = 10
WINDOWS = {"15 minutes": 900, "1 hour": 3600, "24 hours": 86400}
SCOPES = {"Last hour": 1, "Last 24 hours": 24, "Last 7 days": 24 * 7}

st.set_page_config(page_title="Biometric Tracker", page_icon="🎯", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)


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


def is_stale(state) -> bool:
    return state is None or time.time() - state["written_at"] > STALE_S


@st.fragment(run_every=REFRESH_S)
def top_bar():
    state = db.live_state()
    if is_stale(state):
        colour, text = ui.ALERT, "Tracker stopped"
    else:
        cameras = state["cameras"]
        online = sum(c["online"] for c in cameras)
        colour = ui.KNOWN if online == len(cameras) else ui.UNKNOWN
        text = f"Live, {online} of {len(cameras)} cameras online"
    st.html(ui.wrap(f'<div class="bt-top"><span class="bt-brand">Biometric Tracker</span>'
                    f'<span class="bt-state">{ui.dot(colour)}{text}</span></div>'))


@st.fragment(run_every=REFRESH_S)
def live_view():
    state, now = db.live_state(), time.time()
    stale = is_stale(state)
    title, under = ui.headline(state, stale, now)
    st.html(ui.wrap(f'<div class="bt-now" role="status">{escape(title)}</div>'
                    f'<div class="bt-under">{escape(under)}</div>'))
    if state is None:
        return
    if not state["body_matching"]:
        st.warning("Body matching is off. Run `python -m scripts.download_weights`.")

    head, choice = st.columns([3, 2], vertical_alignment="center")
    head.subheader("Who was where")
    if "window" not in st.session_state:    # open on a window that has something in it
        st.session_state["window"] = ("1 hour" if db.sightings(since=now - 3600, limit=1)
                                      else "24 hours")
    window = choice.radio("Time shown", list(WINDOWS), key="window", horizontal=True,
                          label_visibility="collapsed")
    start = now - WINDOWS[window]
    rows = db.sightings(since=start, limit=20000)
    if rows:
        cameras = [c["location"] for c in state["cameras"]]
        places = cameras + sorted({r["location"] for r in rows} - set(cameras))
        here = set() if stale else {p["name"] for p in ui.in_view(state)}
        st.html(ui.timeline(rows, start, now, places, here))
    else:
        st.html(ui.empty(f"Nobody was seen in the last {window}."))

    cams, moved, alerts = st.columns(3, gap="large")
    with cams:
        st.subheader("Cameras")
        st.html(ui.item_list([
            (f'<span class="bt-state" style="color:var(--text)">'
             f'{ui.dot(ui.KNOWN if c["online"] and not stale else ui.ALERT)}'
             f'{escape(c["location"])}</span>',
             "Online" if c["online"] and not stale else "Offline") for c in state["cameras"]]))
    with moved:
        st.subheader("Recent moves")
        moves = db.handoffs(since=now - 86400, limit=5)
        st.html(ui.item_list([
            (f'{escape(m["person"])}<br><span class="bt-sub">{escape(m["from_loc"])} to '
             f'{escape(m["to_loc"])}</span>', ui.ago(m["ts"], now)) for m in moves])
            if moves else ui.empty("Nobody has moved between cameras in the last 24 hours."))
    with alerts:
        st.subheader("Open alerts")
        rows = db.alerts(open_only=True, limit=6)
        st.html(ui.item_list([(escape(a["message"]), ui.ago(a["raised_at"], now)) for a in rows])
                if rows else ui.empty("Nothing needs attention."))


def search_view():
    st.subheader("Find someone from a photo")
    photo = st.file_uploader("Photo of one person's face. It is not stored.",
                             type=["jpg", "jpeg", "png"])
    if photo:
        found = search_by_image(photo.getvalue(), get_face_model(), db)
        if found["status"] == "match":
            st.html(ui.wrap(f'<div class="bt-who">{ui.monogram(found["person"], True)}<div>'
                            f'<div class="bt-name">{escape(found["person"])}</div>'
                            f'<div class="bt-sub">Best match, score {found["score"]:.2f}</div>'
                            '</div></div>'))
            if found["sightings"]:
                st.html(ui.sightings_table(found["sightings"]))
            else:
                st.caption("Enrolled, but not seen in the last 7 days.")
        else:
            st.warning({"bad_image": "That file is not a readable image under 10 MB.",
                        "no_face": "No clear face was found in that photo.",
                        "no_match": "Nobody enrolled matches that photo."}[found["status"]])

    st.subheader("Browse sightings")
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
    if upper != "Any" or lower != "Any":
        st.caption("Clothing colours shift with the light, so a colour filter can miss people.")
    if rows:
        st.caption("The newest 200 sightings" if len(rows) == 200 else
                   f"{len(rows)} sighting{'s' * (len(rows) != 1)}, newest first")
        st.html(ui.sightings_table(rows))
    else:
        st.html(ui.empty("No sightings match. Try a longer time or fewer filters."))


def people_view():
    st.subheader("Name an unknown person")
    st.caption("Naming someone saves their face and body data. Only do this with their consent.")
    unknown = (db.live_state() or {}).get("unknown_people", [])
    ready = [u["label"] for u in unknown if u["ready"]]
    if ready:
        with st.form("name", clear_on_submit=True):
            who, called, button = st.columns([2, 3, 1], vertical_alignment="bottom")
            label = who.selectbox("Unknown person", ready)
            name = called.text_input("Name")
            if button.form_submit_button("Enrol", type="primary",
                                         use_container_width=True) and name.strip():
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
    seen = {r["person"]: r for r in db.last_seen()}
    st.html(ui.item_list([
        (f'<span class="bt-who">{ui.monogram(p["name"], True)}<span>'
         f'<span class="bt-name">{escape(p["name"])}</span><br>'
         f'<span class="bt-sub">Recognised by {escape(", ".join(p["modalities"]))}</span>'
         '</span></span>',
         f'{seen[p["name"]]["location"]}, {ui.ago(seen[p["name"]]["ts"])}'
         if p["name"] in seen else "Not seen in the last 7 days") for p in people]))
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
        st.html(ui.empty("No alerts in the last 7 days."))
        return
    for heading, group in (("Open", [a for a in rows if not a["resolved_at"]]),
                           ("Resolved", [a for a in rows if a["resolved_at"]])):
        if group:
            st.subheader(heading)
            st.html(ui.item_list([
                (f'<span class="bt-state" style="color:var(--text)">'
                 f'{ui.dot(ui.KNOWN if a["resolved_at"] else ui.ALERT)}'
                 f'{escape(a["message"])}</span>',
                 ui.when(a["raised_at"]) + (f' to {ui.when(a["resolved_at"])}'
                                            if a["resolved_at"] else "")) for a in group]))


top_bar()
tabs = st.tabs(["Live", "Search", "People", "Alerts"])
for tab, view in zip(tabs, (live_view, search_view, people_view, alerts_view)):
    with tab:
        view()
