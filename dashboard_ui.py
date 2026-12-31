"""The dashboard's look: styles, and functions that turn records into HTML.

Every value from the database is escaped, because names are typed in by people.
"""

import time
from collections import Counter
from datetime import datetime
from html import escape

KNOWN, UNKNOWN, ALERT = "#7ddcb0", "#f0b754", "#ff8672"
LOCATION_COLOURS = ("#6cb8ee", "#c6a0f5", "#f2a3b3", "#cdd672", "#79d3d8", "#e0b48c")
CLOTHING = {"black": "#05090b", "white": "#f6f7f5", "grey": "#8f999c", "red": "#d8443c",
            "orange": "#ea8a35", "yellow": "#ecd04b", "green": "#4c9f5c", "blue": "#3f77cf",
            "purple": "#8a58c4", "pink": "#ea93b6", "brown": "#865a3b"}

SIGHTING_S = 10         # the tracker saves one sighting per person every 10 seconds
MERGE_GAP_S = 30        # sightings closer than this are one continuous visit

CSS = """
<style>
:root {
  --ground:#0f242d; --raised:#17323d; --line:#2b4a55; --text:#eef4f2; --soft:#a9bec1;
  --known:#7ddcb0; --unknown:#f0b754; --alert:#ff8672;
  --display:Bahnschrift,"DIN Alternate","Roboto Condensed","Segoe UI",sans-serif;
  --body:"Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;
}
.stApp { background:var(--ground); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp button { font-family:var(--body); }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display:none; }
[data-testid="stRadio"] [role="radiogroup"] { justify-content:flex-end; }
.block-container { max-width:1240px; padding:2.2rem 2rem 5rem; }
.stApp h2, .stApp h3 { font-family:var(--display); font-weight:600; letter-spacing:0;
  font-size:1.3rem; padding:.9rem 0 .4rem; }
/* Streamlit fades content during each refresh, which flickers every two seconds. */
[data-stale="true"] { opacity:1 !important; transition:none !important; }

button[data-baseweb="tab"] { padding:0 .1rem; margin-right:1.5rem; height:2.9rem; }
button[data-baseweb="tab"] p { font-family:var(--display); font-size:1.08rem; color:var(--soft); }
button[data-baseweb="tab"][aria-selected="true"] p { color:var(--text); }
[data-baseweb="tab-highlight"] { background:var(--text); height:3px; }
[data-baseweb="tab-border"] { background:var(--line); }
.stApp button[kind="primaryFormSubmit"] p { color:var(--ground); font-weight:600; }
.stApp button:focus-visible { outline:2px solid var(--known); outline-offset:3px; }

.bt { color:var(--text); font-family:var(--body); font-size:.95rem; line-height:1.45; }
.bt * { box-sizing:border-box; }
.bt-soft { color:var(--soft); }
.bt-top { display:flex; justify-content:space-between; align-items:center; gap:1rem; }
.bt-brand { font-family:var(--display); font-weight:600; font-size:1.15rem; }
.bt-state { display:inline-flex; align-items:center; gap:.55rem; color:var(--soft); }
.bt-dot { width:.6rem; height:.6rem; border-radius:50%; background:var(--c); flex:none; }

.bt-now { font-family:var(--display); font-weight:600; line-height:1.06; margin:1.4rem 0 .6rem;
  font-size:clamp(2.1rem,5vw,3.9rem); overflow-wrap:anywhere; text-wrap:balance; }
.bt-under { color:var(--soft); font-size:1.08rem; margin:0 0 1.2rem; max-width:65ch; }

.bt-lanes { background:var(--raised); border-radius:14px; padding:1rem 1.3rem .8rem; }
.bt-lane { display:grid; grid-template-columns:235px 1fr; gap:1.2rem; align-items:center;
  padding:.65rem 0; }
.bt-who { display:flex; align-items:center; gap:.75rem; min-width:0; }
.bt-mono { width:2.4rem; height:2.4rem; border-radius:50%; flex:none; display:grid;
  place-items:center; border:2px solid var(--c); color:var(--c); font-family:var(--display);
  font-weight:600; font-size:1rem; }
.bt-who div div { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bt-who > div:last-child { min-width:0; }
.bt-name { font-weight:600; font-size:1.02rem; }
.bt-sub { color:var(--soft); font-size:.85rem; }
.bt-track { position:relative; height:2rem; border-radius:5px; background-color:var(--ground);
  background-image:linear-gradient(90deg,var(--line) 1px,transparent 1px);
  background-size:25% 100%; overflow:hidden; }
.bt-bar { position:absolute; top:.35rem; bottom:.35rem; min-width:4px; border-radius:3px;
  background:var(--c); }
.bt-axis { display:grid; grid-template-columns:repeat(4,1fr); color:var(--soft);
  font-size:.82rem; font-variant-numeric:tabular-nums; }
.bt-axis span:last-child { display:flex; justify-content:space-between; }
.bt-key { display:flex; flex-wrap:wrap; gap:.3rem 1.2rem; font-size:.88rem; color:var(--soft); }
.bt-key span { display:inline-flex; align-items:center; gap:.45rem; }
.bt-key i { width:1.1rem; height:.6rem; border-radius:2px; background:var(--c); }

.bt-list { list-style:none; margin:0; padding:0; }
.bt-list li { display:flex; justify-content:space-between; align-items:center; gap:1rem;
  padding:.6rem 0; margin:0; border-bottom:1px solid var(--line); font-size:.95rem; }
.bt-list li:last-child { border-bottom:0; }
.bt-list .bt-soft { white-space:nowrap; font-size:.88rem; font-variant-numeric:tabular-nums; }

.bt-scroll { max-height:560px; overflow:auto; }
.bt-table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
.bt-table th { position:sticky; top:0; background:var(--ground); text-align:left;
  font-weight:400; color:var(--soft); font-size:.88rem; }
.bt-table th, .bt-table td { padding:.65rem 1rem .65rem 0; border:0;
  border-bottom:1px solid var(--line); white-space:nowrap; }
.bt-swatch { display:inline-flex; align-items:center; gap:.45rem; margin-right:.9rem; }
.bt-swatch i { width:.95rem; height:.95rem; border-radius:4px; background:var(--c);
  box-shadow:0 0 0 1px var(--soft); }
.bt-empty { color:var(--soft); padding:.6rem 0; max-width:65ch; }

@media (max-width:700px) {
  .block-container { padding:1.4rem 1rem 3rem; }
  .bt-lane { grid-template-columns:1fr; gap:.5rem; }
  .bt-lane.bt-foot > :first-child { display:none; }
}
@media (prefers-reduced-motion:reduce) { .stApp * { transition:none !important; } }
</style>
"""


def ago(ts: float, now: float | None = None) -> str:
    s = max(0, (now or time.time()) - ts)
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if s >= size:
            return f"{int(s // size)} {unit} ago"
    return f"{int(s)} s ago"


def when(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%d %b, %H:%M:%S")


def wrap(html: str) -> str:
    return f'<div class="bt">{html}</div>'


def dot(colour: str) -> str:
    return f'<span class="bt-dot" style="--c:{colour}"></span>'


def empty(text: str) -> str:
    return wrap(f'<div class="bt-empty">{escape(text)}</div>')


def monogram(name: str, known: bool) -> str:
    text = name.rsplit("_", 1)[-1][:3] if name.startswith("Person_") else name[:1].upper()
    return (f'<div class="bt-mono" style="--c:{KNOWN if known else UNKNOWN}">'
            f'{escape(text)}</div>')


def in_view(state: dict) -> list[dict]:
    return [p for p in state["active_people"] if state["written_at"] - p["last_seen"] < 4]


def headline(state: dict | None, stale: bool, now: float | None = None) -> tuple[str, str]:
    """(headline, line below it) saying who is where right now."""
    if state is None:
        return "The tracker has not run yet", "Start it with: python run_tracker_multi.py"
    if stale:
        return "The tracker is stopped", (f"Last report {ago(state['written_at'], now)}. "
                                          "Start it with: python run_tracker_multi.py")
    here = in_view(state)
    if not here:
        if not state["active_people"]:
            return "Nobody in view", "Nobody has been seen in the last 5 minutes."
        p = max(state["active_people"], key=lambda p: p["last_seen"])
        return "Nobody in view", (f"Last seen: {p['name']} at {p['location']}, "
                                  f"{ago(p['last_seen'], now)}.")
    if len(here) == 1:
        p = here[0]
        return f"{p['name']} is at {p['location']}", (
            "Recognised." if p["known"] else "Not enrolled. You can name them under People.")
    if len(here) == 2:
        return (f"{here[0]['name']} and {here[1]['name']} are in view",
                ", ".join(f"{p['name']} at {p['location']}" for p in here) + ".")
    places = Counter(p["location"] for p in here)
    return f"{len(here)} people in view", ", ".join(
        f"{n} at {place}" for place, n in places.most_common()) + "."


def visits(sightings: list[dict]) -> list[dict]:
    """Joins sightings (any order) into continuous visits: person, location, start, end."""
    out, latest = [], {}
    for s in sorted(sightings, key=lambda s: s["ts"]):
        visit = latest.get(s["person"])
        if (visit and visit["location"] == s["location"]
                and s["ts"] - visit["end"] <= MERGE_GAP_S):
            visit["end"] = s["ts"] + SIGHTING_S
        else:
            if visit:       # two bars for one person never overlap
                visit["end"] = min(visit["end"], s["ts"])
            visit = latest[s["person"]] = {"person": s["person"], "location": s["location"],
                                           "start": s["ts"], "end": s["ts"] + SIGHTING_S}
            out.append(visit)
        visit["known"] = bool(s["known"])
    return out


def timeline(sightings: list[dict], start: float, end: float, places: list[str],
             here: set[str] = frozenset(), limit: int = 12) -> str:
    """One lane per person, most recent first, with a bar for each visit."""
    colours = {p: LOCATION_COLOURS[i % len(LOCATION_COLOURS)] for i, p in enumerate(places)}
    lanes: dict = {}
    for v in visits(sightings):
        lanes.setdefault(v["person"], []).append(v)
    order = sorted(lanes, key=lambda p: lanes[p][-1]["end"], reverse=True)
    clock = "%H:%M" if end - start > 1200 else "%H:%M:%S"

    def at(ts):
        return min(100.0, max(0.0, 100 * (ts - start) / (end - start)))

    rows = []
    for person in order[:limit]:
        last = lanes[person][-1]
        bars = "".join(
            f'<div class="bt-bar" style="--c:{colours.get(v["location"], "#a9bec1")};'
            f'left:{at(v["start"]):.2f}%;width:{at(v["end"]) - at(v["start"]):.2f}%" '
            f'title="{escape(v["location"])}, '
            f'{datetime.fromtimestamp(v["start"]):%H:%M:%S} to '
            f'{datetime.fromtimestamp(min(v["end"], end)):%H:%M:%S}"></div>'
            for v in lanes[person])
        status = ("now" if person in here else
                  ago(min(end, last["end"] - SIGHTING_S), end))
        rows.append(
            f'<div class="bt-lane"><div class="bt-who">{monogram(person, last["known"])}'
            f'<div><div class="bt-name">{escape(person)}</div>'
            f'<div class="bt-sub">{escape(last["location"])}, {status}</div></div></div>'
            f'<div class="bt-track">{bars}</div></div>')
    marks = [datetime.fromtimestamp(start + (end - start) * i / 4).strftime(clock)
             for i in range(4)]
    axis = ("".join(f"<span>{m}</span>" for m in marks[:3])
            + f"<span><b style='font-weight:400'>{marks[3]}</b>now</span>")
    key = "".join(f'<span><i style="--c:{colours[p]}"></i>{escape(p)}</span>' for p in places)
    more = (f'<div class="bt-sub">{len(order) - limit} more people are not shown. '
            'Use Search to find them.</div>') if len(order) > limit else ""
    return wrap(f'<div class="bt-lanes">{"".join(rows)}'
                f'<div class="bt-lane bt-foot"><div></div><div class="bt-axis">{axis}</div></div>'
                f'{more}<div class="bt-key">{key}</div></div>')


def item_list(items: list[tuple[str, str]]) -> str:
    """Rows of (left HTML, right text). The left side must already be escaped."""
    return wrap('<ul class="bt-list">' + "".join(
        f'<li><span>{left}</span><span class="bt-soft">{escape(right)}</span></li>'
        for left, right in items) + "</ul>")


def clothing(row: dict) -> str:
    parts = [(row["upper"], "top"), (row["lower"], "legs")]
    return "".join(f'<span class="bt-swatch"><i style="--c:{CLOTHING.get(c, "#8f999c")}"></i>'
                   f'{escape(c)} {part}</span>' for c, part in parts if c) or "Not clear"


SOURCES = {"face": "Face", "recent": "Recent appearance", "track": "Followed from a face match",
           "unknown": "Not enrolled", "none": "Not enrolled"}


def sightings_table(rows: list[dict]) -> str:
    body = "".join(
        f'<tr><td>{when(r["ts"])}</td>'
        f'<td><span class="bt-state" style="color:var(--text)">'
        f'{dot(KNOWN if r["known"] else UNKNOWN)}{escape(r["person"])}</span></td>'
        f'<td>{escape(r["location"])}</td><td>{clothing(r)}</td>'
        f'<td>{escape(SOURCES.get(r["source"], r["source"]))}</td>'
        f'<td>{format(r["confidence"], ".2f") if r["confidence"] else ""}</td></tr>'
        for r in rows)
    heads = ("Time", "Person", "Location", "Clothing", "Recognised by", "Match score")
    return wrap('<div class="bt-scroll" tabindex="0"><table class="bt-table"><thead><tr>'
                + "".join(f"<th>{h}</th>" for h in heads)
                + f"</tr></thead><tbody>{body}</tbody></table></div>")
