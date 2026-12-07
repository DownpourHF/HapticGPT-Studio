"""Bounded bilingual syntax for precisely timed designs and edits."""
import re

NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
RANGE = rf"(?P<start>{NUM})\s*(?:-|–|to|至|到)\s*(?P<end>{NUM})\s*(?:seconds?|s\b|秒)"
FREQ = rf"(?P<hz>{NUM})(?:\s*(?:to|至|到)\s*(?P<end_hz>{NUM}))?\s*(?:hz\b|赫兹)"
WINDOW = re.compile(
    rf"^(?:(?:set\s+)?(?:gain|增益)(?:\s*(?:to|为|到))?\s*(?P<gain>{NUM})|"
    rf"(?:replace\s+with|替换为)\s*{FREQ})\s*(?:from\s+|在\s*)?{RANGE}$"
)


def bounds(match, limit):
    a, b = float(match["start"]), float(match["end"])
    if not 0 <= a < b <= limit or round(a*8000) == round(b*8000):
        raise ValueError("Time range must be ordered and lie within the available duration")
    return a, b


def timed_design(text, limit):
    if not re.match(RANGE + r"\s*[:：]", text):
        return None
    parts = re.split("[;；]", text)
    if not 1 <= len(parts) <= 6:
        raise ValueError("Use one to six timed sections")
    phases = []
    for part in parts:
        row = re.fullmatch(RANGE + rf"\s*[:：]\s*(?:{FREQ}|(?P<quiet>silence|静音)|"
                          rf"(?P<impact>impact|冲击)(?:\s+(?P<strength>{NUM}))?)", part.strip())
        if row is None:
            raise ValueError("Use timed sections such as 0-1 s: 80 Hz; 1-2 s: impact 0.5")
        a,b = bounds(row, limit)
        hz = float(row["hz"] or 145)
        finish = float(row["end_hz"] or hz)
        amp = float(row["strength"] or .4)
        if round((b-a)*8000) < 800 or not 1 <= hz <= 3999 or not 1 <= finish <= 3999 or not 0 < amp <= .9:
            raise ValueError("Sections need at least 0.1 s, 1–3999 Hz and impact strength between 0 and 0.9")
        if phases and round(a*8000) < round(phases[-1]["end_s"]*8000):
            raise ValueError("Timed sections must be ordered and nonoverlapping")
        phases.append({"effect":"silence" if row["quiet"] else "impact" if row["impact"] else
                       "sweep" if hz != finish else "sine", "offset_s":a, "end_s":b,
                       "frequency_hz":hz, "end_hz":finish, "amplitude":0 if row["quiet"] else amp})
    return phases


def window_edit(text, limit):
    row = WINDOW.fullmatch(text)
    if row is None:
        return None
    a,b = bounds(row, limit)
    if row["gain"] is not None:
        gain = float(row["gain"])
        if not 0 <= gain <= 8:
            raise ValueError("Gain must be between 0 and 8")
        return {"effect":"gain","offset_s":a,"end_s":b,"gain":gain}
    start = float(row["hz"])
    end = float(row["end_hz"] or start)
    if not 1 <= start <= 3999 or not 1 <= end <= 3999 or round((b-a)*8000) < 800:
        raise ValueError("A replacement carrier needs at least 0.1 s and 1–3999 Hz")
    return {"effect":"carrier","offset_s":a,"end_s":b,"frequency_hz":start,"end_hz":end}
