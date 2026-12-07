"""Offline plans and deterministic, bounded correction proposals."""
import re

from .schemas import step


def operation(id, operator, inputs=(), **parameters):
    return {"id": id, "type": operator, "inputs": list(inputs), "parameters": parameters}


def recipe(id, purpose, inputs, *operations):
    return step(id, "execute_recipe", purpose, inputs=inputs, operations=list(operations))


def taps(n, seconds=None, rhythm=None, frequency=None):
    width = min(.12, seconds / (2 * n) if seconds else .12)
    if width < .1:
        raise ValueError("requested event density exceeds the available impact primitive")
    gap = max(.0, 1 / rhythm - width) if rhythm else .26
    if seconds and n > 1:
        gap = min(gap, (seconds-width*n)/(n-1))
    ops = [operation("tap", "generate_dsp", kind="impact", seconds=width, frequency_hz=frequency or 170, amplitude=.48),
           operation("pair", "repeat", ["tap"], count=n, gap_s=gap)]
    if seconds:
        ops.append(operation("length", "adjust_duration", ["pair"], seconds=seconds))
    return ops


def plan(intent, current=None):
    op = intent.operation
    if op in {"undo", "redo"}:
        return []
    if op in {"save", "export"}:
        name = re.sub(r"^(?:save\b|保存)\s*", "", intent.user_message.strip(), flags=re.I) or "Designed haptic effect"
        return [step("asset", "save_asset", "Save the selected version", signal="$current", name=name)] if op == "save" else [
            step("artifact", "export_asset", "Export the selected waveform", signal="$current")]
    if op in {"analyze", "compare"}:
        result = [step("measure", "analyze_haptic", "Measure selected waveform", signal="$current"),
                  step("describe", "describe_haptic", "Read bilingual description", signal="$current"),
                  step("neighbors", "retrieve_similar", "Retrieve physically similar materials", signal="$current", top_k=4)]
        if op == "compare":
            result.append(step("previous_measure", "analyze_haptic", "Measure previous version", signal="$previous"))
        return result
    if op == "retrieve":
        query = intent.generation_prompt_en or intent.user_message
        query = re.sub(r"^(?:find|search|retrieve|查找|搜索|检索|寻找)\s*", "", query, flags=re.I)
        return [step("matches", "search_library", "Search the session library", query=query, top_k=4)]
    if op == "edit":
        return edit(intent, current)
    if intent.change == "multiple_carriers":
        raise ValueError("For offline multi-frequency design specify each section as start–end seconds: carrier Hz")
    if intent.change == "library_sequence":
        first, second = intent.phases
        return [step("first", "search_library", "Resolve the first requested material", query=first["query"], top_k=1),
                step("second", "search_library", "Resolve the second requested material", query=second["query"], top_k=1),
                recipe("design", "Adjust each material before appending it in order", {"a":"$first.asset","b":"$second.asset"},
                       operation("length_a","adjust_duration",["a"],seconds=first["end_s"]),
                       operation("length_b","adjust_duration",["b"],seconds=second["end_s"]-second["offset_s"]),
                       operation("gain_a","gain",["length_a"],gain=first["gain"]),
                       operation("gain_b","gain",["length_b"],gain=second["gain"]),
                       operation("join","concatenate",["gain_a","gain_b"]))]
    if intent.change in {"timed_design", "charge_sequence"}:
        offsets = [round(row["offset_s"]*8000)/8000 for row in intent.phases]
        sections = [operation(f"section{i}", "generate_dsp",
                              kind="sine" if row["effect"]=="silence" else row["effect"],
                              seconds=round(row["end_s"]*8000)/8000-offsets[i],
                              frequency_hz=row["frequency_hz"], end_hz=row["end_hz"], amplitude=row["amplitude"],
                              **({"envelope":[[0,.1],[1,1]]} if intent.change == "charge_sequence" and i == 0 else {}))
                    for i,row in enumerate(intent.phases)]
        return [recipe("design", "Render and position the requested timed sections", {}, *sections,
                       operation("join","mix",[row["id"] for row in sections],offsets_s=offsets,
                                 **({"gains":[1]*len(sections)} if intent.change == "charge_sequence" else {})))]
    duration = intent.duration_s or intent.defaults["duration_s"]
    if intent.strategy == "ai-first":
        if intent.modality == "audio":
            return [step("generation", "generate_audio", "Generate and score Sound2Hap candidates",
                         audio="$audio", mode="standard")]
        if not intent.generation_prompt_en:
            raise ValueError("an English generation description is required")
        return [step("generation", "generate_text", "Generate diverse HapticGen candidates",
                     text=intent.generation_prompt_en, duration_s=min(5, max(1, duration)), mode="standard")]
    scene = intent.scene
    if scene == "dragon landing":
        if duration < .24:
            raise ValueError("impact and aftershock need at least .24 seconds")
        return [step("impact", "search_library", "Find a short, sharp initial strike", query="short sharp impact", top_k=3),
                step("rumble", "search_library", "Find a low continuous rumble", query="long low rumble", top_k=3),
                recipe("design", "Fade and overlay the follow-through behind the impact",
                       {"hit": "$impact.asset", "rumble": "$rumble.asset"},
                       operation("tail", "adjust_duration", ["rumble"], seconds=duration-.12),
                       operation("fade", "fade_out", ["tail"], seconds=min(.35, (duration-.12)/2)),
                       operation("mix", "mix", ["hit", "fade"], offsets_s=[0, .12], gains=[1.05, .72]))]
    if scene == "engine acceleration":
        if duration < .6:
            raise ValueError("ignition and acceleration need at least .6 seconds")
        shifts = [part["offset_s"] for part in intent.phases if part["effect"]=="gear shift"]
        if len(shifts) == 2:
            if duration < 1.4:
                raise ValueError("Ignition and two gear shifts require at least 1.4 seconds")
            return [recipe("design", "Build ignition and acceleration with two timed shift transients", {},
                           operation("ignition","generate_dsp",kind="am",seconds=.44,frequency_hz=52,
                                     amplitude=.18,rhythm_hz=6),
                           operation("motor","generate_dsp",kind="sweep",seconds=duration-.44,frequency_hz=65,
                                     end_hz=210,amplitude=.28,envelope=[[0,.4],[1,1]]),
                           operation("shift","generate_dsp",kind="impact",seconds=.14,frequency_hz=148,amplitude=.42),
                           operation("join","mix",["ignition","motor","shift","shift"],
                                     offsets_s=[0,.44,*shifts],gains=[1,1,1,1]))]
        if shifts:
            return [recipe("design","Place the shift impact over the engine sweep",{},
                           operation("motor","generate_dsp",kind="sweep",seconds=duration,frequency_hz=52,end_hz=205,
                                     amplitude=.36,envelope=[[0,.45],[.44,1],[.49,.23],[.57,.7],[1,1]]),
                           operation("shift","generate_dsp",kind="impact",seconds=.14,frequency_hz=148,amplitude=.55),
                           operation("join","mix",["motor",*["shift"]*len(shifts)],offsets_s=[0,*shifts]))]
        return [recipe("design", "Render ignition, then an accelerating engine sweep", {},
                       operation("ignition", "generate_dsp", kind="am", seconds=.44, frequency_hz=52,
                                 amplitude=.22, rhythm_hz=6),
                       operation("sweep", "generate_dsp", kind="sweep", seconds=duration-.44, frequency_hz=65,
                                 end_hz=210, amplitude=.48, envelope=[[0,.40],[1,1]]),
                       operation("finish", "concatenate", ["ignition", "sweep"]))]
    if scene == "energy charge":
        if duration < .3:
            raise ValueError("charge and impact need at least .3 seconds")
        intent.phases[-1]["offset_s"] = duration-.16
        return [step("strike", "search_library", "Find a short release impact", query="short sharp impact", top_k=3),
                recipe("design", "Build a rising sweep and append a short release", {"hit": "$strike.asset"},
                       operation("charge", "generate_dsp", kind="sweep", seconds=duration-.16, frequency_hz=62,
                                 end_hz=365, amplitude=.68, envelope=[[0,.08],[.5,.4],[1,1]]),
                       operation("strike", "adjust_duration", ["hit"], seconds=.16),
                       operation("finish", "concatenate", ["charge", "strike"]))]
    if scene == "layered impact":
        if duration < .3:
            raise ValueError("The background and impact need at least 0.3 seconds")
        return [recipe("design","Overlay a brief impact on a continuous DSP carrier",{},
                       operation("carrier","generate_dsp",kind="sine",seconds=duration,frequency_hz=intent.frequency_hz or 70,amplitude=.21),
                       operation("impact","generate_dsp",kind="impact",seconds=.13,frequency_hz=147,amplitude=.48),
                       operation("join","mix",["carrier","impact"],offsets_s=[0,intent.phases[1]["offset_s"]]))]
    if intent.events:
        return [recipe("design", "Construct discrete impacts at a measurable cadence", {},
                       *taps(intent.events, intent.duration_s, intent.rhythm_hz, intent.frequency_hz))]
    # For a new sine, the oscillator amplitude is already an upper bound on its peak.
    peak = next((rule["max"] for rule in intent.hard_constraints if rule["kind"] == "peak"), 1)
    params = {"kind": "sine", "seconds": duration, "amplitude": min(intent.defaults["amplitude"],peak*.9999),
              "frequency_hz": intent.frequency_hz or intent.defaults["frequency_hz"]}
    if intent.envelope:
        params["envelope"] = [[0,.1],[1,1]] if intent.envelope == "increasing" else [[0,1],[1,.1]]
    return [step("design", "generate_dsp", "Render the requested controlled carrier and envelope", **params)]


def edit(intent, current):
    if current is None:
        raise ValueError("edit requires a selected signal")
    seconds = current["properties"]["duration_s"]
    change = intent.change
    if change == "overlay_impacts":
        offsets = [row["offset_s"] for row in intent.phases]
        if not 0 <= offsets[0] < offsets[-1] <= seconds-.12 or offsets[-1]-offsets[0] < .12:
            raise ValueError("Impact positions must be ordered, at least 0.12 seconds apart and fit within the signal")
        for phase in intent.phases:
            phase["end_s"] = phase["offset_s"]+.12
        return [recipe("edit", "Overlay two brief impacts on the selected waveform", {"original":"$current"},
                       operation("hit", "generate_dsp", kind="impact", seconds=.12, frequency_hz=148, amplitude=.32),
                       operation("join", "mix", ["original","hit","hit"], offsets_s=[0,*offsets],
                                 gains=[1,1,1], headroom=1))]
    if change in {"window_edit", "tail_gain", "fractional_window"}:
        part = intent.phases[0]
        if change == "tail_gain":
            if not 1/8000 <= part["tail_s"] <= seconds:
                raise ValueError("The requested tail must fit within the selected signal")
            part.update(offset_s=seconds-part["tail_s"], end_s=seconds)
        a,b = (round(part[key]*8000)/8000 for key in ("offset_s","end_s"))
        if b > seconds:
            raise ValueError("The edit time range exceeds the selected signal")
        nodes, parts = [], []
        if a > 0:
            nodes.append(operation("head","crop",["original"],start_s=0,end_s=a))
            parts.append("head")
        if part["effect"] == "gain":
            nodes.extend([operation("window","crop",["original"],start_s=a,end_s=b),
                          operation("changed","gain",["window"],gain=part["gain"])])
        else:
            hz, end = part["frequency_hz"], part["end_hz"]
            nodes.append(operation("changed","generate_dsp",kind="sine" if hz==end else "sweep",
                                   seconds=b-a,frequency_hz=hz,end_hz=end,
                                   amplitude=min(.9,current["properties"]["peak_relative"])))
        parts.append("changed")
        if b < seconds:
            nodes.append(operation("tail","crop",["original"],start_s=b,end_s=seconds))
            parts.append("tail")
        return [recipe("edit","Change the selected sample window and preserve the surrounding samples",
                       {"original":"$current"},*nodes,operation("join","concatenate",parts))]
    if change == "gain":
        peak = current["properties"]["peak_relative"]
        amount = re.search(r"(\d+(?:\.\d+)?)\s*%", intent.user_message)
        fraction = float(amount[1])/100 if amount else .2 if intent.intensity == "lower" else .25
        if fraction > (1 if intent.intensity == "lower" else 7):
            raise ValueError("The requested percentage is outside the supported gain range")
        gain = 1-fraction if intent.intensity=="lower" else 1+fraction
        if amount is None and intent.intensity!="lower":
            gain = min(gain, .98/max(peak,.001))
        return [step("edit", "apply_gain", "Apply a headroom-aware relative gain", signal="$current", gain=gain)]
    if change == "duration" and intent.duration_s:
        target = intent.duration_s
        if target <= seconds or intent.scene != "engine acceleration" or target-seconds < .1:
            return [step("edit", "adjust_duration", "Crop or zero-pad to the requested total duration",
                         signal="$current", seconds=target)]
        return [recipe("edit", "Keep the original acceleration and append a running engine tail", {"original": "$current"},
                       operation("tail", "generate_dsp", kind="sweep", seconds=target-seconds, frequency_hz=202,
                                 end_hz=218, amplitude=min(.9, current["properties"]["peak_relative"]),
                                 envelope=[[0,.7],[.1,1],[1,1]]),
                       operation("join", "concatenate", ["original","tail"]))]
    if change == "tail_frequency" and intent.scene == "engine acceleration" and seconds >= .5:
        split = round(seconds*.65*8000) / 8000
        end_hz = intent.frequency_hz or 295
        return [recipe("edit", "Replace only the engine tail with a higher-frequency sweep", {"original": "$current"},
                       operation("head", "crop", ["original"], start_s=0, end_s=split),
                       operation("tail", "generate_dsp", kind="sweep", seconds=seconds-split,
                                 frequency_hz=max(1, .80*end_hz), end_hz=end_hz,
                                 amplitude=min(.9, current["properties"]["peak_relative"]),
                                 envelope=[[0,.65],[.1,1],[1,1]]),
                       operation("join", "concatenate", ["head","tail"]))]
    if change == "append_impacts":
        return [recipe("edit", "Append discrete impacts after the selected signal", {"original": "$current"},
                       *taps(intent.events or 2),
                       operation("join", "concatenate", ["original", "pair"]))]
    if change == "envelope" and intent.envelope:
        points = [[0,.15],[1,1]] if intent.envelope == "increasing" else [[0,1],[1,.15]]
        return [step("edit", "apply_envelope", "Apply a deterministic envelope", signal="$current", points=points)]
    raise ValueError("unsupported edit; use total duration, overall gain, fade, append impacts, or an engine tail sweep")


def repair(candidate, intent, attempt):
    failed = {item["kind"]: item["requirement"] for item in candidate["constraints"]["checks"]
              if item["status"] == "fail" and item["severity"] == "hard"}
    if not failed:
        return None
    if "events" in failed and intent.events:
        return recipe(f"repair{attempt}", "Construct a separate DSP impact candidate for the event constraint", {},
                      *taps(intent.events, intent.duration_s, intent.rhythm_hz, intent.frequency_hz))
    if "duration_s" in failed and intent.duration_s:
        return step(f"repair{attempt}", "adjust_duration", "Match the explicit output duration",
                    signal="$current", seconds=intent.duration_s)
    if "peak" in failed:
        gain = failed["peak"]["max"] / candidate["properties"]["peak_relative"] * .9999
        return step(f"repair{attempt}", "apply_gain", "Apply an explicit gain from the measured peak",
                    signal="$current", gain=gain)
    if "rms" in failed and candidate["properties"]["rms_relative"] > 0:
        return step(f"repair{attempt}", "apply_gain", "Match the requested RMS ceiling from the measured signal",
                    signal="$current", gain=failed["rms"]["max"]/candidate["properties"]["rms_relative"]*.9999)
    return None
