"""Conservative bilingual parsing for the hosted safety policy and offline planner."""
from dataclasses import asdict
import re

from .schemas import DesignIntent
from .sections import timed_design, window_edit
from .choreography import phrases

DIGITS = dict(zip("一二两三四五六七八九十", (1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10)))
WORDS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
VALUE = r"(?:\d+(?:\.\d+)?|一|二|两|三|四|五|六|七|八|九|十|one|two|three|four|five|six|seven|eight|nine|ten)"
VAL = f"({VALUE})"
TIME_UNIT = r"(?:秒|seconds?\b|secs?\b|s\b)"
TIME_SPAN = re.compile(rf"(?:\b(?:between|from)\s+)?({VALUE})\s*(?:{TIME_UNIT})?\s*"
                       rf"(?:\b(?:and|to)\b|至|到|[–—-])\s*({VALUE})\s*{TIME_UNIT}")
DENOMINATORS = {"half":2, "third":3, "quarter":4, "fourth":4, "fifth":5}
SCENES = (
    (r"巨龙.*(?:落地|着陆)|dragon.*(?:land|impact)", "dragon landing", "Heavy impact followed by a low-frequency aftershock"),
    (r"发动机|引擎|赛车|engine|racing|motor", "engine acceleration", "A racing engine starts and gradually increases in frequency and intensity"),
    (r"蓄力|充能|energy.*charg|sci.fi", "energy charge", "An increasing frequency sweep that grows stronger and ends with a short impact"),
    (r"(?:背景|底噪).*(?:叠加|加上).*(?:冲击|脉冲)|background.*(?:overlay|with).*(?:impacts?|pulses?)",
     "layered impact", "A continuous background vibration underneath a brief impact"),
    (r"敲击|敲打|短促|\btaps?\b|\bknocks?\b", "short taps", "Two short taps"),
)


def quantity(pattern, text):
    match = re.search(pattern, text)
    if match is None:
        return None
    return scalar(match.group(1))


def scalar(value):
    return DIGITS.get(value) or WORDS.get(value) or float(value)


def parse(message, current, previous_intent, budget, *, audio=False, waveform=False):
    text = message.casefold().strip()
    text = re.sub(r"^(?:please\b[ ,]*|(?:could|can) you\s+|请(?:帮我)?\s*)", "", text)
    timed = timed_design(text, budget.max_output_seconds)
    window = window_edit(text, budget.max_output_seconds)
    if (timed or window) and audio:
        raise ValueError("Detach the audio to use a timed DSP design or edit")
    if timed:
        duration = timed[-1]["end_s"]
        rules = [{"kind":"duration_s","min":duration-1/8000,"max":duration+1/8000}]
        rules.extend({"kind":"window_peak","min":0,"max":0,"start_s":row["offset_s"],"end_s":row["end_s"]}
                     for row in timed if row["effect"]=="silence")
        return DesignIntent(message, "create", message, current_signal=current, duration_s=duration,
                            phases=timed, hard_constraints=rules, strategy="dsp-first", change="timed_design",
                            budget=asdict(budget))
    if window:
        return DesignIntent(message, "edit", message, current_signal=current, phases=[window],
                            missing=[] if current else ["current signal"], change="window_edit", budget=asdict(budget))
    change, phases = phrases(text)
    if change:
        if audio:
            raise ValueError("Detach the audio to use this deterministic arrangement")
        duration = phases[-1].get("end_s")
        if duration is not None and duration > budget.max_output_seconds:
            raise ValueError("Requested duration exceeds the output budget")
        rules = [{"kind":"duration_s","min":duration-1/8000,"max":duration+1/8000}] if duration else []
        return DesignIntent(message, "create" if duration else "edit", message, current_signal=current,
                            phases=phases, change=change, duration_s=duration, hard_constraints=rules,
                            missing=[] if duration or current else ["current signal"], budget=asdict(budget))
    operation, change = "create", None
    for name, pattern in (
        ("undo", r"^(?:undo\b|恢复到|恢复之前|撤销|回退)"),
        ("redo", r"^(?:redo\b|重做|前进)"),
        ("save", r"^(?:save\b|保存)"),
        ("export", r"^(?:export\b|导出)"),
        ("compare", r"^(?:compare\b|比较|对比)"),
        ("analyze", r"^(?:analy[sz]e\b|describe\b|分析|描述|理解)"),
        ("retrieve", r"^(?:find\b|search\b|retrieve\b|查找|搜索|检索|寻找)"),
    ):
        if re.search(pattern, text):
            operation = name
            break
    if operation == "create":
        for change_type, pattern in (
            ("tail_frequency", r"(?:后段|尾段|结尾).*(?:频率|赫兹)|(?:tail|later|end).*(?:frequency|pitch)|(?:frequency|pitch).*(?:tail|later|end)"),
            ("append_impacts", r"(?:最后|末尾|结尾).*(?:加|追加).*(?:冲击|敲击|轻触|脉冲)|(?:append|add).*(?:impact|tap).*(?:end|tail)|^(?:再加|追加|add\s+(?:one|a|1)\s+).*(?:脉冲|敲击|轻触|冲击|tap|pulse|impact)"),
            ("unsupported", r"替换|替代|中段|前段|replace|middle|first phase|last phase"),
            ("duration", r"延长|缩短|调整.*时长|时长.*(?:改|设)|extend\b|shorten\b|duration to|make it .*seconds"),
            ("gain", r"更强|更弱|减弱一点|^(?:把.*)?(?:增强|加强|降低.*强度|提高.*强度)|stronger|weaker|increase.*intensity|reduce.*intensity"),
            ("envelope", r"^(?:fade|淡出|淡入|渐弱|渐强)"),
            ("unsupported", r"^(?:edit\b|change\b|modify\b|修改|调整)"),
        ):
            if re.search(pattern, text):
                operation, change = "edit", change_type
                break
    interval_pattern = r"(?:pulse interval|tap interval|脉冲间隔|敲击间隔)\s*(?:为|of|:|：)?\s*" + VAL + r"\s*(?:秒|seconds?\b|s\b)"
    interval = quantity(interval_pattern, text)
    time_span = TIME_SPAN.search(text)
    duration_text = TIME_SPAN.sub(" ", re.sub(interval_pattern, "", text))
    duration = quantity(VAL + r"[\s-]*" + TIME_UNIT, duration_text)
    if interval is not None and not .15 <= interval <= budget.max_output_seconds:
        raise ValueError("Pulse interval must be 0.15 seconds or longer within the output budget")
    rhythm = quantity(VAL + r"\s*(?:hz|赫兹)\s*(?:rhythm|节奏)", text)
    carriers = {scalar(value) for value in re.findall(VAL + r"\s*(?:hz\b|赫兹)", text)} if not rhythm else set()
    frequency = next(iter(carriers)) if len(carriers)==1 else None
    count = quantity(VAL + r"\s*(?:次|下|个(?=\s*(?:脉冲|敲击|轻触|冲击))|(?:(?:short|quick|strong)\s+)?"
                     r"(?:taps?|knocks?|pulses?|impacts?|events?)\b)", text)
    if change == "append_impacts" and count is None and re.search(r"\badd\s+(?:a|an)\b", text):
        count = 1
    if count is not None and (not 1 <= count <= 16 or int(count) != count):
        raise ValueError("event count must be an integer in [1, 16]")
    if interval is not None and count is None:
        raise ValueError("Specify how many pulses to use with the requested pulse interval")
    if duration is not None and not .1 <= duration <= budget.max_output_seconds:
        raise ValueError("requested duration is outside the output budget")
    if any(not 1 <= carrier <= 3999 for carrier in carriers):
        raise ValueError("frequency is outside the DSP carrier range")
    recognized = next(((name, english) for pattern, name, english in SCENES if re.search(pattern, text)),
                      (None, None))
    scene, english = recognized
    if scene == "short taps" and count and count != 2:
        english = f"{int(count)} short taps"
    if english is None and text.isascii():
        english = " ".join(message.split())
    soft = []
    intensity = ("lower" if re.search(r"更弱|减弱|降低.*强度|weaker|reduce.*intensity", text) else
                 "higher" if re.search(r"更强|增强|加强|提高.*强度|强烈|猛烈|strong|forceful", text) else None)
    local_gain = None
    if operation=="edit" and time_span:
        fraction = re.search(rf"\b(?:{VAL}\s+)?(half|third|quarter|fourth|fifth)s?\s+as\s+(?:strong|intense|loud)\b",text)
        chinese = re.search(rf"{VAL}分之{VAL}",text)
        ratio = ((scalar(fraction[1]) if fraction[1] else 1)/DENOMINATORS[fraction[2]] if fraction else
                 scalar(chinese[2])/scalar(chinese[1]) if chinese and scalar(chinese[1])>0 else None)
        if ratio is not None and 0 < ratio < 1:
            a,b = map(scalar,time_span.groups())
            if not 0 <= a < b <= budget.max_output_seconds:
                raise ValueError("The requested attenuation window is outside the output budget")
            intensity,change = "lower","fractional_window"
            local_gain = {"effect":"gain","offset_s":a,"end_s":b,"gain":ratio}
    env = ("decreasing" if re.search(r"渐弱|淡出|fade out|decrescendo", text) else
           "increasing" if re.search(r"渐强|淡入|逐渐增强|crescendo|fade in", text) else None)
    if intensity:
        soft.append({"kind": "relative_intensity", "value": intensity})
    if env:
        soft.append({"kind": "envelope", "value": env})
    if rhythm:
        soft.append({"kind": "rhythm_hz", "value": rhythm})
    if interval:
        rhythm = 1/interval
    intent = DesignIntent(message, operation, message, scene, "audio" if audio else "waveform" if waveform else "text",
                          current, duration, intensity, frequency, int(count) if count else None, rhythm,
                          envelope=env, soft_goals=soft, generation_prompt_en=english, change=change,
                          budget=asdict(budget))
    if operation == "edit" and previous_intent:
        intent.target_effect = previous_intent["target_effect"]
        intent.scene = previous_intent["scene"]
        intent.generation_prompt_en = previous_intent["generation_prompt_en"]
        intent.hard_constraints = [rule.copy() for rule in previous_intent["hard_constraints"]]
        intent.exclusions = previous_intent["exclusions"].copy()
        intent.soft_goals = [goal.copy() for goal in previous_intent["soft_goals"]
                             if goal["kind"] not in {item["kind"] for item in soft}] + soft
    if local_gain:
        intent.phases = [local_gain]
    excludes_ai = bool(re.search(r"(?:no|without|avoid)\s+ai|不用\s*ai|不要\s*ai", text))
    if excludes_ai:
        intent.exclusions.append("AI generation")
    elif re.search(r"不要|不得|不能|无(?:高频|低频)|\b(?:no|without|avoid)\b", text):
        intent.exclusions.append(message)
        intent.hard_constraints.append({"kind": "perceptual", "value": "exclusion: " + message})
    if re.search(r"人体|舒服|不刺痛|舒适|真实感觉|comfort|feel realistic|perceptual", text):
        intent.hard_constraints.append({"kind": "perceptual", "value": "perceptual quality"})
    peak = quantity(r"(?:peak|峰值)(?:\s*(?:below|under|<=|不超过|小于|低于))?\s*" + VAL, text)
    rms = quantity(r"(?:rms|均方根)\s*(?:below|under|<=|不超过|小于|低于)\s*" + VAL, text)
    for kind, value, tolerance in (
        ("duration_s", duration, 1/8000), ("dominant_hz", frequency if change != "tail_frequency" else None, 2),
        ("events", count if change != "append_impacts" else None, 0),
        ("peak", peak, 0),
        ("rms", rms, 0), ("pulse_interval_s", interval, .025),
    ):
        if value is not None:
            if kind in {"peak","rms"} and not 0 <= value <= 1:
                raise ValueError("Peak and RMS must be full-scale fractions between 0 and 1")
            intent.hard_constraints = [rule for rule in intent.hard_constraints if rule["kind"] != kind]
            intent.hard_constraints.append({"kind": kind, "min": 0 if kind in {"peak","rms"} else max(0, value - tolerance),
                                            "max": value + tolerance})
    if len(intent.hard_constraints) > 14:
        raise ValueError("too many retained design constraints")
    if operation == "create":
        explicit_ai = bool(re.search(r"\bai\b|hapticgen|模型生成|音频驱动|sound2hap", text))
        dsp_only = excludes_ai or bool(re.search(r"\bdsp\b", text))
        if audio and dsp_only:
            intent.missing.append("audio-driven design requires Sound2Hap; allow AI or request a DSP sketch")
        if not dsp_only and not (interval and count and not audio and not explicit_ai) and (audio or explicit_ai or scene == "short taps" and count or
                             scene is None and not carriers and not env and count is None):
            intent.strategy = "ai-first"
            if not audio and not english:
                intent.missing.append("English model prompt; provide an English description or configure OpenAI planning")
        intent.defaults = {"duration_s": 3 if scene in {"dragon landing", "energy charge"} else 2,
                           "amplitude": .6 if intensity == "higher" else .4, "frequency_hz": 100}
        if len(carriers)>1:
            intent.change = "multiple_carriers"
        if scene == "dragon landing":
            intent.phases = [{"effect": "impact", "offset_s": 0}, {"effect": "low-frequency aftershock", "offset_s": .12}]
        elif scene == "energy charge":
            intent.phases = [{"effect": "rising sweep and crescendo", "offset_s": 0}, {"effect": "final impact"}]
        elif scene == "engine acceleration":
            intent.phases = [{"effect": "ignition", "offset_s": 0}, {"effect": "accelerating sweep", "offset_s": .44}]
            if re.search(r"换挡|gear\s*shift", text):
                positions = (.37,.69) if re.search(r"两次换挡|二次换挡|(?:two|2)\s+gear\s*shifts?", text) else (.48,)
                intent.phases.extend({"effect":"gear shift","offset_s":(duration or 2)*point,"end_s":(duration or 2)*point+.14}
                                     for point in positions)
        elif scene == "layered impact":
            intent.phases = [{"effect":"background","offset_s":0},{"effect":"impact","offset_s":(duration or 2)*.48}]
    if operation == "retrieve":
        intent.strategy = "library-first"
    if operation in {"edit", "analyze", "compare", "save", "export"} and not current:
        intent.missing.append("current signal")
    return intent
