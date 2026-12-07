"""Translate recognized bilingual phrasing into bounded DSP recipes."""
import re

from .sections import NUM

SECONDS = r"\s*(?:seconds?\b|s\b|秒)"


def phrases(text):
    materials = re.fullmatch(r"(?:combine\s+|串联\s*)[\"“]([^\"”]{2,80})[\"”]\s*(?:and|和|与)\s*"
                             r"[\"“]([^\"”]{2,80})[\"”]\s*(?:;|；)\s*([^;；]+)(?:;|；)\s*([^;；]+)", text)
    if materials:
        names, specs = materials.groups()[:2], materials.groups()[2:]
        phases, offset = [], 0
        for name, spec in zip(names,specs):
            pair = re.fullmatch(rf"\s*({NUM}){SECONDS}\s*(?:at\s+gain|增益)\s*({NUM})\s*", spec)
            if not pair or not .1 <= float(pair[1]) <= 10 or not 0 <= float(pair[2]) <= 2:
                raise ValueError("For each material specify duration (0.1–10 s) and gain (0–2)")
            length, gain = map(float,pair.groups())
            phases.append(dict(effect="library",query=name,offset_s=offset,end_s=offset+length,gain=gain))
            offset += length
        return "library_sequence", phases
    tail = re.search(rf"(?:last|final|最后|末尾)\s*({NUM}|one|一){SECONDS}", text)
    if tail and re.search(r"减弱|降低|weaker|soften|quieter|reduce|attenuate", text):
        length = 1 if tail[1] in {"one", "一"} else float(tail[1])
        relative = re.search(rf"({NUM})\s*[%％]", text)
        gain = 1-float(relative[1])/100 if relative else .5
        if not 0 <= gain < 1:
            raise ValueError("A reduction needs a percentage greater than 0 and at most 100")
        return "tail_gain", [{"effect":"gain", "tail_s":length, "gain":gain}]
    overlay = re.search(r"已有|当前|existing|current", text) and re.search(r"加入|插入|add|overlay|insert", text)
    if overlay and re.search(r"撞击|冲击|impacts?|hits?", text):
        positions = re.search(rf"(?:at\s+|在\s*|的\s*)(?:第\s*)?({NUM}|second|fourth|二|四){SECONDS}?\s*"
                              rf"(?:and|和|及|、)\s*(?:第\s*)?({NUM}|second|fourth|二|四){SECONDS}", text)
        if positions:
            ordinal = {"second":2, "fourth":4, "二":2, "四":4}
            return "overlay_impacts", [{"effect":"impact", "offset_s":ordinal[x] if x in ordinal else float(x)}
                                       for x in positions.groups()]
        raise ValueError("Give two impact positions, for example: add impacts to the current signal at 2 and 4 seconds")
    charge = re.search(r"能量.*(?:蓄积|蓄力|充能)|energy.*(?:charge|build)", text)
    if charge and re.search(r"中间|middle", text):
        total = re.search(rf"({NUM}){SECONDS}", text)
        ramp = re.search(rf"(?:前|first\s+)({NUM}){SECONDS}", text)
        if not total or not ramp or not re.search(r"冲击|impact", text) or not re.search(r"衰减|decay", text):
            raise ValueError("Specify total duration, first-stage duration, and an impact with decay")
        end, split = float(total[1]), float(ramp[1])
        if not .1 <= split <= end-.42 or end > 10:
            raise ValueError("Leave at least 0.42 seconds for the middle and final stages, within 10 seconds")
        return "charge_sequence", [dict(effect=effect, offset_s=a, end_s=b, frequency_hz=hz,
                                        end_hz=finish, amplitude=gain)
                                   for effect,a,b,hz,finish,gain in (
                                       ("sweep",0,split,55,155,.36),("sine",split,end-.32,225,225,.24),
                                       ("impact",end-.32,end,145,145,.7))]
    return None, []
