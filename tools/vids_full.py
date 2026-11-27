"""Assemble the 88 s Google Vids version of the film, mix the dialogue, and build the
Blender-vs-Vids comparison.

Stages (run all with no argument, or name them):
  video     cut the 16 Vids clips to the film's shot lengths (crop 1920x804) -> build/vids/video_bg.mov
  dialogue  process each AI Studio line (EQ, compression, room, chorus) -> build/vids/proc/*.wav
  mix       duck the clip audio under the dialogue, mux Korean subtitles -> out/vids_full.mp4
  compare   Blender frames (top) vs Vids (bottom), 1280x1072 -> out/compare_full.mp4
  check     whisper + volumedetect on every dialogue window of the final mix -> build/vids/check.json

Inputs: ai/clips/vids_<shot>_<v>.mp4 (unzip vids_clips.zip from the GitHub release there),
ai/dialogue/*.wav, and build/frames/%05d.png (the Blender render, `python tools/render_all.py`) for `compare`.
Needs ffmpeg with rubberband (e.g. the gyan.dev build) on PATH. `check` needs whisper.cpp:
set WHISPER_CLI to whisper-cli(.exe) and WHISPER_MODEL to ggml-large-v3-turbo.bin.
Timecodes and lines follow docs/SOUND_AND_DIALOGUE.md; changes are noted in LINES and docs/AI_UPGRADE_NOTES.md.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "ai" / "clips"
DLG = ROOT / "ai" / "dialogue"
SRT = DLG / "vids_full_ko.srt"
FULL = ROOT / "build" / "vids"
PROC = FULL / "proc"
OUT = ROOT / "out"
FRAMES = ROOT / "build" / "frames"
WHISPER = os.environ.get("WHISPER_CLI", "whisper-cli")
WMODEL = os.environ.get("WHISPER_MODEL", "ggml-large-v3-turbo.bin")
CROP = "crop=1920:804:0:138"
SR = 48000

# shot, clip, clip in, clip out, film length (s). S09 is slowed, S15 ends in black.
SHOTS = [
    ("S01", "vids_S01_v1", 0.5, 6.5, 6),
    ("S02", "vids_S02_v1", 0.0, 6.0, 6),
    ("S03", "vids_S03_v2", 0.0, 4.0, 4),
    ("S04", "vids_S04_v1", 0.0, 5.0, 5),
    ("S05", "vids_S05_v1", 0.0, 9.0, 9),
    ("S06", "vids_S06_v2", 0.0, 5.0, 5),
    ("S07", "vids_S07_v1", 2.0, 7.0, 5),
    ("S08", "vids_S08_v2", 0.0, 4.0, 4),
    ("S09", "vids_S09_v2", 0.0, 4.6, 6),   # 4.6 s stretched to 6 s (purple vortex after 4.6 s)
    ("S10", "vids_S10_v1", 0.0, 5.0, 5),
    ("S11", "vids_S11_v1", 1.0, 9.0, 8),
    ("S12", "vids_S12_v1", 0.0, 4.0, 4),
    ("S13", "vids_S13_v2", 0.0, 5.0, 5),
    ("S14", "vids_S14_v1", 0.3, 6.3, 6),
    ("S15", "vids_S15_v1", 0.0, 2.5, 4),   # flash at 2.0-2.2, black from 2.5; sound cut at the impact
    ("S16", "vids_S16_v1", 0.0, 6.0, 6),
]
S15_SOUND_CUT = 2.05      # seconds into S15 (film 1:20.05): one hit, then silence
TOTAL = sum(s[4] for s in SHOTS)  # 88

# Processing per character. Gorvan speaks inside a closed helmet.
ROOM = "aecho=1.0:0.85:60|110:0.10|0.06"           # output gain 0.85, never 0.25 (lines vanish)
COMP = "acompressor=threshold=0.1:ratio=3:attack=5:release=80:makeup=1.5"
CHAIN = {
    "ria": f"highpass=f=90,lowpass=f=11000,{COMP},{ROOM}",
    "siel": f"highpass=f=90,lowpass=f=11000,{COMP},{ROOM}",
    "ine": f"highpass=f=90,lowpass=f=11000,{COMP},{ROOM}",
    "gorvan": f"highpass=f=70,lowpass=f=6000,aecho=1.0:0.9:9:0.35,{COMP},{ROOM}",
}

# Dialogue: id, source wav (or chorus/army builder), character, file start in film (s),
# target mean level (dB), cuts inside the file [(a, b)] removed before placing, subtitles [(start, end, text)].
# Times follow docs/SOUND_AND_DIALOGUE.md §10; moves are noted.
LINES = [
    # Ria's line is 3.3 s but Gorvan speaks at 9.50, so it starts earlier and "전부 마셔" lands on the first gold (8.13).
    dict(id="ria_last_light", src="R1b_ria_last_light", who="ria", at=8.13 - 1.947, db=-21,
         cuts=[(1.45, 1.75)], subs=[(6.18, 7.55, "마지막 볕이야."), (8.13, 9.30, "전부 마셔.")]),
    dict(id="gorvan_shields", src="G1_gorvan_shields_up", who="gorvan", at=9.50 - 0.255, db=-18,
         subs=[(9.50, 10.95, "방패, 들어라.")]),
    dict(id="army_echo", src="army", who="army", at=11.0, db=-27, key=False, subs=[]),
    # S03-S08 lines from the 32 s cut, +12 s.
    dict(id="siel_light_cut", src="L1_siel_light_cut", who="siel", at=30.49, db=-20,
         subs=[(30.49, 32.10, "볕이 끊겼어.")]),
    dict(id="ine_eyes_shut", src="L2_ine_eyes_shut", who="ine", at=32.20, db=-19,
         subs=[(32.20, 33.30, "눈 감아요!")]),
    dict(id="gorvan_heart", src="L3_gorvan_heart", who="gorvan", at=37.08, db=-16.5,
         subs=[(37.08, 39.60, "심장… 보인다.")]),
    dict(id="ria_filling", src="L4_ria_filling", who="ria", at=41.50, db=-21,
         subs=[(41.50, 43.30, "다시 차오른다.")]),
    dict(id="seluan_light", src="chorus1", who="seluan", at=49.71, db=-17,
         subs=[(49.71, 53.20, "…빛을 가져왔구나.")]),
    dict(id="gorvan_dont_move", src="G2_gorvan_dont_move", who="gorvan", at=58.50, db=-22,
         chain="highpass=f=70,lowpass=f=8000,aecho=1.0:0.9:9:0.15," + COMP + "," + ROOM,  # whisper: lighter helmet
         subs=[(58.50, 59.70, "움직이지 마.")]),
    dict(id="siel_hand", src="C1b_siel_hand_breadth", who="siel", at=60.79, db=-24,
         subs=[(60.79, 62.00, "한 뼘.")]),
    dict(id="ria_gasp", src="R2_ria_gasp", who="ria", at=64.29, db=-25,
         subs=[(64.29, 64.75, "(들숨)")]),
    dict(id="seluan_touched", src="chorus2", who="seluan", at=64.79, db=-17,
         subs=[(64.79, 69.35, "닿았다. 이제 그 색도 내 것이다.")]),
    # The 1 s pause is shortened so the line ends before Gorvan's "받아!" at 72.08.
    dict(id="ria_half_sun", src="R3_ria_half_sun", who="ria", at=69.50 - 0.315, db=-21,
         cuts=[(1.60, 2.10)], subs=[(69.50, 71.95, "반 남았어. 충분해.")]),
    dict(id="gorvan_take_it", src="G3_gorvan_take_it", who="gorvan", at=72.08 - 0.504, db=-17,
         subs=[(72.08, 73.00, "받아!")]),
    dict(id="siel_blade_tip", src="C2_siel_blade_tip", who="siel", at=73.71, db=-20,
         subs=[(73.71, 76.20, "칼끝에 맞춘다.")]),
    dict(id="ria_ine", src="R4_ria_ine", who="ria", at=77.50, db=-20,
         subs=[(77.50, 78.20, "이네.")]),
    dict(id="ria_ha", src="R5c_ria_ha", who="ria", at=78.92, db=-19,
         subs=[(78.92, 79.60, "하—")]),
]

# Seluan chorus: the same line by several voices, each a little behind the last (half a beat at 48 BPM = 0.625 s),
# one of them a young woman's distant echo. Layers: source, pitch ratio, offset (s), gain (dB), extra filter.
CHORUS = {
    "chorus1": dict(lead="S1b_seluan2_brought_light", target=None, layers=[
        ("S1b_seluan2_brought_light", 0.89, 0.00, 0, ""),
        ("S1c_seluan3_brought_light", 0.75, 0.12, -8, ""),
        ("S1a_seluan1_brought_light", 1.00, 0.31, -12, ""),
        ("E1_echo_brought_light", 1.00, 0.62, -16, "highpass=f=250,aecho=1.0:0.8:180|330:0.35|0.2"),
    ]),
    "chorus2": dict(lead="S2c_seluan3_touched", target=4.3, layers=[
        ("S2c_seluan3_touched", 0.89, 0.00, 0, ""),
        ("S2a_seluan1_touched", 0.75, 0.12, -11, "afade=t=in:st=1.0:d=0.2"),  # enters after "닿았다" (masked it)
        ("E2_echo_touched", 1.00, 0.45, -18, "highpass=f=250,aecho=1.0:0.8:180|330:0.35|0.2"),
    ]),
}
COMPACT = ("silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.02:"
           "stop_periods=-1:stop_duration=0.12:stop_threshold=-40dB:stop_silence=0.09")
SPEECH_ONLY = "silenceremove=start_periods=1:start_threshold=-40dB:stop_periods=-1:stop_duration=0.05:stop_threshold=-40dB"

# The army behind Gorvan repeats his order: pitch, tempo, delay (s), pan (-1..1).
ARMY = [(0.82, 1.00, 0.00, -0.7), (0.90, 0.96, 0.09, 0.4), (0.97, 1.04, 0.16, -0.3),
        (1.05, 0.98, 0.22, 0.8), (1.12, 1.02, 0.05, 0.1), (0.86, 0.94, 0.27, -0.5),
        (0.78, 1.01, 0.35, 0.6), (1.00, 0.97, 0.42, -0.9)]


def run(cmd, **kw):
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    if r.returncode:
        sys.stderr.write(r.stderr[-3000:])
        raise SystemExit(f"failed: {' '.join(cmd[:6])} ...")
    return r


def ff(*args):
    return run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args])


def duration(p):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p])
    return float(r.stdout.strip())


def levels(p, ss=None, t=None, speech_only=False):
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.3f}", "-t", f"{t:.3f}"]
    cmd += ["-i", p, "-af", (SPEECH_ONLY + "," if speech_only else "") + "volumedetect", "-f", "null", "-"]
    err = run(cmd).stderr
    mean = float(re.search(r"mean_volume: (-?[\d.]+) dB", err).group(1))
    peak = float(re.search(r"max_volume: (-?[\d.]+) dB", err).group(1))
    return mean, peak


# ---------------------------------------------------------------- video
def stage_video():
    FULL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    # S09: 4.6 s of the clip stretched to 6 s with motion interpolation (plain frame repeats stutter).
    s09 = FULL / "S09_slow.mp4"
    if not s09.exists():
        ff("-i", CLIPS / "vids_S09_v2.mp4", "-filter_complex",
           f"[0:v]trim=0:4.6,setpts=(PTS-STARTPTS)*{6/4.6:.5f},"
           "minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:vsbmc=1,trim=0:6,setpts=PTS-STARTPTS[v]",
           "-map", "[v]", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", s09)
    paths, vparts, aparts = [], [], []

    def add(p):
        paths.append(p)
        return len(paths) - 1

    fade = 0.015
    for i, (shot, clip, a, b, L) in enumerate(SHOTS):
        if shot == "S09":
            vi = add(s09)
            ai = add(CLIPS / f"{clip}.mp4")  # natural audio 0-6 s from the original clip
            v = f"[{vi}:v]trim=0:6,setpts=PTS-STARTPTS,{CROP},setsar=1[v{i}]"
            au = (f"[{ai}:a]atrim=0:6,asetpts=PTS-STARTPTS,afade=t=in:d={fade},"
                  f"afade=t=out:st={6 - fade}:d={fade}[a{i}]")
        else:
            k = add(CLIPS / f"{clip}.mp4")
            v = f"[{k}:v]trim={a}:{b},setpts=PTS-STARTPTS,{CROP},setsar=1"
            if shot == "S15":
                v += f",tpad=stop_mode=add:stop_duration={L - (b - a)}:color=black"
            if shot == "S16":
                v += f",fade=t=in:st=0:d=0.5,fade=t=out:st={L - 0.5}:d=0.5"
            v += f"[v{i}]"
            if shot == "S15":
                au = (f"[{k}:a]atrim=0:{S15_SOUND_CUT},asetpts=PTS-STARTPTS,afade=t=in:d={fade},"
                      f"afade=t=out:st={S15_SOUND_CUT - 0.02}:d=0.02,apad=whole_dur={L}[a{i}]")
            elif shot == "S16":
                au = (f"[{k}:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=0.5,"
                      f"afade=t=out:st={L - 1.2}:d=0.7,apad=whole_dur={L}[a{i}]")  # last half-second silent
            else:
                au = (f"[{k}:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d={fade},"
                      f"afade=t=out:st={L - fade}:d={fade}[a{i}]")
        vparts.append(v)
        aparts.append(au)
    n = len(SHOTS)
    concat = "".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a0]"
    # S15 after the impact: a very faint ring in the silence (SOUND_AND_DIALOGUE §9.3, 1:20.25-1:21.5).
    ring = (f"sine=f=5200:r={SR}:d=1.25,volume=-44dB,afade=t=in:d=0.3,afade=t=out:st=0.6:d=0.65,"
            f"aformat=channel_layouts=stereo,adelay=80250|80250,apad=whole_dur={TOTAL}[ring]")
    mixring = f"[a0]aformat=sample_rates={SR}:channel_layouts=stereo[a1];[a1][ring]amix=inputs=2:normalize=0:duration=first[a]"
    graph = ";".join(vparts + aparts + [concat, ring, mixring])
    inputs = [x for p in paths for x in ("-i", p)]
    ff(*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-r", "24",
       "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
       "-c:a", "pcm_s16le", "-ar", SR, FULL / "video_bg.mov")
    print("video_bg.mov", duration(FULL / "video_bg.mov"))


# ---------------------------------------------------------------- dialogue
def compact(src, out):
    ff("-i", DLG / f"{src}.wav", "-af", f"aresample={SR},{COMPACT}", "-ac", "1", out)
    return duration(out)


def build_chorus(name, spec, out):
    tmp = PROC / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    lead_c = tmp / f"{name}_lead.wav"
    lead_d = compact(spec["lead"], lead_c)
    target = spec["target"] or lead_d
    parts = []
    for j, (src, pitch, off, gain, extra) in enumerate(spec["layers"]):
        c = tmp / f"{name}_{j}_c.wav"
        d = compact(src, c)
        tempo = max(0.7, min(1.5, d / target))
        o = tmp / f"{name}_{j}.wav"
        chain = f"rubberband=tempo={tempo:.4f}:pitch={pitch}:formant=preserved,volume={gain}dB"
        if extra:
            chain += "," + extra
        chain += f",adelay={int(off * 1000)},apad=pad_dur=1.5"
        ff("-i", c, "-af", chain, o)
        parts.append(o)
        print(f"  {name} layer {src}: {d:.2f}s -> tempo {tempo:.2f}, pitch {pitch}, +{off}s, {gain} dB")
    ins = []
    for p in parts:
        ins += ["-i", p]
    k = len(parts)
    graph = ("".join(f"[{i}:a]" for i in range(k)) + f"amix=inputs={k}:normalize=0:duration=longest,"
             "highpass=f=45,lowpass=f=9000,acompressor=threshold=0.12:ratio=2.5:attack=10:release=150,"
             "aecho=1.0:0.85:70|140|230:0.30|0.22|0.14,areverse,"
             "silenceremove=start_periods=1:start_threshold=-60dB,areverse[out]")
    ff(*ins, "-filter_complex", graph, "-map", "[out]", out)


def build_army(out):
    tmp = PROC / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    ins, chains = [], []
    for j, (pitch, tempo, dl, pan) in enumerate(ARMY):
        ins += ["-i", DLG / "G1_gorvan_shields_up.wav"]
        l, r = (1 - pan) / 2 + 0.25, (1 + pan) / 2 + 0.25
        chains.append(f"[{j}:a]aresample={SR},rubberband=tempo={tempo}:pitch={pitch},highpass=f=150,lowpass=f=3200,"
                      f"pan=stereo|c0={l:.2f}*c0|c1={r:.2f}*c0,adelay={int(dl * 1000)}|{int(dl * 1000)}[m{j}]")
    k = len(ARMY)
    graph = ";".join(chains) + ";" + "".join(f"[m{j}]" for j in range(k)) + \
        f"amix=inputs={k}:normalize=0:duration=longest,aecho=0.8:0.7:120|260|420:0.40|0.28|0.18,apad=pad_dur=1[out]"
    ff(*ins, "-filter_complex", graph, "-map", "[out]", out)


def stage_dialogue():
    PROC.mkdir(parents=True, exist_ok=True)
    for ln in LINES:
        raw = PROC / f"{ln['id']}_raw.wav"
        if ln["src"] in CHORUS:
            build_chorus(ln["src"], CHORUS[ln["src"]], raw)
        elif ln["src"] == "army":
            build_army(raw)
        else:
            src = DLG / f"{ln['src']}.wav"
            pre = f"aresample={SR}"
            if ln.get("cuts"):
                cut = "+".join(f"between(t,{a},{b})" for a, b in ln["cuts"])
                pre += f",aselect='not({cut})',asetpts=N/SR/TB"
            ff("-i", src, "-af", f"{pre},{ln.get('chain') or CHAIN[ln['who']]},apad=pad_dur=0.4", "-ac", "1", raw)
        # Level on the voiced part only (pauses would pull the mean down); limit peaks that the gain would push past -1 dB.
        mean, peak = levels(raw, speech_only=True)
        gain = ln["db"] - mean
        lim_db = 0.0
        if peak + gain > -1.0:  # limiter first, then measure again (the limiter lowers the mean too)
            lim_db = max(-24.0, -1.0 - gain)
            limited = PROC / f"{ln['id']}_lim.wav"
            ff("-i", raw, "-af", f"alimiter=limit={10 ** (lim_db / 20):.4f}:attack=3:release=40:level=false", limited)
            raw = limited
            mean, peak = levels(raw, speech_only=True)
            gain = min(ln["db"] - mean, -1.0 - peak)
        out = PROC / f"{ln['id']}.wav"
        up = "" if ln["src"] == "army" else ",pan=stereo|c0=c0|c1=c0"  # -ac 2 would drop a mono line by 3 dB
        ff("-i", raw, "-af", f"volume={gain:.2f}dB{up}", "-ar", SR, out)
        m2, p2 = levels(out, speech_only=True)
        print(f"{ln['id']:18s} {duration(out):5.2f}s  voiced mean {m2:6.1f} dB  peak {p2:5.1f} dB  "
              f"(target {ln['db']}, gain {gain:+.1f}, limiter {lim_db:.1f} dB)")


# ---------------------------------------------------------------- mix
def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(path):
    subs = sorted(s for ln in LINES for s in ln["subs"])
    with open(path, "w", encoding="utf-8") as f:
        for i, (a, b, text) in enumerate(subs, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n\n")


def stage_mix():
    srt = SRT
    write_srt(srt)
    ins = ["-i", FULL / "video_bg.mov"]
    chains, keys = [], []
    for j, ln in enumerate(LINES, 1):
        ins += ["-i", PROC / f"{ln['id']}.wav"]
        ms = int(round(ln["at"] * 1000))
        if ln.get("key", True):  # the army echo does not duck the clip sound
            chains.append(f"[{j}:a]adelay={ms}|{ms},apad=whole_dur={TOTAL},asplit=2[d{j}][k{j}]")
            keys.append(j)
        else:
            chains.append(f"[{j}:a]adelay={ms}|{ms},apad=whole_dur={TOTAL}[d{j}]")
    n = len(LINES)
    graph = ";".join(chains)
    graph += ";" + "".join(f"[d{j}]" for j in range(1, n + 1)) + \
        f"amix=inputs={n}:normalize=0:duration=longest,atrim=0:{TOTAL}[dmix]"
    graph += ";" + "".join(f"[k{j}]" for j in keys) + \
        f"amix=inputs={len(keys)}:normalize=0:duration=longest,atrim=0:{TOTAL}[dkey]"
    graph += ";[0:a]aformat=sample_rates=48000:channel_layouts=stereo[bg]"
    graph += ";[bg][dkey]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350:makeup=1[duck]"
    graph += f";[duck][dmix]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95:level=false[a]"
    out = OUT / "vids_full.mp4"
    ff(*ins, "-i", srt, "-filter_complex", graph, "-map", "0:v", "-map", "[a]", "-map", f"{n + 1}:s",
       "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-c:s", "mov_text",
       "-metadata:s:s:0", "language=kor", "-metadata:s:s:0", "title=한국어",
       "-movflags", "+faststart", "-t", TOTAL, out)
    # Also a stem without dialogue for checks.
    ff("-i", FULL / "video_bg.mov", "-vn", "-c:a", "pcm_s16le", FULL / "bg_only.wav")
    print("vids_full.mp4", duration(out))


# ---------------------------------------------------------------- compare
def stage_compare():
    srt = SRT
    font = "C\\:/Windows/Fonts/consola.ttf"
    label = "drawtext=fontfile='{f}':text='{t}':x=8:y=6:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=4"
    graph = (f"[0:v]scale=1280:536:flags=lanczos,setsar=1,{label.format(f=font, t='Blender (film v2)')}[top];"
             f"[1:v]scale=1280:536:flags=lanczos,setsar=1,"
             f"{label.format(f=font, t='Google Vids Omni (image-to-video) + AI Studio voices')}[bot];"
             "[top][bot]vstack=inputs=2[v]")
    out = OUT / "compare_full.mp4"
    ff("-framerate", "24", "-start_number", "1", "-i", FRAMES / "%05d.png", "-i", OUT / "vids_full.mp4",
       "-i", srt, "-filter_complex", graph, "-map", "[v]", "-map", "1:a", "-map", "2:s",
       "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p",
       "-c:a", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=kor",
       "-movflags", "+faststart", "-t", TOTAL, out)
    print("compare_full.mp4", duration(out), os.path.getsize(out) // 1024, "KB")


# ---------------------------------------------------------------- check
def stage_check():
    tmp = FULL / "check"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_CACHE_PATH=str(tmp / "cuda_cache"))
    mix = OUT / "vids_full.mp4"
    report = []
    for ln in LINES:
        if not ln["subs"]:
            continue
        a = ln["subs"][0][0] - 0.25
        b = ln["subs"][-1][1] + 0.25
        w = tmp / f"{ln['id']}.wav"
        ff("-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", mix, "-vn", "-ac", "1", "-ar", "16000", w)
        r = subprocess.run([WHISPER, "-m", WMODEL, "-l", "ko", "-nt", "-np", str(w)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        heard = " ".join(r.stdout.split())
        m_mix, p_mix = levels(mix, a, b - a)
        m_bg, _ = levels(FULL / "bg_only.wav", a, b - a)
        want = " ".join(s[2] for s in ln["subs"])
        report.append(dict(id=ln["id"], at=round(ln["subs"][0][0], 2), want=want, heard=heard,
                           mix_mean=m_mix, mix_peak=p_mix, bg_mean=m_bg))
        print(f"{ln['subs'][0][0]:6.2f} {ln['id']:18s} want: {want:24s} heard: {heard:28s} "
              f"mix {m_mix:6.1f}/{p_mix:5.1f} dB  bg {m_bg:6.1f} dB")
    (FULL / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


STAGES = dict(video=stage_video, dialogue=stage_dialogue, mix=stage_mix, compare=stage_compare, check=stage_check)

if __name__ == "__main__":
    for name in sys.argv[1:] or list(STAGES):
        print(f"== {name}")
        STAGES[name]()
