# Author: junmin
"""Build the decks on the G1 and the XLeRobot: the MuJoCo tasks A..K (what each task does, its call chain, how to run
it, its tests), the XLeRobot in simulation and on the real robot, the joint teleop page, head control and deployment,
in Chinese and English from one source.
  /tmp/pptvenv/bin/python docs/slides/build_sim_tasks_slides.py [--lang zh|en|all]   # python-pptx + Pillow; ffmpeg
Writes docs/slides/robotharness_sim_tasks.pptx (zh) and docs/slides/robotharness_sim_tasks_en.pptx (en). Every string
is T(zh, en); code boxes share their commands and carry «zh‖en» alternatives inline. The videos (data_out/videos/
[xlerobot_]<T>.mp4 from workstation/workstation/sim/scripts/record_task.py, xlerobot_real_<T>.mp4 from
workstation/workstation/core/scripts/record_real_task.py) are re-encoded into docs/slides/media/ (H.264: the G1's
960 px wide, the XLeRobot's XLE_W, the real robot's cut to their right half; redone only when the recording is newer
or the width changed) and embedded with their poster frames (data_out/videos/frames/<T>.png). The XLeRobot results
are read from the RESULT lines of its final batch log (XLE_LOG). Test counts come from `pytest --collect-only` in the
project .venv, with run_all_tests.sh's marker expressions.
"""

from __future__ import annotations

import argparse
import functools
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches

sys.path.insert(0, str(Path(__file__).parent))
import pptkit  # noqa: E402
from check_layout import glyphs, line_h, table_height  # noqa: E402
from pptkit import (  # noqa: E402
    GREY,
    NAVY,
    PP_ALIGN,
    TEAL,
    Deck,
    arrow,
    box,
    bullets,
    code,
    rgb,
    table,
    text,
)

FONTS = {"zh": "PingFang SC", "en": "Arial"}  # zh: macOS (PowerPoint on Windows substitutes Microsoft YaHei)
DECKS = {"zh": "robotharness_sim_tasks.pptx", "en": "robotharness_sim_tasks_en.pptx"}
OUT = Path(__file__).parent
ROOT = OUT.parent.parent
MEDIA = OUT / "media"
VIDEOS = ROOT / "data_out" / "videos"
DATE = "2026-10-26"
REC = "workstation/workstation/sim/scripts/record_task.py"
RUN = f".venv/bin/python {REC}"
UNIT = "not integration and not real and not gpu and not sim and not ros"  # run_all_tests.sh
INTEG = "not real and not gpu and not sim and not ros"
SUITES = ("common", "robot", "workstation", "integration_tests")
PORT = 8095  # 8080 is often taken, 8090 is CLE
SUITE_RUN = {"common": 61, "robot": 70, "workstation": 786, "integration_tests": 61, "total": 978}  # the last
# `./run_all_tests.sh --integration` (ALL PASSED); compared with the collected counts below
DEMO = f"workstation/run_workstation.sh --backend sim --sim-impl mujoco_g1 --dashboard --dashboard-port {PORT}"
XLE_DEMO = ("workstation/run_workstation.sh --backend sim --sim-impl mujoco_xlerobot --dashboard --dashboard-port 8101 "
            "network.base_port=7300")
XLE_LOG = Path(os.environ.get("RH_XLE_LOG", "/tmp/rh_xle/final_batch.log"))  # RESULT lines of the last XLeRobot batch
G1_VIDEOS = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "I2", "J", "K")
XLE_TASKS = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K")
REAL_VIDEOS = ("probe", "A", "T", "fence", "C", "arms", "F", "B", "G", "H", "I", "K")
XLE_W = 800  # px: the XLeRobot's recordings are embedded narrower than the G1's (960) to keep each deck < 45 MB
REAL_CROP = "640:720:640:40"  # right half of a real recording: head camera + status (no sim view, an empty map)
REAL_POSTER_S = {"probe": 3.0, "A": 12.0, "T": 7.0, "fence": 12.5, "C": 8.0, "arms": 40.0, "F": 10.0, "B": 10.0,
                 "G": 21.5, "H": 4.0, "I": 8.0, "K": 8.0}
LANG = "zh"
ALT = re.compile(r"«([^«»‖]*)‖([^«»]*)»")
VIDEO_SLIDES: dict[str, list[int]] = defaultdict(list)
WRAPS: list[str] = []  # code lines too long for their box
BULLET_WRAPS: list[str] = []  # feature bullets on two lines


def T(zh, en=None):
    """The current language's version: T(zh, en), or one string with «zh‖en» alternatives inline (code boxes)."""
    if en is not None:
        return zh if LANG == "zh" else en
    out = ALT.sub(lambda m: m.group(1) if LANG == "zh" else m.group(2), zh)
    if any(c in out for c in "«»‖"):
        raise SystemExit(f"unbalanced «zh‖en» in {zh[:80]!r}")
    return out


def set_lang(lang: str) -> None:
    global LANG
    LANG = lang
    pptkit.FONT = FONTS[lang]
    VIDEO_SLIDES.clear()
    WRAPS.clear()
    BULLET_WRAPS.clear()


# =====================================================================================================================
# inputs: videos, test counts
# =====================================================================================================================
def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def fps(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    num, _, den = out.partition("/")
    return float(num) / float(den or 1)


def frame_width(path: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return int(out.strip())


@functools.cache
def media(task: str, width: int = 960, crop: str | None = None, at: float | None = None,
          jpeg: bool = False) -> tuple[Path, Path]:
    """(re-encoded copy for the deck, poster frame) of data_out/videos/<task>.mp4, `width` px wide and cut to `crop`
    (ffmpeg w:h:x:y) first. The poster is data_out/videos/frames/<task>.png, or (a cropped copy, or none there) the
    copy's frame at `at` s (default: the middle); `jpeg` writes it as docs/slides/media/<task>.jpg."""
    src, dst = VIDEOS / f"{task}.mp4", MEDIA / f"{task}.mp4"
    MEDIA.mkdir(exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime or frame_width(dst) != width:
        print("re-encoding", src.relative_to(ROOT), flush=True)
        vf = (f"crop={crop}," if crop else "") + f"scale={width}:-2"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", vf,
                        "-c:v", "libx264", "-preset", "slow", "-crf", "28", "-pix_fmt", "yuv420p", "-profile:v", "high",
                        "-tag:v", "avc1", "-movflags", "+faststart", str(dst)], check=True)
    poster = VIDEOS / "frames" / f"{task}.png"
    if not (crop or jpeg) and poster.exists():
        return dst, poster
    out = MEDIA / f"{task}.{'jpg' if jpeg else 'png'}"
    if poster.exists() and not crop:
        with Image.open(poster) as im:
            im.convert("RGB").save(out, quality=88)
    else:
        t = duration(dst) / 2 if at is None else at
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(dst), "-frames:v", "1",
                        *(["-q:v", "3"] if jpeg else []), str(out)], check=True)
    return dst, out


def xle_media(task: str) -> tuple[Path, Path]:
    """media() of an XLeRobot recording (JPEG posters): xlerobot_<T> (simulation) or xlerobot_real_<T>."""
    if task.startswith("xlerobot_real_"):
        return media(task, 640, REAL_CROP, REAL_POSTER_S[task.removeprefix("xlerobot_real_")], jpeg=True)
    return media(task, XLE_W, jpeg=True) if task.startswith("xlerobot_") else media(task)


def still(name: str, video: str, crop: str, at: float) -> Path:
    """docs/slides/media/<name>.png: the frame of data_out/videos/<video>.mp4 at `at` s, cut to `crop` (w:h:x:y)."""
    src, out = VIDEOS / f"{video}.mp4", MEDIA / f"{name}.png"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", str(src), "-frames:v", "1",
                        "-vf", f"crop={crop}", str(out)], check=True)
    return out


def collect_tests() -> tuple[dict[str, list[int]], set[str]]:
    """test file -> [all, unit, integration] counts, and every collected node id."""
    env = {**os.environ, "RH_DATA_ROOT": tempfile.mkdtemp(prefix="rh_collect_")}
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    nodes: set[str] = set()
    for i, mark in enumerate((None, UNIT, INTEG)):
        cmd = [str(ROOT / ".venv/bin/python"), "-m", "pytest", "--collect-only", "-q", *(["-m", mark] if mark else []),
               *SUITES]
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        if r.returncode not in (0, 5):
            raise SystemExit(f"pytest --collect-only failed ({r.returncode}):\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        for line in r.stdout.splitlines():
            if "::" in line:
                counts[line.split("::")[0]][i] += 1
                nodes.add(line.split("[")[0])
    return dict(counts), nodes


VIDEO_LEN = {t: duration(VIDEOS / f"{t}.mp4") for t in (*G1_VIDEOS, *(f"xlerobot_{x}" for x in XLE_TASKS),
                                                        *(f"xlerobot_real_{x}" for x in REAL_VIDEOS))}
COUNTS, NODES = collect_tests()


def batch() -> dict[tuple[str, str], tuple[bool, str]]:
    """(robot, task) -> (passed, details) from the RESULT lines of XLE_LOG; a copy in docs/slides/media keeps the
    deck buildable once /tmp is cleared."""
    copy = MEDIA / "xlerobot_final_batch.log"
    if XLE_LOG.exists():
        MEDIA.mkdir(exist_ok=True)
        if not copy.exists() or copy.read_bytes() != XLE_LOG.read_bytes():
            copy.write_bytes(XLE_LOG.read_bytes())
    elif copy.exists():
        print(f"note: {XLE_LOG} is gone, reading the copy {copy.relative_to(ROOT)}")
    else:
        raise SystemExit(f"{XLE_LOG} missing: the XLeRobot results come from its RESULT lines (RH_XLE_LOG=...)")
    out, robot = {}, ""
    for line in copy.read_text().splitlines():
        if m := re.match(r"=== (\w+) (\w+) \d", line):
            robot = m.group(1)
        elif m := re.match(r"RESULT (\w+) (PASS|FAIL) in \d+s: (.*)", line):
            out[(robot, m.group(1))] = (m.group(2) == "PASS", m.group(3))
    missing = [f"xlerobot {t}" for t in XLE_TASKS if ("xlerobot", t) not in out] + \
              ([] if ("g1", "I2") in out else ["g1 I2"])
    if missing:
        raise SystemExit(f"{copy}: no RESULT line for {missing}")
    return out


BATCH = batch()
# Re-runs after the batch on the same code, recorded into data_out (the embedded videos are these runs). E localizes on
# the map D saves, so D + E were recorded again (22:08): E passed, as on 2 of the 3 maps it was tried on; the batch's
# map failed it (no loop closure). A PASS means every room reached and max < 15 cm (record_task.py task_E).
RERUNS = {("xlerobot", "E"): (True, "rooms reached [True, True, True], SLAM error mean 4.7 cm max 12.5 cm")}
BATCH_E = BATCH[("xlerobot", "E")]
BATCH.update(RERUNS)


def suite_total(suite: str, col: int) -> int:
    return sum(c[col] for f, c in COUNTS.items() if f.startswith(suite + "/"))


def resolve(ref: str) -> tuple[str, str | None]:
    """'navigation/tests/test_x.py[::test_y]' -> (repo path, node); fails the build on a test that does not exist."""
    f, _, node = ref.partition("::")
    hits = [p for p in COUNTS if p == f or p.endswith("/" + f)]
    if len(hits) != 1:
        raise SystemExit(f"test file {f!r}: {len(hits)} matches")
    if node and f"{hits[0]}::{node}" not in NODES:
        raise SystemExit(f"test {ref!r} not collected")
    return hits[0], node or None


def count_label(ref: str) -> str:
    path, node = resolve(ref)
    a, u, i = COUNTS[path]
    n = 1 if node else a
    if u == 0 and i == a:
        return f"{n} {T('集成', 'integ.')}"
    if i == 0:
        return f"{n} {T('硬件', 'hardware')}"
    return str(n)


# =====================================================================================================================
# layout helpers
# =====================================================================================================================
def est_h(items, size: float, w: float, gap: float = 0.0) -> float:
    """Inches a list of paragraphs needs at `size` pt in a `w` inch wide box (the check_layout estimate)."""
    width_pt, total = w * 72 - 0.2 * 72 - 4, 0.0  # text box margins 0.1 in each side
    for t in items:
        t = t if isinstance(t, str) else t[0]
        chars = glyphs("• " + t.replace("`", "").replace("**", ""), False) * size
        total += max(1, -(-chars // width_pt)) * size * line_h(t) + gap
    return total / 72 + 0.1


def n_lines(t: str, size: float, w: float) -> int:
    """Lines a bullet takes in a `w` inch wide text box."""
    return max(1, int(-(-glyphs("• " + t.replace("`", "").replace("**", ""), False) * size // (w * 72 - 0.2 * 72 - 4))))


def code_h(t: str, size: float = 10) -> float:
    return 0.2 + sum(line_h(line) for line in t.strip("\n").split("\n")) * size / 72


def code_box(s, x, y, w, t, size=10, title=None) -> float:
    """A code block sized to its lines; a line that would wrap fails the build. Returns the bottom edge."""
    width_pt = w * 72 - 2 * 0.12 * 72 - 4
    for line in t.strip("\n").split("\n"):
        if glyphs(line, True) * size > width_pt:
            WRAPS.append(f"{w} in box: {line!r}")
    h = code_h(t, size)
    code(s, x, y, w, h, t, size, title=title)
    return y + h


def video(d: Deck, s, task: str, x: float, y: float, w: float) -> float:
    """Embed the task video (poster frame shown until it plays); returns the bottom edge."""
    mp4, poster = xle_media(task)
    with Image.open(poster) as im:
        h = w * im.height / im.width
    s.shapes.add_movie(str(mp4), Inches(x), Inches(y), Inches(w), Inches(h), poster_frame_image=str(poster),
                       mime_type="video/mp4")
    VIDEO_SLIDES[task].append(d.n)
    return y + h


def picture(s, path: Path, x: float, y: float, w: float) -> float:
    """A picture `w` inches wide at its own aspect; returns the bottom edge."""
    with Image.open(path) as im:
        h = w * im.height / im.width
    s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return y + h


def caption(s, task: str, x: float, y: float, w: float, extra: str = ""):
    play = T("点击播放 / click to play", "Click to play")
    text(s, x, y, w, 0.28, f"{play}   ·   {task}.mp4   ·   {VIDEO_LEN[task]:.0f} s{extra}", 10.5, GREY,
         align=PP_ALIGN.CENTER)


def note_box(s, x, y, w, title, body, color, size=12):
    h = est_h([title] + body.split("\n"), size - 1, w - 0.1) + 0.05
    box(s, x, y, w, h, f"{title}\n{body}", color, size, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
    return y + h


def tbl(s, x, y, w, rows, widths, size, **kw):
    """pptkit.table where a "\n" in a cell starts a new paragraph (a run cannot hold a line break)."""
    gt = table(s, x, y, w, [[str(v).split("\n")[0] for v in r] for r in rows], widths, size, **kw)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            for line in str(v).split("\n")[1:]:
                para = gt.cell(i, j).text_frame.add_paragraph()
                pptkit._rich(para, line, size, pptkit.WHITE if i == 0 else pptkit.INK)
                for run in para.runs:
                    run.font.bold = run.font.bold or i == 0 or (kw.get("first_bold", True) and j == 0)
    return gt


def table_bottom(s) -> float:
    """Bottom edge (inches) of the table just added to `s`, its rows grown to their text (the check_layout estimate)."""
    sh = s.shapes[-1]
    return Emu(sh.top).inches + table_height(sh) / 72


def mb(path: Path) -> str:
    size = path.stat().st_size / 1e6
    return f"{size:.2f} MB" if size < 0.1 else f"{size:.1f} MB"


def ref_cell(ref: str) -> str:
    f, _, node = ref.partition("::")
    return f"`{f}`" + (f"\n`::{node}`" if node else "")


def cjk_fonts(prs) -> None:
    """Every run also names the CJK font in its East Asian slot (python-pptx only sets the latin one)."""
    for slide in prs.slides:
        for rpr in slide._element.iter(qn("a:rPr")):
            latin = rpr.find(qn("a:latin"))
            if latin is not None and rpr.find(qn("a:ea")) is None:
                ea = latin.makeelement(qn("a:ea"), {"typeface": FONTS["zh"]})
                latin.addnext(ea)
            rpr.set("lang", "zh-CN")


def no_cjk(prs) -> None:
    """The English deck must not keep an untranslated string."""
    for i, slide in enumerate(prs.slides, 1):
        for t in slide._element.iter(qn("a:t")):
            if t.text and any(unicodedata.east_asian_width(c) in "WF" for c in t.text):
                raise SystemExit(f"slide {i}: untranslated {t.text!r}")


# =====================================================================================================================
# tasks
# =====================================================================================================================
def tasks() -> list[dict]:
    return [
        dict(id="A", name=T("行走 / 跑步", "Walk / run"), video="A",
             sub=T("速度指令 → RL 步态策略；去房间 → A* + 纯追踪；真机 → LocoRunner",
                   "velocity command → RL gait policy; go to a room → A* + pure pursuit; real robot → LocoRunner"),
             func=[T("速度指令 (vx, vy, wz) → unitree_rl_lab 步态策略 → 全身物理",
                     "(vx, vy, wz) command → unitree_rl_lab gait policy → physics"),
                   T("去房间：A* + 纯追踪，最后 0.5 m 全向微调，与桌子留 0.12 m",
                     "To a room: A* + pure pursuit, holonomic last 0.5 m, 0.12 m margin"),
                   T("真机：robot_server 的 LocoRunner（LocoClient 或自定义 ONNX）",
                     "Real robot: robot_server's LocoRunner (LocoClient or custom ONNX)")],
             chain=[(T("导航（工作站进程）", "navigation (workstation process)"), T("""
navigate_to_room / navigator.go_to_room(room)
└ semantic.room_goal(room) -> GridNavigator.go_to_pose(goal)
  └ plan(): inflated_map(path_margin) <- obstacle_map()
            -> planner.plan_path (A* + shorten)
            «无路径 -> 退回 inflated_map()（紧膨胀）‖no path -> fall back to inflated_map() (tight)»
  └ «控制循环‖control loop»: ctrl.compute()          # «纯追踪‖pure pursuit»
«            | holonomic()             # 最后 0.5 m‖                  | holonomic()           # last 0.5 m»
«            ‖                  »| rotate_to() -> robot.send_walk(vx, vy, wz)
""")), (T("执行（仿真进程 / 真机）", "execution (sim process / real robot)"), T("""
«仿真‖sim»: SimServer.on_walk -> apply_walk -> step()
  MujocoPhysicsRobot.step: _control_tick (50 Hz)
  -> LegController.targets -> DeployPolicy.act -> _apply_pd
«真机‖real»: robot_server -> LocoRunner.set_cmd_vel
  -> LocoClient.Move (builtin) | _policy_step(DeployPolicy)
  -> _pd_step -> sdk.write_lowcmd
"""))],
             result=T("PASS · 仿真时钟 3.6 s 跑 2.05 m（指令 1 m/s，实际 0.77 m/s）；到达 room_b、kitchen",
                      "PASS · ran 2.05 m in 3.6 s sim time (0.77 m/s at a 1 m/s command); reached room_b and kitchen"),
             criterion=T("真值位移 > 1.8 m（按仿真时钟计时），且 go_to_room(room_b)、go_to_room(kitchen) 都成功",
                         "true displacement > 1.8 m (timed on the sim clock), and go_to_room(room_b) and "
                         "go_to_room(kitchen) both succeed"),
             usage=T(f"""
# «录制 + 判定（一个进程里起 MuJoCo 仿真 + 工作站栈 + dashboard，判定用仿真真值）‖record + check (MuJoCo sim, workstation stack and dashboard in one process, judged by sim ground truth)»
{RUN} A
# «演示里（见“环境与运行”）：让 agent 去某个房间；或加 --teleop keyboard 手动开（w/s 每按一次 ±0.1 m/s）‖in the demo (see “Setup and run”): send the agent to a room, or add --teleop keyboard to drive (w/s: ±0.1 m/s a press)»
{DEMO} --task "go to the kitchen"
.venv/bin/python -m pytest -q workstation/workstation/navigation robot/robot_server/tests/test_loco_runner.py
"""),
             tests=[("navigation/tests/test_navigator_clearance.py", T("语义桌子是障碍、路径留余量、窄处退回紧膨胀",
                                                                     "semantic tables are obstacles; margin kept")),
                    ("navigation/tests/test_planner.py", T("A* 过门、不切角、shorten 保持间隙",
                                                           "A* through doors, no corner cutting, clearance")),
                    ("navigation/tests/test_controller.py", T("L 形路径、原地转向、限速、近目标减速",
                                                              "L-shaped path, turn in place, limits, slow down")),
                    ("navigation/tests/test_navigator.py", T("到达并朝向、超时、跨线程取消、不可达",
                                                             "reaches and faces, timeout, cancel, unreachable")),
                    ("navigation/tests/test_navigator_halt.py", T("摔倒 / 急停 / 行走被拒 → 立即失败",
                                                                  "fall / e-stop / refused walk → fails at once")),
                    ("sim/tests/test_mujoco_physics.py", T("关节 G1 向前走（dex1 / inspire）等",
                                                           "articulated G1 walks forward (dex1 / inspire), …")),
                    ("sim/tests/test_sidestep_open_floor.py", T("10 s 侧移不摔（±0.15、±0.3 m/s）",
                                                                "10 s side step stays upright (±0.15, ±0.3 m/s)")),
                    ("robot_server/tests/test_loco_runner.py", T("内置 / 自定义策略、PD 增益、NaN 阻尼",
                                                                 "builtin / custom policy, PD gains, NaN damping")),
                    ("robot_server/tests/test_odometry.py", T("CommandOdometry：IMU 航向 + 指令速度",
                                                              "CommandOdometry: IMU heading + commanded velocity"))]),
        dict(id="B", name=T("抓苹果", "Grasp the apple"), video="B",
             sub=T("找到 → 正对桌沿走近 → 近处重测 → IK 抓取 → 抬起 → 后退",
                   "find → walk square to the table edge → re-detect up close → IK grasp → lift → back off"),
             func=[T("找苹果：YOLO11 检测 + 深度投影成 3-D，去掉掩码里的桌面点",
                     "Find the apple: YOLO11 + depth → 3-D, table-top points dropped"),
                   T("正对桌沿走到抓取距离，0.6 m 处重新检测（存为机器人坐标）",
                     "Walk square to the table edge, re-detect at 0.6 m (robot frame)"),
                   T("MuJoCo IK 解预抓取 / 抓取，合爪、抬起，后退 0.3 m 再转身",
                     "MuJoCo IK pre-grasp / grasp, close, lift, back off 0.3 m, turn")],
             chain=[(T("找到 + 走近", "find + approach"), T("""
search_object(apple, room_a) -> look() -> perception.find()
└ observe -> PerceptionPipeline.locate_all
   ├ detector.detect (YOLO11) + segmenter.segment (box)
   └ lift: mask_to_points -> points_to_map -> remove_support
           -> remove_outliers -> object_centroid(solid_k)
└ semantic.observe(det)
approach_object -> grasp_standoff -> go_near
└ navigator.approach(surface=table_under()) -> choose_approach_pose
   (_square_to_edge | ring) -> go_to_pose
   -> face -> settle -> look«（0.6 m 处重测）‖ (re-detect at 0.6 m) »-> creep
""")), (T("抓取", "grasp"), """
grasp_object -> look() | dead_reckoned() -> manipulation.grasp
└ _grasp_ik: carry_q via point; ik.solve(pregrasp, grasp) MujocoIK
└ send_arm -> send_ee(close) -> lift -> carry -> is_holding
└ back_up(retreat_m=0.3)
""")],
             result=T("PASS · 右手握住苹果，苹果高出 table_a 0.19 m", "PASS · apple held in the right hand, 0.19 m above table_a"),
             criterion=T("三个工具都 ok，真值 held 中有 apple，且苹果高出 table_a > 0.1 m",
                         "all three tools ok, the ground-truth hand holds the apple, apple > 0.1 m above table_a"),
             usage=T(f"""
{RUN} B
# «演示里：整个取物任务里包含抓取（mock LLM 规划 find_object -> pick_object -> ...）‖in the demo: the fetch task includes the grasp (the mock LLM plans find_object -> pick_object -> ...)»
{DEMO} \\
    --task "pick up the apple from room A and place it to Room B"
.venv/bin/python -m pytest -q workstation/workstation/perception workstation/workstation/manipulation \\
    workstation/workstation/harness/tests/test_robot_tools_motion.py
"""),
             tests=[("perception/tests/test_lift_support.py", T("框内桌面点被去掉、长物体保持完整",
                                                                "table top in the box mask dropped; long objects kept")),
                    ("perception/tests/test_lift_3d.py", T("像素投影、无效深度、离群点、相机位姿",
                                                           "projection, invalid depth, outliers, camera pose")),
                    ("navigation/tests/test_approach_surface.py", T("正对最近桌沿；被挡 / 未知时退回环形",
                                                                    "square to the nearest edge; ring if blocked")),
                    ("navigation/tests/test_approach_cell_margin.py", T("桌子正好盖住它的格子；桌角也能正对靠近",
                                                                        "tables stamped on their cells; square at corners")),
                    ("harness/tests/test_robot_tools_motion.py", T("settle、dead_reckoned、抓后后退",
                                                                   "settle, dead_reckoned, back off after a grasp")),
                    ("manipulation/tests/test_skills.py", T("抓取序列、未抓到重开、map→base",
                                                            "grasp sequence, reopen on a miss, map→base")),
                    ("manipulation/tests/test_grasp_planner.py", T("侧抓 / 顶抓、夹爪宽度、最小加加速度",
                                                                   "side / top grasp, gripper width, minimum jerk")),
                    ("sim/tests/test_mujoco_physics.py", T("物体静止在桌上、真值给出支撑桌",
                                                           "objects rest on tables; truth names the support")),
                    ("integration_tests/test_mujoco_stack.py::test_tool_fetch_apple_to_table_b",
                     T("MuJoCo 中用工具把苹果送到 table_b", "tools fetch the apple to table_b in MuJoCo"))]),
        dict(id="C", name=T("遥操作", "Teleoperation"), video="C",
             sub=T("键盘（终端 / 浏览器）或 Quest VR → TeleopLoop → 行走、腕部 IK、夹爪",
                   "keyboard (terminal / browser) or Quest VR → TeleopLoop → walking, wrist IK, gripper"),
             func=[T("键盘（终端 / 浏览器 :8090）或 Quest VR（WebXR :8012）",
                     "Keyboard (terminal / browser :8090) or Quest VR (WebXR :8012)"),
                   T("行走 → send_walk；腕部目标 → IK → send_arm；夹爪 → send_ee",
                     "walk → send_walk; wrist target → IK → send_arm; gripper → send_ee"),
                   T("限速、工作空间夹紧、deadman、输入过期即停、急停锁存",
                     "Speed limits, workspace clamp, deadman, stale-input stop, e-stop")],
             chain=[(T("遥操作循环（工作站进程）", "teleop loop (workstation process)"), T("""
launcher --teleop keyboard|vr -> run_teleop(ctx, mode)
└ make_loop(ctx, mode) -> TeleopLoop.start()
   source: KeyboardSource | VRSource | ScriptedSource
           -> TeleopCommand(walk, wrist, ee, engaged, estop)
   ├ walk  -> robot.send_walk(vx, vy, wz)
   ├ ee    -> robot.send_ee(side, q)
   └ wrist -> ik.solve(target) -> robot.send_arm(q)
«仿真‖sim»: on_walk / on_ee / on_arm -> apply_* -> step()
"""))],
             result=T("PASS · 走 1.10 m、转 77°、腕部误差 0 mm、夹爪闭合（1.00）",
                      "PASS · walked 1.10 m, turned 77°, wrist error 0 mm, gripper closed (1.00)"),
             criterion=T("走 > 1.0 m，|转角| > 60°，右腕位置误差 < 2 cm（真值）",
                         "walked > 1.0 m, |turn| > 60°, right-wrist position error < 2 cm (ground truth)"),
             usage=T(f"""
{RUN} C          # «ScriptedSource：走 3 s -> 转 2.5 s -> 伸腕 -> 合手‖ScriptedSource: walk 3 s, turn, reach, close»
{DEMO} \\
    --teleop keyboard            # VR: --teleop vr
#  «w/s 加减速  a/d 侧移  q/e 转向  空格 停 | i/k j/l u/o 腕部 | g/h 合/开手 | tab 换手 | z 接管 | x 急停 | Esc 退出‖w/s faster/slower  a/d strafe  q/e turn  space stop | i/k j/l u/o wrist | g/h close/open | tab arm | z engage | x e-stop | Esc quit»
#  «浏览器键盘页 http://127.0.0.1:8090（与 CLE 同端口，被占时只用终端按键）；VR 页 https://<工作站>:8012‖browser keys http://127.0.0.1:8090 (also CLE's port: if taken, use the terminal keys); VR https://<host>:8012»
.venv/bin/python -m pytest -q workstation/workstation/teleop
"""),
             tests=[("teleop/tests/test_loop.py", T("行走夹紧、腕部经 IK 限速、deadman、急停锁存",
                                                    "walk clamp, rate-limited wrist IK, deadman, e-stop")),
                    ("teleop/tests/test_server.py", T("键盘页面、WebXR websocket 输入", "key page, WebXR websocket input")),
                    ("teleop/mocks/tests/test_mock_io.py", T("录制的键盘 / VR 输入回放", "replay of recorded keyboard / VR input")),
                    ("teleop/tests/test_integration_teleop.py", T("脚本行走、VR 画圈驱动手臂、录制会话",
                                                                  "scripted walk, VR circle drives the arm, recording")),
                    ("integration_tests/test_mujoco_stack.py::test_teleop_walks_and_moves_the_wrist",
                     T("MuJoCo 中遥操作行走 + 动腕", "teleop walk + wrist motion in MuJoCo"))]),
        dict(id="D", name=T("建图", "Mapping"), video="D",
             sub=T("build_map：由近到远走访每个房间、原地扫描、保存栅格地图",
                   "build_map: visit every room nearest first, scan in place, save the occupancy grid"),
             func=[T("由近到远走访每个房间，原地转 scan_turns 次，每次先 settle",
                     "Visit rooms nearest first; turn scan_turns times, settling each"),
                   T("LidarSlam 后台线程持续把点云积分进占据栅格",
                     "LidarSlam's thread integrates every cloud into the grid"),
                   T("存到 maps/<name>；返回 rooms、failed、known_m2、occupied_m2",
                     "Save to maps/<name>; return rooms, failed, known_m2, occupied_m2")],
             chain=[(T("build_map 工具（harness/tools/robot_tools.py）", "build_map tool (harness/tools/robot_tools.py)"), T("""
build_map(name) -> «房间按距离由近到远‖rooms, nearest first»
└ for room: navigator.go_to_room(room)
   └ «scan_turns 次‖scan_turns times»: turn(2π / scan_turns) -> settle()
   «（LidarSlam._run 线程同时 grid.integrate() 每帧点云）‖(LidarSlam._run meanwhile grid.integrate()s each cloud)»
└ slam.save_map(name) -> MapManager.save_map
   -> $RH_DATA_ROOT/maps/<name>/map.pgm + «元数据‖metadata»
└ ToolResult.data = {rooms, failed, known_m2, occupied_m2}
"""))],
             result=T("PASS · 3 个房间都建了图，已知 87.4 m²、占据 4.4 m²，无失败",
                      "PASS · all 3 rooms mapped, 87.4 m² known, 4.4 m² occupied, none failed"),
             criterion=T("build_map 返回 ok，且 failed 为空", "build_map returns ok and failed is empty"),
             usage=T(f"""
{RUN} D       # «2 倍速视频；地图 -> $RH_DATA_ROOT/maps/sim_house（E 要用）‖2x video; saves $RH_DATA_ROOT/maps/sim_house for E»
# «演示里：build_map 是 agent 工具（LLM 可调用；mock LLM 不会规划它）‖in the demo: build_map is an agent tool (an LLM can call it; the mock LLM never plans it)»
.venv/bin/python -m pytest -q workstation/workstation/slam workstation/workstation/harness/tests/test_robot_tools_motion.py
.venv/bin/python -m pytest -q -m integration integration_tests/test_mujoco_stack.py -k build_map   # «与真墙比对‖against the true walls»
"""),
             tests=[("harness/tests/test_robot_tools_motion.py", T("走访每个房间并存图；不可达房间；全失败不存",
                                                                   "visits every room, saves; unreachable rooms")),
                    ("harness/tests/test_integration_robot_tools.py", T("mock 机器人上跑工具链（含建图）",
                                                                        "tool chain on the mock robot (incl. mapping)")),
                    ("slam/tests/test_map_manager.py", T("PGM 读写、栅格坐标、膨胀、列出地图",
                                                         "PGM round trip, cells, inflation, list maps")),
                    ("slam/tests/test_lidar_slam.py", T("点云安装 / 清理 / 调平、真机点云跟踪",
                                                        "cloud mount / cleaning / levelling, real tracking")),
                    ("integration_tests/test_mujoco_stack.py::test_build_map_matches_the_true_walls",
                     T("MuJoCo 建图，占据格与真墙比对", "MuJoCo map checked against the true walls"))]),
        dict(id="E", name=T("SLAM 定位", "SLAM localization"), video="E",
             sub=T("LidarSlam：点云 + 漂移里程计 → 扫描匹配 → 位姿；定位模式不写地图",
                   "LidarSlam: cloud + drifting odometry → scan matching → pose; localization never writes the map"),
             func=[T("内置激光 SLAM：MID-360 点云 + 漂移里程计 → 位姿与栅格",
                     "Lidar SLAM: MID-360 cloud + drifting odometry → pose and grid"),
                   T("mapping 持续更新地图；localization 只匹配已存地图、不写",
                     "mapping updates the map; localization only matches a saved one"),
                   T("预处理：去 NaN、T_lidar + IMU 调平、高度切片、体素降采样",
                     "Scan prep: no NaN, T_lidar + IMU level, height slice, voxels")],
             chain=[(T("LidarSlam（workstation/workstation/slam/lidar_slam.py）",
                       "LidarSlam (workstation/workstation/slam/lidar_slam.py)"), T("""
LidarSlam._run«（后台线程）‖ (background thread)»
└ robot.latest_cloud() + robot.latest_odom()
└ process(cloud, odom_pose)
   ├ scan_points: «去 NaN、T_lidar + IMU 调平、高度切片、体素‖no NaN, T_lidar + IMU level, height slice, voxel»
   ├ «预测: 里程计增量‖prediction: odometry delta»
   ├ match(): «相关性扫描匹配（由粗到细）‖correlative scan matching, coarse to fine»
   └ grid.integrate()       # «仅 mapping；localization 不写‖mapping only, never in localization»
└ get_pose() / get_occupancy() / current_room()
"""))],
             result=T("PASS · 所有房间都到达；在已存地图上定位：误差均值 3.6 cm、最大 5.7 cm，地图未改动",
                      "PASS · all rooms reached, localized on the saved map: mean error 3.6 cm, max 5.7 cm, map "
                      "unchanged"),
             criterion=T("kitchen、room_b、room_a 都到达，且 SLAM 与真值位置误差最大 < 0.15 m",
                         "kitchen, room_b and room_a reached, max SLAM vs ground-truth error < 0.15 m"),
             usage=T(f"""
{RUN} D       # «先建图（存 maps/sim_house）‖map first (saves maps/sim_house)»
{RUN} E       # «再定位（同一个 RH_DATA_ROOT）‖then localize (same RH_DATA_ROOT)»
# «E 用‖E uses» build_context(..., overrides={{"slam": ["slam.mode=localization", "slam.map_name=sim_house"]}})«；‖»
# «演示（--core-exp mujoco）用 slam=lidar 建图模式；launcher 的 key=value 只改 core 配置，传不了 slam.*‖the demo (--core-exp mujoco) runs slam=lidar in mapping mode; launcher key=value only reaches the core config, not slam.*»
.venv/bin/python -m pytest -q workstation/workstation/slam
"""),
             tests=[("slam/tests/test_lidar_slam.py", T("基座系点云不变、真机点云安装与清理、调平",
                                                        "base-frame scan unchanged, real cloud, levelling")),
                    ("slam/tests/test_ate_rpe.py", T("ATE / RPE 轨迹误差指标", "ATE / RPE trajectory error metrics")),
                    ("slam/tests/test_semantic_map.py", T("房间别名、目标、记住物体、台面",
                                                          "room aliases, goals, remembered objects, surfaces")),
                    ("slam/tests/test_map_manager.py", T("地图保存 / 加载", "map save / load")),
                    ("slam/tests/test_integration_slam.py", T("跟踪真值、噪声 ATE 有界、过门换房间",
                                                              "tracks truth, bounded noisy ATE, room change")),
                    ("sim/tests/test_isaac_backend.py", T("里程计按比例与偏航漂移（与 MuJoCo 同）",
                                                          "odometry drifts in scale and yaw (as MuJoCo)"))]),
        dict(id="F", name=T("感知", "Perception"), video="F",
             sub=T("YOLO11 检测 + box 掩码 + 深度 → 3-D；去掉支撑面；真机用 SLAM 位姿",
                   "YOLO11 + box mask + depth → 3-D; support removed; the SLAM pose on the real robot"),
             func=[T("找苹果、香蕉、杯子：YOLO11 检测 + box 掩码 + 深度投影",
                     "Find apple, banana, cup: YOLO11 + box mask + depth lifting"),
                   T("remove_support 去掉掩码里的桌面点（香蕉 7.2 → 1.0 cm）",
                     "remove_support drops the mask's table top (banana 7.2 → 1.0 cm)"),
                   T("真机无 T_map_cam：fresh_frame 用 slam.get_pose() @ T_base_cam",
                     "Real robot: fresh_frame uses slam.get_pose() @ T_base_cam")],
             chain=[(T("Perception（workstation/workstation/perception）", "Perception (workstation/workstation/perception)"),
                     T("""
Perception.find(query) -> observe(frame)
└ PerceptionPipeline.locate_all(frame)
   ├ detector.detect (YOLO11) -> segmenter.segment (box)
   └ lift(): mask_to_points -> points_to_map(T_map_cam)
      -> remove_support -> remove_outliers -> object_centroid
└ last_detections / last_frame      # «dashboard 画框用‖boxes drawn by the dashboard»
«真机‖real»: fresh_frame(): T_map_cam = slam.get_pose() @ T_base_cam
"""))],
             result=T("PASS · 机器人坐标系误差（远 / 近）：\n苹果 1.5 / 0.9 cm、香蕉 1.6 / 1.0 cm、杯子 1.6 / 1.9 cm",
                      "PASS · robot-frame error far / near:\napple 1.5 / 0.9 cm, banana 1.6 / 1.0 cm, cup 1.6 / 1.9 cm"),
             criterion=T("每个物体都找到并走近，近处机器人坐标误差 < 3 cm（地图坐标误差另含 SLAM 误差）",
                         "every object found and approached, robot-frame error up close < 3 cm (the map-frame error "
                         "adds SLAM error)"),
             usage=f"""
{RUN} F
{DEMO} \\
    --task "find the cup in the kitchen"
.venv/bin/python -m pytest -q workstation/workstation/perception
""",
             tests=[("perception/tests/test_lift_support.py", T("框内桌面点被去掉、长物体保持完整",
                                                                "table top in the box mask dropped; long objects kept")),
                    ("perception/tests/test_lift_3d.py", T("中心像素投影、无效深度、离群点",
                                                           "center pixel projection, invalid depth, outliers")),
                    ("perception/tests/test_pipeline.py", T("查询归一化、需要相机位姿、按分数排序",
                                                            "query normalization, camera pose, sorted by score")),
                    ("perception/tests/test_api.py", T("感知 HTTP API 客户端 / 服务端", "perception HTTP API client / server")),
                    ("perception/tests/test_integration_perception.py", T("mock 机器人上端到端感知",
                                                                          "end-to-end perception on the mock robot")),
                    ("harness/tests/test_visit_surfaces_two_sides.py", T("第一侧没看到就从另一侧再看",
                                                                         "a miss gets a second look from another side")),
                    ("perception/tests/test_models_gpu.py", T("真模型（YOLO / SAM2），需要 GPU",
                                                              "real models (YOLO / SAM2), needs a GPU")),
                    ("dashboard/viz/tests/test_overview.py::test_draw_detections_boxes_and_labels",
                     T("检测框与标签画到相机图上", "detection boxes and labels on the camera image"))]),
        dict(id="G", name=T("LLM 规划", "LLM planning"), video="G",
             sub=T("planner → validator → sandbox → executor → verifier → 失败反馈重规划",
                   "planner → validator → sandbox → executor → verifier → failure feedback and replanning"),
             func=[T("本地 Qwen3-VL-2B（MPS、OpenAI API）按技能、房间、事实写计划",
                     "Local Qwen3-VL-2B (MPS, OpenAI API) plans from skills and facts"),
                   T("validator 干跑前置条件、要求目标；ToolSandbox 限工具与预算",
                     "validator dry-runs preconditions, needs a goal; sandbox limits"),
                   T("verifier 用感知核对目标；失败反馈给 LLM 重规划",
                     "verifier checks the goal by perception; failures feed a replan")],
             chain=[(T("规划 + 校验", "plan + validate"), T("""
Agent.from_context(ctx, exp)
   # exp > core.stack.harness > fallback > «默认‖default»
└ Agent.run(task)
   └ planner.plan: PLANNER_SYSTEM + skills + rooms + world facts
      -> llm.chat: OpenAIChatClient -> local_server / vLLM
                 | MockLLM  -> parse_plan
   └ validator.validate(plan)   # «干跑前置条件，必须有 goal‖dry-run preconditions, needs a goal»
""")), (T("执行 + 验证 + 重规划", "execute + verify + replan"), T("""
   └ Executor.run -> _run_skill«（skills/library YAML）‖ (skills/library YAML)»
      -> sandbox.call(tool)  # «白名单、超时、动作预算、审批‖allow-list, timeouts, budget, approval»
      -> robot_tools.*
   └ verifier.verify(goal): object_in -> search_object
                            hand_empty -> is_holding
   └ «失败 -> 反馈 -> 重规划（≤ max_replans）‖failure -> feedback -> replan (≤ max_replans) »-> AgentResult
«LLM 服务‖LLM server»: local_server.main() -> FastAPI /v1/chat/completions
          -> LocalChatModel.generate (transformers, mps)
"""))],
             result=T("PASS · Qwen3-VL-2B 取物成功，2 次尝试，98 s，苹果在 table_b 上\n"
                      "（第一个计划被 validator 拒绝：目标不对，机器人没动）",
                      "PASS · Qwen3-VL-2B fetch in 2 attempts, 98 s, apple on table_b\n"
                      "(the validator rejected the first plan: wrong goal, no motion)"),
             criterion=T("agent 成功，且苹果真值位置在 table_b 上", "the agent succeeds and the apple's true position is on table_b"),
             usage=T(f"""
workstation/workstation/harness/scripts/serve_llm.sh qwen3_vl_2b --transformers     # «终端 A：LLM :8000‖terminal A: LLM :8000»
{RUN} G       # «终端 B‖terminal B»
# «演示里：harness 实验 sim 默认 mock LLM -> 页面 Set LLM 选 qwen3_vl_2b（或 curl set_llm，见 K），再输入任务点 Run‖in the demo: harness exp sim starts with the mock LLM -> pick qwen3_vl_2b with Set LLM (or curl set_llm, see K), then Run a task»
.venv/bin/python -m pytest -q workstation/workstation/harness workstation/workstation/core/tests/test_harness_stack_exp.py
"""),
             tests=[("harness/tests/test_planner.py", T("提取 JSON、计划形状、乱码重问、mock 计划",
                                                       "JSON extraction, plan shapes, re-ask, mock plans")),
                    ("harness/tests/test_validator_goal.py", T("无目标的技能计划被拒、加目标通过",
                                                               "skill plan without a goal rejected, with one ok")),
                    ("harness/tests/test_validator.py", T("参数类型、前置条件", "parameter types, preconditions")),
                    ("harness/tests/test_executor.py", T("技能步骤 → 工具、重试", "skill steps → tools, retries")),
                    ("harness/tests/test_gates.py", T("无前置条件 / 超预算的移动计划被拒",
                                                      "moving plans without preconditions / over budget")),
                    ("harness/tests/test_sandbox_runtime.py", T("工具白名单、超时、动作预算",
                                                                "tool allow-list, timeouts, motion budget")),
                    ("harness/tests/test_local_server.py", T("图文消息、JSON 模式、路由、客户端互通",
                                                             "text + image parts, JSON mode, routes, client")),
                    ("harness/tests/test_integration_harness.py", T("mock 机器人上的端到端 agent",
                                                                    "end-to-end agent on the mock robot")),
                    ("core/tests/test_harness_stack_exp.py", T("harness 实验的优先级、launcher 传参",
                                                               "harness experiment precedence, launcher args"))]),
        dict(id="H", name=T("可视化", "Visualization"), video="H",
             sub=T("dashboard /overview：仿真视角、相机 + 检测、SLAM 地图、agent；按钮与录像",
                   "dashboard /overview: sim view, camera + detections, SLAM map, agent; buttons and recording"),
             func=[T("/overview：仿真视角、相机 + 检测框、SLAM 地图、agent 步骤",
                     "/overview: sim view, camera + detections, SLAM map, agent steps"),
                   T("按钮：Run / Cancel / Approve / 选 LLM / E-STOP / Record",
                     "Buttons: Run / Cancel / Approve / Set LLM / E-STOP / Record"),
                   T("仿真端第三人称渲染时墙体透明，经 g1link 的 view 话题发布",
                     "Sim side: third-person view, see-through walls, g1link 'view'")],
             chain=[(T("页面 ← 工作站", "page ← workstation"), T("""
«浏览器‖browser» GET /overview -> static/overview.html«（每 0.7 s 轮询）‖ (polls every 0.7 s)»
└ GET /api/panels/overview -> OverviewPanel.poll -> collect()
   ├ robot.latest_view()              # «g1link 'view' 话题‖g1link 'view' topic»
   ├ latest_rgbd + perception.last_detections -> draw_detections
   ├ slam.get_occupancy + trail + nav.current_path
   │     -> render_overview_map
   └ _agent_status()
└ GET /api/panels/overview/image/{view,camera,map}
""")), (T("按钮 / 录像 / 仿真端", "buttons / recording / sim side"), T("""
run / cancel / approve / set_llm -> HarnessPanel.on_control
Record -> record_start -> OverviewRecorder «线程‖thread» -> poll
   -> compose_frame -> _Writer (cv2 H.264 | ffmpeg) -> videos/*.mp4
«仿真‖sim»: SimServer._loop -> render_view -> render_third_person
   «（墙体临时透明）‖(walls see-through while rendering) »-> view_frame -> publish_view
"""))],
             result=T("PASS · 整个取物由 dashboard 驱动；view / camera / map 三张图都在",
                      "PASS · the whole fetch driven from the dashboard; view / camera / map all served"),
             criterion=T("agent 成功、苹果在 table_b 上，且 /api/panels/overview 列出 view、camera、map",
                         "the agent succeeds, the apple is on table_b and /api/panels/overview lists view, camera, map"),
             usage=T(f"""
{RUN} H         # «POST .../harness/control/run 启动（mock LLM）‖started by POST .../harness/control/run (mock LLM)»
{DEMO}
# «打开 http://127.0.0.1:{PORT}/overview：输入任务点 Run；Record 录像写到 data_out/videos/‖open http://127.0.0.1:{PORT}/overview: type a task, Run; Record writes to data_out/videos/»
curl -s http://127.0.0.1:{PORT}/api/panels/overview | python -m json.tool | head      # «面板 JSON（snapshot.images）‖panel JSON (snapshot.images)»
.venv/bin/python -m pytest -q workstation/workstation/dashboard common/g1link/tests/test_view_topic.py \\
    workstation/workstation/sim/tests/test_sim_server_view.py
"""),
             tests=[("dashboard/viz/tests/test_overview.py", T("画检测框、地图裁剪、轨迹 / 路径 / 真值",
                                                               "detection boxes, map crop, trail / path / truth")),
                    ("dashboard/tests/test_server_overview.py", T("页面可访问、图像列表、无仿真视角",
                                                                  "page served, image list, no sim view")),
                    ("dashboard/tests/test_recorder.py", T("画面拼接、状态行、写出视频", "frame layout, status lines, writes a video")),
                    ("dashboard/tests/test_integration_overview.py", T("mock 机器人上的 overview", "overview on the mock robot")),
                    ("dashboard/tests/test_integration_recording.py", T("用页面控件录一个任务",
                                                                        "record a task from the page controls")),
                    ("g1link/tests/test_view_topic.py", T("'view' 是独立传感器话题、按话题分发",
                                                          "'view' is its own sensor topic, routed by topic")),
                    ("sim/tests/test_sim_server_view.py", T("循环线程渲染、view_hz、失败只记日志",
                                                            "renders on the loop thread, view_hz, logs failures")),
                    ("sim/tests/test_mujoco_physics.py", T("第三人称渲染墙体透视且会恢复",
                                                           "third-person render: see-through walls, restored")),
                    ("integration_tests/test_mujoco_stack.py::test_agent_fetch_started_from_the_dashboard",
                     T("MuJoCo 中从 dashboard 启动取物", "fetch started from the dashboard in MuJoCo"))]),
        dict(id="I", name=T("换机器人", "Robot change"), video="I",
             sub=T("两边覆盖 robot.name：registry 选资源 / 控制器，RobotModel 定导航与操作",
                   "robot.name on both sides: the registry picks assets / controller, the RobotModel sets navigation "
                   "and manipulation"),
             func=[T("两个进程都设 robot.name（或 RH_ROBOT），代码不变",
                     "Both processes set robot.name (or RH_ROBOT); no code changes"),
                   T("仿真：registry.ROBOTS[name]；有 MJCF 用物理，否则运动学代理",
                     "Sim: registry.ROBOTS[name]; MJCF → physics, else kinematic proxy"),
                   T("工作站：load_robot_model 定膨胀、停靠、手臂、IK、相机外参",
                     "Workstation: load_robot_model sets inflation, arms, IK, camera")],
             chain=[(T("仿真进程", "sim process"), T("""
make_sim_robot(cfg) -> registry.ROBOTS[name]
   RobotAsset(mjcf, usd, policy, spawn_height, sensor_body)
├ «MJCF 已安装 -> MujocoPhysicsRobot‖MJCF installed -> MujocoPhysicsRobot»
│                # g1_dex1, g1_inspire, xlerobot
└ «否则        -> MujocoSimRobot 运动学代理‖otherwise      -> MujocoSimRobot (kinematic proxy)»
                 # g1d_dex1, dual_xarm6
controller_name(model): legged -> leg_policy
                      | wheeled -> wheels | fixed -> fixed
""")), (T("工作站进程", "workstation process"), """
load_robot_model(name)          # common/configs/robot/<name>.yaml
├ make_navigator: model.nav_inflation / standoff
├ make_manipulation: arms, end effector, IK
└ perception: T_base_cam
""")],
             result=T("PASS · G1 + Inspire 灵巧手（g1_inspire）取物成功，1 次尝试，88 s，苹果在 table_b 上",
                      "PASS · G1 with Inspire hands (g1_inspire): 1 attempt, 88 s, apple on table_b"),
             criterion=T("agent 成功，且苹果真值位置在 table_b 上", "the agent succeeds and the apple's true position is on table_b"),
             usage=T(f"""
{RUN} I            # «g1_inspire 取苹果送到 room B‖g1_inspire fetches the apple to room B»
{RUN} I2           # «同一个取物换成 xlerobot（mujoco_xlerobot）‖the same fetch on xlerobot (mujoco_xlerobot)»
# «演示里：--robot 同时设置仿真和工作站（g1_dex1  g1_inspire  g1d_dex1  xlerobot  dual_xarm6）‖in the demo: --robot sets both the sim and the workstation (g1_dex1  g1_inspire  g1d_dex1  xlerobot  dual_xarm6)»
{DEMO} --robot g1_inspire
{XLE_DEMO}
{DEMO} \\
    --robot g1d_dex1 --exp manipulation=mock --task "go to Room B"      # «无手臂 MJCF 的代理机器人要 mock 操作‖proxy robots without an arm MJCF need mock manipulation»
"""),
             tests=[("sim/tests/test_embodiment_sims.py", T("实验选机器人 / 场景 / 控制器；XLeRobot 能开",
                                                            "experiments pick robot / scene / controller")),
                    ("sim/tests/test_mujoco_physics.py", T("两种 G1 能走、代理机器人能开、固定基座不走",
                                                           "both G1s walk, proxies drive, fixed base stays")),
                    ("sim/tests/test_xlerobot_sim.py", T("XLeRobot MJCF、全向轮、夹爪抓苹果、深度扫描",
                                                         "XLeRobot MJCF, omni wheels, jaw grasp, depth scan")),
                    ("core/tests/test_embodiments_mock.py", T("双臂选够得着的手、XLeRobot 到桌前取物",
                                                              "dual arm picks the arm that reaches; XLeRobot")),
                    ("core/tests/test_mujoco_stack_config.py", T("仿真与工作站共用房屋和机器人",
                                                                 "sim and workstation share house and robot")),
                    ("harness/tests/test_integration_embodiments.py", T("xArm 放积木、XLeRobot 放玩具（mock）",
                                                                        "xArm block, XLeRobot toy in a basket")),
                    ("sim/tests/test_isaac_backend.py", T("Isaac 资源、传感器安装与 MuJoCo 一致",
                                                          "Isaac assets, sensor mounts match MuJoCo"))]),
        dict(id="J", name=T("换场景", "Scene change"), video="J",
             sub=T("一个布局文件同时驱动仿真场景与工作站语义地图",
                   "one layout file drives both the sim scene and the workstation's semantic map"),
             func=[T("场景 = 一个布局文件：房间、墙、桌子、家具、YCB 物体",
                     "Scene = one layout file: rooms, walls, tables, fixtures, objects"),
                   T("仿真与工作站读同一个文件：仿真搭场景，工作站建语义地图",
                     "Sim and workstation read the same file: scene vs semantic map"),
                   T("household：苹果从 room A 送到 0.9 m 高的厨房桌",
                     "household: the apple goes from room A to the 0.9 m kitchen table")],
             chain=[(T("仿真进程 + 工作站进程", "sim process + workstation process"), T("""
«仿真‖sim»: registry.scene_layout(cfg)   # «sim.scene.name 或 mock_world‖sim.scene.name or mock_world»
  -> RoomLayout -> «墙 / 桌子 / 家具 / YCB 物体‖walls / tables / fixtures / YCB objects» -> MJCF
  -> reset()                       # «拒绝出生在桌子里‖refuses a spawn in a table»
«工作站: 同一个文件‖workstation: same file» -> SemanticMap(rooms, surfaces)
  -> room_goal / approach_surface / free_place_target
  -> obstacle_map                  # «桌子、家具也是障碍‖tables / fixtures too»
«场景: house  sim_house  household  sim_household  tabletop  lowtable‖scenes: house sim_house household sim_household tabletop lowtable»
"""))],
             result=T("PASS · household：苹果从 room A 放到 kitchen_table（0.9 m 高）\n1 次尝试，82 s",
                      "PASS · household: apple from room A onto kitchen_table (0.9 m high)\n1 attempt, 82 s"),
             criterion=T("agent 成功，且苹果真值位置在 kitchen_table 上",
                         "the agent succeeds and the apple's true position is on kitchen_table"),
             usage=T(f"""
{RUN} J
# «演示里：--world 同时设置仿真场景和工作站语义地图（只改 sim.scene.name 会两边不一致）‖in the demo: --world sets both the sim scene and the semantic map (sim.scene.name alone changes only the sim)»
{DEMO} --world sim_household.yaml \\
    --task "pick up the apple from room A and place it to the kitchen"
"""),
             tests=[("sim/tests/test_scene_layouts.py", T("物体都在台面上、出生点空旷、未知场景报错",
                                                          "objects over surfaces, free spawn, unknown scene")),
                    ("sim/tests/test_room_layout.py", T("布局 → 墙 / 桌子 / 物体", "layout → walls / tables / objects")),
                    ("sim/tests/test_hollow_fixtures.py", T("冰箱 / 洗衣机等空心家具", "hollow fixtures (fridge, washer)")),
                    ("manipulation/tests/test_place_over_high_tops.py", T("高台面先抬高、place_reach 随高度",
                                                                          "high tops: rise first; place_reach")),
                    ("harness/tests/test_place_high_top_tools.py", T("放到台面内侧、掉到地上会被发现",
                                                                     "put down inside the edge; falls caught")),
                    ("harness/tests/test_place_spot.py", T("放置点避开桌上已有物体", "place spot avoids objects on the table")),
                    ("harness/tests/test_place_look_at_surface.py", T("放置前先看台面、避开香蕉",
                                                                      "looks before placing, clear of the banana")),
                    ("harness/tests/test_integration_household.py", T("household 场景端到端（mock）",
                                                                      "household scene end to end (mock)"))]),
        dict(id="K", name=T("换 LLM", "LLM change"), video="K",
             sub=T("配置选 preset；运行中在 dashboard 切换（只在任务之间）",
                   "pick a preset in the config; switch in the dashboard at runtime (between tasks only)"),
             func=[T("配置：harness.llm.backend（mock | openai）+ harness.llm.preset",
                     "Config: harness.llm.backend (mock | openai) + harness.llm.preset"),
                   T("运行时：dashboard 下拉框切换，只在两个任务之间允许",
                     "Runtime: the dashboard dropdown, only between two tasks"),
                   T("示例：mock LLM 走到 room B，再切到 Qwen3-VL-2B 走到厨房",
                     "Example: mock LLM walks to room B, then Qwen3-VL-2B to the kitchen")],
             chain=[(T("配置 / 运行时切换", "config / runtime switch"), T("""
«配置‖config»: harness.llm.{backend, preset} -> make_llm(cfg)
  -> presets.resolve(preset) -> OpenAIChatClient | MockLLM
«运行时: dashboard 下拉框‖runtime: dashboard dropdown»
  -> POST /api/panels/harness/control/set_llm {backend, preset}
  -> HarnessPanel.on_control -> Agent.set_llm(**changes)
  -> OmegaConf.merge(h.llm, changes) -> make_llm
  -> self.llm = planner.llm    # «仅 idle / succeeded / failed‖only idle / succeeded / failed»
"""))],
             result=T("PASS · mock LLM 到 room B；切到 Qwen3-VL-2B 到 kitchen；两次都成功、都在对的房间",
                      "PASS · mock LLM to room B, then Qwen3-VL-2B to the kitchen: both succeeded, in the right room"),
             criterion=T("两次 agent 都成功，且 current_room() 分别是 room_b、kitchen",
                         "both agent runs succeed and current_room() is room_b, then kitchen"),
             usage=T(f"""
workstation/workstation/harness/scripts/serve_llm.sh qwen3_vl_2b --transformers     # «终端 A‖terminal A»
{RUN} K       # «终端 B‖terminal B»
curl -X POST http://127.0.0.1:{PORT}/api/panels/harness/control/set_llm -H 'content-type: application/json' \\
     -d '{{"backend": "openai", "preset": "qwen3_vl_2b"}}'          # «= 页面 Set LLM；‖= Set LLM in the page; »{{"backend": "mock"}} «切回‖switches back»
python -m workstation.harness.cli llm list                           # «所有 preset（qwen3_vl_2b gemma4_e4b kimi …）‖every preset (qwen3_vl_2b gemma4_e4b kimi …)»
"""),
             tests=[("harness/tests/test_agent_llm_switch.py", T("换 LLM、运行中拒绝、任务间允许、面板控件",
                                                                 "swap, refused while running, panel control")),
                    ("harness/tests/test_llm_presets.py", T("preset 解析、字段覆盖、托管需 key、不可达",
                                                            "presets, overrides, hosted needs a key")),
                    ("harness/tests/test_local_server.py", T("本地 OpenAI 兼容服务、设备选择",
                                                             "local OpenAI-compatible server, device choice")),
                    ("harness/tests/test_config.py", T("所有 harness 实验能加载", "every harness experiment loads"))]),
    ]


def find(robot: str, task: str, pattern: str) -> tuple[str, ...]:
    """The groups of `pattern` in the batch log's RESULT details of (robot, task); fails the build when it changed."""
    m = re.search(pattern, BATCH[(robot, task)][1])
    if not m:
        raise SystemExit(f"{XLE_LOG.name}: {robot} {task}: {pattern!r} not in {BATCH[(robot, task)][1]!r}")
    return m.groups()


def verdict(robot: str, task: str) -> str:
    return "PASS" if BATCH[(robot, task)][0] else "FAIL"


FETCH = {"G": ("Qwen3-VL-2B 取物", "the Qwen3-VL-2B fetch", "table_b"),
         "I": ("G1（Dex1-1）取物", "the G1 (Dex1-1) fetch", "table_b"),
         "J": ("household 取物", "the household fetch", "kitchen_table"),
         "I2": ("XLeRobot 取物", "the XLeRobot fetch", "table_b"),
         "g1 I": ("g1_inspire 取物", "the g1_inspire fetch", "table_b")}


def attempts(n: str) -> str:
    return f"{n} attempt" + ("" if n == "1" else "s")


def fetch_text(robot: str, task: str) -> str:
    who_zh, who_en, surface = FETCH.get(f"{robot} {task}", FETCH[task])
    ok, n, s, on = find(robot, task, rf"agent (\w+) \((\d+) attempt\(s\), (\d+)s\); apple on {surface}: (\w+)")
    tries = attempts(n)
    if ok == "SUCCESS" and on == "True":
        return T(f"{who_zh}成功：{n} 次尝试，{s} s，苹果在 {surface} 上",
                 f"{who_en} succeeded: {tries}, {s} s, apple on {surface}")
    return T(f"{who_zh}失败：agent {ok}，{n} 次尝试，{s} s；苹果在 {surface} 上：{on}",
             f"{who_en} failed: agent {ok}, {tries}, {s} s; apple on {surface}: {on}")


def measured(robot: str, task: str) -> str:
    """What the batch log's RESULT line of (robot, task) measured, in the current language."""
    if robot == "g1":  # I2: the G1's fetch on the XLeRobot; B / I / J: the G1 re-checked after the XLeRobot changes
        if task == "B":
            return T("握住苹果，高出 table_a {} m", "apple held {} m above table_a").format(
                *find("g1", "B", r"apple ([\d.-]+) m above"))
        return fetch_text(robot, task)
    if task == "A":
        a, v, s, sv, r1, r2 = find(robot, task, r"ran ([\d.]+) m .*?\(([\d.]+) m/s while.*?sideways ([\d.]+) m "
                                                r"\(([\d.]+) m/s.*navigated room_b (\w+), kitchen (\w+)")
        rooms = T("到达 room_b、kitchen", "reached room_b and kitchen") if r1 == r2 == "True" else \
            f"room_b {r1}, kitchen {r2}"
        return T(f"直行 {a} m（{v} m/s）、侧移 {s} m（{sv} m/s）；{rooms}",
                 f"{a} m ahead ({v} m/s), {s} m sideways ({sv} m/s); {rooms}")
    if task == "B":
        held, h = find(robot, task, r"held (\{.*?\}), apple ([\d.-]+) m above table_a")
        arm = re.search(r"'(left|right)': 'apple'", held)
        if arm is None:
            return T(f"没握住苹果（{held}），苹果高出 table_a {h} m", f"apple not held ({held}), {h} m above table_a")
        return T(f"{'左' if arm.group(1) == 'left' else '右'}臂握住苹果，高出 table_a {h} m",
                 f"apple held in the {arm.group(1)} jaw, {h} m above table_a")
    if task == "C":
        w, t, e, g = find(robot, task, r"walked ([\d.]+) m, turned (-?\d+) deg, wrist error (\d+) mm, "
                                       r"gripper ([\d.]+)")
        return T(f"走 {w} m、转 {t}°、腕部误差 {e} mm、夹爪 {g}",
                 f"walked {w} m, turned {t}°, wrist error {e} mm, jaw {g}")
    if task == "D":
        rooms, failed, k, o = find(robot, task, r"rooms \[(.*?)\], failed \[(.*?)\], known ([\d.]+) m2, "
                                                r"occupied ([\d.]+) m2")
        if failed:
            return T(f"房间 [{rooms}]，失败 [{failed}]；已知 {k} m²、占据 {o} m²",
                     f"rooms [{rooms}], failed [{failed}]; {k} m² known, {o} m² occupied")
        n = len(rooms.split(","))
        return T(f"{n} 个房间都建了图：已知 {k} m²、占据 {o} m²", f"{n} rooms mapped: {k} m² known, {o} m² occupied")
    if task == "E":
        reached, m, x, same = find(robot, task, r"rooms reached \[(.*?)\], SLAM error mean ([\d.]+) cm "
                                                r"max ([\d.]+) cm(?:, map unchanged (\w+))?")
        rooms = T("三个房间都到", "all rooms reached") if "False" not in reached else \
            T(f"到达 [{reached}]", f"reached [{reached}]")
        if same is None:  # a re-run (RERUNS): the D + E recording of 22:08
            return T(f"{rooms}；SLAM 误差均值 {m} cm、最大 {x} cm（D + E 复跑）",
                     f"{rooms}; SLAM error mean {m} cm, max {x} cm (D + E re-run)")
        return T(f"{rooms}；SLAM 误差均值 {m} cm、最大 {x} cm；地图{'未改动' if same == 'True' else '被改动'}",
                 f"{rooms}; SLAM error mean {m} cm, max {x} cm; map {'unchanged' if same == 'True' else 'changed'}")
    if task == "F":
        e = {o: find(robot, task, rf"{o}: robot-frame error far ([\d.]+) cm, near ([\d.]+) cm")
             for o in ("apple", "banana", "cup")}
        near, far = " / ".join(e[o][1] for o in e), " / ".join(e[o][0] for o in e)
        return T(f"近处机器人坐标误差：苹果 / 香蕉 / 杯子 {near} cm（远处 {far} cm）",
                 f"near robot-frame error: apple / banana / cup {near} cm (far {far} cm)")
    if task in ("G", "I", "J"):
        return fetch_text(robot, task)
    if task == "H":
        ok, imgs = find(robot, task, r"agent (\w+), dashboard images \[(.*?)\]")
        imgs = imgs.replace("'", "").replace(",", " /")
        return T(f"取物{'成功' if ok == 'True' else '失败'}；dashboard 图像 {imgs}",
                 f"fetch {'succeeded' if ok == 'True' else 'failed'}; dashboard images {imgs}")
    if task == "K":
        s1, r1, s2, r2 = find(robot, task, r"MockLLM: success (\w+), in room (\w+); qwen3_vl_2b: .*?: success (\w+), "
                                           r"in room (\w+)")
        if s1 == r1 == s2 == r2 == "True":
            return T("mock LLM 与 Qwen3-VL-2B 都成功，都在对的房间",
                     "mock LLM and Qwen3-VL-2B both succeeded, each in the right room")
        return T(f"mock：成功 {s1}、房间对 {r1}；Qwen：成功 {s2}、房间对 {r2}",
                 f"mock: success {s1}, room {r1}; Qwen: success {s2}, room {r2}")
    raise KeyError(task)


def xlerobot_i2() -> dict:
    """I2 of the G1's list: the G1's fetch with robot.name = xlerobot (record_task.py task_I2)."""
    return dict(
        name="G1 → XLeRobot",
        sub=T("G1 的取物任务换成 XLeRobot：全向轮底盘、两条 SO-101 手臂、深度相机 SLAM；代码不变",
              "the G1's fetch on the XLeRobot: omni-wheel base, two SO-101 arms, depth-camera SLAM; no code changes"),
        func=[T("record_task.py I2：G1 的取物任务，robot.name = xlerobot",
                "record_task.py I2: the G1's fetch with robot.name = xlerobot"),
              T("仿真 mujoco_xlerobot：XLeRobot MJCF 全物理，无激光雷达",
                "Sim mujoco_xlerobot: the XLeRobot MJCF in full physics"),
              T("工作站 mujoco_xlerobot：深度扫描 SLAM、SO-101 IK",
                "Workstation mujoco_xlerobot: depth-scan SLAM, SO-101 IK")],
        chain=T("""
record_task.py I2 -> setup("g1", "I2"): robot.name = xlerobot
  -> «仿真‖sim» exp mujoco_xlerobot + core exp mujoco_xlerobot
make_sim_robot -> ROBOTS["xlerobot"] -> MujocoPhysicsRobot
  «轮速 -> 机体速度；SO-101 位置伺服 + 重力补偿；夹爪物理抓取‖wheel speeds -> body twist; SO-101 servos; physical jaws»
Agent.run("pick up the apple from room A and place it to Room B")
  go_to_room(room_a) -> find_object(apple) -> pick_object(apple)
  -> go_to_room(room_b) -> place_object(apple)          # MockLLM
«SLAM: depth_xlerobot（头部深度图当 2-D 扫描，无激光雷达）‖SLAM: depth_xlerobot (the head depth image as a 2-D scan)»
"""),
        result=f"{verdict('g1', 'I2')} · {measured('g1', 'I2')}",
        criterion=T("agent 成功，且苹果真值位置在 table_b 上", "the agent succeeds and the apple's true position is on table_b"))


def xle_tasks() -> dict[str, dict]:
    """What each task does on the XLeRobot (record_task.py --robot xlerobot <T>) and its pass check."""
    return {
        "A": dict(what=T("全速前进 0.25 m/s 5 s，侧移 0.2 m/s 3 s（全向轮），再导航 room_b → kitchen",
                         "0.25 m/s ahead for 5 s, 0.2 m/s sideways for 3 s (omni base), then navigate room_b → kitchen"),
                  check=T("直行 > 1.1 m、侧移 > 0.5 m、两个房间都到", "> 1.1 m ahead, > 0.5 m sideways, both rooms reached")),
        "B": dict(what=T("找 room_a 的苹果、走近、抓起（用空着且更近的那只手臂）",
                         "find the apple in room_a, approach, grasp (with the free arm nearer to it)"),
                  check=T("三个工具都 ok、握住苹果、高出桌面 > 0.1 m", "three tools ok, apple held > 0.1 m above the table")),
        "C": dict(what=T("遥操作：前进 4 s、转 2.5 s、右腕到 (0.42, -0.15, 0.90)、合爪",
                         "teleop: drive 4 s, turn 2.5 s, right wrist to (0.42, -0.15, 0.90), close the jaw"),
                  check=T("走 > 0.8 m、|转角| > 60°、腕部误差 < 2 cm", "walked > 0.8 m, |turn| > 60°, wrist error < 2 cm")),
        "D": dict(what=T("头部深度相机建图（每个房间原地转 7 次），存 sim_house_xlerobot",
                         "map with the head depth camera (7 turns per room), save sim_house_xlerobot"),
                  check=T("build_map ok、没有失败的房间", "build_map ok, no failed room")),
        "E": dict(what=T("在 D 存的地图上定位，依次走 kitchen、room_b、room_a",
                         "localize on the map D saved, walking to kitchen, room_b, room_a"),
                  check=T("三个房间都到、SLAM 误差最大 < 15 cm", "all rooms reached, max SLAM error < 15 cm")),
        "F": dict(what=T("找苹果、香蕉、杯子并走近（远处、近处各测一次误差）",
                         "find the apple, banana and cup and approach (error measured far and near)"),
                  check=T("都找到并走近、近处机器人坐标误差 < 3 cm", "all found and approached, near error < 3 cm")),
        "G": dict(what=T("本地 Qwen3-VL-2B 规划取物：苹果 room A → room B",
                         "the local Qwen3-VL-2B plans the fetch: apple room A → room B"),
                  check=T("agent 成功、苹果在 table_b 上", "agent succeeds, apple on table_b")),
        "H": dict(what=T("同一个取物从 dashboard 启动（mock LLM）", "the same fetch started from the dashboard (mock LLM)"),
                   check=T("同 G，且 overview 有 view、camera、map", "as G, and the overview lists view, camera, map")),
        "I": dict(what=T("换机器人：G1（Dex1-1）来取物", "robot change: the G1 (Dex1-1) does the fetch"),
                  check=T("agent 成功、苹果在 table_b 上", "agent succeeds, apple on table_b")),
        "J": dict(what=T("household 场景：苹果从 room A 送到厨房桌", "household scene: the apple from room A to the kitchen table"),
                  check=T("agent 成功、苹果在 kitchen_table 上", "agent succeeds, apple on kitchen_table")),
        "K": dict(what=T("mock LLM 去 room B，再在 dashboard 换成 Qwen3-VL-2B 去厨房",
                         "mock LLM to room B, then Qwen3-VL-2B (switched in the dashboard) to the kitchen"),
                  check=T("两次都成功、都在对的房间", "both runs succeed, each in the right room")),
    }


def real_tasks() -> list[dict]:
    """The sanity session on the real XLeRobot (2026-10-26, record_real_task.py; wheel odometry unless noted)."""
    P = "PASS"
    return [
        dict(id="probe", name=T("probe 只读检查", "probe: read-only"), ok=P,
             got=T("17 个舵机 11.7–12.1 V、32–39 °C；关节与夹爪都能读",
                   "17 motors at 11.7–12.1 V and 32–39 °C; joints and grippers read")),
        dict(id="head", name=T("头部（只测俯仰）", "head (tilt only)"), ok=P,
             got=T("+5° 指令转了 +5.5°，回位后误差在 0.7° 以内", "+5.5° for a +5° command, back within 0.7°")),
        dict(id="A", name=T("A 原地转向", "A: turn on the spot"), ok=P,
             got=T("±30 / ±90° 指令：+28.4 / -28.8 / +88.1 / -89.1°，位置漂移 ≤ 2 mm",
                   "±30 / ±90° commands: +28.4 / -28.8 / +88.1 / -89.1°, position drift ≤ 2 mm")),
        dict(id="T", name=T("T 3 cm 平移", "T: 3 cm moves"), ok=P,
             got=T("每次 3.0 cm 指令走了 3.6 / 3.6 / 3.6 / 3.3 cm（多出的是停止延迟），横向 < 1 mm，终点离起点 0.4 cm",
                   "3.6 / 3.6 / 3.6 / 3.3 cm per 3.0 cm command (the extra is stop latency), cross-track < 1 mm, "
                   "ended 0.4 cm from the start")),
        dict(id="fence", name=T("fence 硬件围栏", "fence: geofence"), ok=P,
             got=T("围栏临时设为 3 cm：机器人端在 2.3–2.5 cm 拒绝平移，脚本的备用停止没触发；回到 0.2 cm，围栏恢复 5 cm",
                   "fence set to 3 cm: the robot side refused translation at 2.3–2.5 cm, the script's backup stop never "
                   "fired; back to 0.2 cm, fence restored to 5 cm")),
        dict(id="C", name=T("C 遥操作循环", "C: teleop loop"), ok=P,
             got=T("±40° 转向，净转角 +0.4°；右夹爪 0.97 → 0.50 → 0.97",
                   "±40° turn, net +0.4°; right gripper 0.97 → 0.50 → 0.97")),
        dict(id="arms", name=T("arms 每个关节 ±0.1 rad", "arms: each joint ±0.1 rad"), ok=P,
             got=T("最大跟踪误差 2.2°，回位后 ≤ 0.6°；夹爪半开 0.50、闭合 0.96–0.97",
                   "worst tracking 2.2°, ≤ 0.6° after returning; grippers 0.50 half open, 0.96–0.97 closed")),
        dict(id="F", name=T("F YOLO 苹果 + 对准", "F: YOLO apple + centring"), ok=P,
             got=T("方位角 +14.8 → +5.2 → +2.5°（相机闭环；只有方位，没有深度）",
                   "bearing +14.8 → +5.2 → +2.5° (closed loop on the camera; bearing only, no depth)")),
        dict(id="B", name=T("B 伸臂", "B: reach"), ok=T("PASS（自由空间）", "PASS (free space)"),
             got=T("右臂伸到 [0, -0.4, -0.5, 0.3, 0] rad，跟踪 2.1°，回位 0.2° 内；没抓：苹果够不着，没有深度定不了 3-D",
                   "right arm out to [0, -0.4, -0.5, 0.3, 0] rad, tracking 2.1°, back within 0.2°; no grasp: the apple "
                   "is out of reach and cannot be placed in 3-D")),
        dict(id="G", name=T("G Qwen3-VL-2B 找苹果", "G: Qwen3-VL-2B search"), ok="FAIL",
             got=T("计划通过校验并执行，但 locate_object 给不出苹果的 3-D 位置：相机只有 RGB",
                   "the plan validates and runs, but locate_object cannot place the apple in 3-D: the cameras are RGB only")),
        dict(id="H", name=T("H dashboard", "H: dashboard"), ok=P,
             got=T("指令从 dashboard 启动；mock LLM 回复；相机与地图图像都在",
                   "instruction started from the dashboard; the mock LLM replied; camera and map images served")),
        dict(id="I", name=T("I 换机器人", "I: robot change"), ok=P,
             got=T("同一套配置解析出 G1（仿真）与 XLeRobot；期待 G1 的客户端被拒绝",
                   "the same configs resolve the G1 (simulation) and the XLeRobot; a client expecting a G1 is refused")),
        dict(id="K", name=T("K 运行中换 LLM", "K: LLM switch at runtime"), ok=P,
             got=T("先 mock 回复，再 Qwen：“I cannot cook pasta with these skills.”",
                   "a mock reply, then Qwen: “I cannot cook pasta with these skills.”")),
        dict(id="DEK", name="D, E, J", ok=T("未运行", "NOT RUN"),
             got=T("需要深度或激光雷达，而且要走出 5 cm 围栏", "they need depth or a lidar, and walks beyond the 5 cm geofence")),
    ]


# =====================================================================================================================
# slides
# =====================================================================================================================
def task_intro(d: Deck, t: dict, vid: str | None = None, func=None, chain=None, result=None, color="green"):
    vid = vid or t["video"]
    s = d.slide(T(f"{t['id']}  {t['name']}：功能与调用链", f"{t['id']} {t['name']}: function and call chain"), t["sub"],
                T(f"任务 {t['id']}", f"Task {t['id']}"))
    func, chain, result = func or t["func"], chain or t["chain"], result or t["result"]
    text(s, 0.35, 1.08, 6.4, 0.32, T("功能", "Function"), 14, NAVY, bold=True)
    fh = est_h(func, 12.5, 6.4, 2)
    BULLET_WRAPS.extend(f"{t['id']}: {b}" for b in func if n_lines(b, 12.5, 6.4) > 1)
    bullets(s, 0.35, 1.4, 6.4, fh, func, 12.5, gap=2)
    y = 1.4 + fh + 0.42
    for title, c in chain:
        y = code_box(s, 0.35, y, 6.4, c, 10.5, title=T(f"调用链 · {title}", f"Call chain · {title}")) + 0.42
    bottom = video(d, s, vid, 6.95, 1.1, 6.05)
    caption(s, vid, 6.95, bottom + 0.03, 6.05)
    note_box(s, 6.95, bottom + 0.4, 6.05, T("结果（录制视频，仿真真值判定）", "Result (recorded video, judged by sim ground truth)"),
             result, color, 12)
    return s


def task_usage(d: Deck, t: dict, criteria: list[tuple[str, str, str]]):
    s = d.slide(T(f"{t['id']}  {t['name']}：用法与测试", f"{t['id']} {t['name']}: usage and tests"),
                T(f"录制脚本 {REC}；演示启动方式见“环境与运行”", f"Recorder {REC}; starting the demo: see “Setup and run”"),
                T(f"任务 {t['id']}", f"Task {t['id']}"))
    y = code_box(s, 0.35, 1.45, 12.6, t["usage"], 11, title=T("用法", "Usage")) + 0.45
    text(s, 0.35, y - 0.33, 8.6, 0.3, T("测试（路径相对 workstation/workstation、robot、common；数量 = collect-only）",
                                         "Tests (paths relative to workstation/workstation, robot, common; counts from "
                                         "collect-only)"), 11, GREY, bold=True)
    rows = [[T("测试", "Test"), T("覆盖内容", "Covers"), T("用例", "Cases")]]
    rows += [[ref_cell(p), what, count_label(p)] for p, what in t["tests"]]
    tbl(s, 0.35, y, 8.6, rows, T([4.2, 3.7, 0.7], [4.2, 3.55, 0.85]), 10.5, row_h=0.34)
    yy = y
    for title, body, color in criteria:
        yy = note_box(s, 9.2, yy, 3.75, title, body, color, 11) + 0.15
    return s


HEAD_TESTS = {  # head control: the tests per file (resolved against the collected tests)
    "g1link/tests/test_client_server.py": ["test_head_commands_reach_on_head_and_servers_without_a_head_refuse"],
    "robot_server/tests/test_generic_server.py": [
        "test_head_goals_are_clipped_and_refused_without_a_head_or_when_estopped"],
    "robot_server/tests/test_xlerobot_driver.py": ["test_head_goal_becomes_capped_rates_only_while_moving",
                                                   "test_head_moves_over_the_host_and_stops_at_its_travel",
                                                   "test_head_reading_unwraps_and_skips_failed_reads",
                                                   "test_head_signs_flip_a_servo_that_turns_against_the_model",
                                                   "test_head_stops_when_it_stalls_moves_away_or_holds"],
    "sim/tests/test_xlerobot_sim.py": ["test_head_pans_left_and_tilts_down_at_the_drivers_rate"],
    "teleop/tests/test_joint_ui.py": ["test_head_steps_like_a_joint_and_homes",
                                      "test_model_lists_both_arms_and_the_head"],
}


def verdict_color(gt, col: int) -> None:
    """PASS green, FAIL red, anything else grey, bold, in column `col` of a table."""
    for i in range(1, len(gt.rows)):
        for p in gt.cell(i, col).text_frame.paragraphs:
            for r in p.runs:
                c = "15803D" if r.text.startswith("PASS") else "B91C1C" if r.text.startswith("FAIL") else "64748B"
                r.font.color.rgb, r.font.bold = rgb(c), True


def xle_section(d: Deck, task_list: list[dict]) -> None:
    """The XLeRobot: robot and simulator, results and videos, the real robot, joint teleop, head control, deployment."""
    names = {t["id"]: t["name"] for t in task_list}
    xt, sec = xle_tasks(), "XLeRobot"
    n_ok = sum(BATCH[("xlerobot", t)][0] for t in XLE_TASKS)
    d.divider(T("XLeRobot：仿真与真机", "XLeRobot: simulation and the real robot"),
              T("第二个机器人：MuJoCo 全物理里的 12 个任务、真机安全测试、关节遥操作网页、头部控制、部署",
                "the second robot: the 12 tasks in MuJoCo physics, sanity tests on the real robot, the joint teleop "
                "page, head control, deployment"))

    # ---------------------------------------------------------------- robot + simulator
    s = d.slide(T("XLeRobot：机器人与仿真", "XLeRobot: the robot and its simulator"),
                T("两条 SO-101 手臂 + 三全向轮底盘 + 云台头部；开源硬件，Apache-2.0（XLeRobot，Vector-Wangel）",
                  "two SO-101 arms on a three-omni-wheel base, a pan / tilt head; open hardware, Apache-2.0 "
                  "(XLeRobot by Vector-Wangel)"), sec)
    tbl(s, 0.35, 1.25, 7.45, T([
        ["", "G1（g1_dex1）", "XLeRobot（xlerobot）"],
        ["底盘", "双足，RL 步态策略，≤ 0.8 m/s", "LeKiwi 式三全向轮，≤ 0.25 m/s，能侧移"],
        ["手臂", "2 × 7 关节 + Dex1-1 夹爪", "2 × SO-101：5 关节 + 夹爪，单臂够 0.36 m"],
        ["头部", "固定的头部相机", "云台：pan ±90°，tilt -44° … +83°"],
        ["相机", "头部 RGB-D", "头部 RGB-D（我们的真机只有 RGB）+ 两个腕部相机"],
        ["SLAM", "MID-360 激光雷达", "没有激光雷达：头部深度图当 2-D 扫描"],
        ["电机", "29 个关节（unitree_sdk2）", "17 个 Feetech STS3215，两条总线"],
        ["计算", "PC2（Jetson）", "Jetson Orin Nano"],
        ["仿真 / core 实验", "mujoco_g1 / mujoco", "mujoco_xlerobot / mujoco_xlerobot"],
        ["SLAM 实验 / 地图", "lidar / sim_house", "depth_xlerobot / sim_house_xlerobot"],
    ], [
        ["", "G1 (g1_dex1)", "XLeRobot (xlerobot)"],
        ["Base", "legs, RL gait policy, ≤ 0.8 m/s", "LeKiwi-style three omni wheels, ≤ 0.25 m/s, moves sideways"],
        ["Arms", "2 × 7 joints + Dex1-1 grippers", "2 × SO-101: 5 joints + a jaw, 0.36 m reach each"],
        ["Head", "fixed head camera", "pan / tilt neck: pan ±90°, tilt -44° … +83°"],
        ["Cameras", "head RGB-D", "head RGB-D (RGB only on our real robot) + two wrist cameras"],
        ["SLAM", "MID-360 lidar", "no lidar: the head depth image as a 2-D scan"],
        ["Motors", "29 joints (unitree_sdk2)", "17 Feetech STS3215 on two buses"],
        ["Compute", "PC2 (Jetson)", "Jetson Orin Nano"],
        ["Sim / core exp", "mujoco_g1 / mujoco", "mujoco_xlerobot / mujoco_xlerobot"],
        ["SLAM exp / map", "lidar / sim_house", "depth_xlerobot / sim_house_xlerobot"],
    ]), [1.45, 2.45, 3.55], 10.5, row_h=0.4)
    y = table_bottom(s) + 0.2
    bullets(s, 0.35, y, 7.45, 6.95 - y, T([
        "MJCF：上游 Vector-Wangel/XLeRobot（固定 commit），`robot_description/xlerobot_mjcf.py` 在加载时改造",
        "改造：轮速驱动平面底盘（推车被挡 = 里程计打滑）、SO-101 夹爪物理抓取、头部云台 + RealSense 大小的相机",
    ], [
        "MJCF: upstream Vector-Wangel/XLeRobot (pinned commit), adapted at load time by `robot_description/xlerobot_mjcf.py`",
        "Adapted: wheel speeds drive the planar base (a blocked cart = odometry slip), physical SO-101 jaw grasps, a "
        "pan / tilt head with a RealSense-sized camera",
    ]), 11, gap=3)
    pic = still("xlerobot_sim_robot", "xlerobot_H", "640:440:0:36", round(0.62 * VIDEO_LEN["xlerobot_H"], 1))
    b = picture(s, pic, 8.05, 1.25, 4.9)
    text(s, 8.05, b + 0.03, 4.9, 0.28, T("仿真里的 XLeRobot（H 录像）", "The XLeRobot in the simulator (video H)"), 10.5,
         GREY, align=PP_ALIGN.CENTER)
    bullets(s, 8.05, b + 0.45, 4.9, 6.95 - b - 0.45, T([
        "真机：Jetson Orin Nano，JetPack 7 / Ubuntu 24.04 / Python 3.12，lerobot 0.6.0",
        "硬件：`robotics.growbotics.ai/projects/hardware/xlerobot`",
        "skill：`skills/run-xlerobot-sim-demo/SKILL.md`",
    ], [
        "Real robot: Jetson Orin Nano, JetPack 7 / Ubuntu 24.04 / Python 3.12, lerobot 0.6.0",
        "Hardware: `robotics.growbotics.ai/projects/hardware/xlerobot`",
        "Skill: `skills/run-xlerobot-sim-demo/SKILL.md`",
    ]), 11, gap=3)

    # ---------------------------------------------------------------- running it, the modules
    s = d.slide(T("XLeRobot 仿真：运行与各模块", "XLeRobot simulation: running it and the modules"),
                T("与 G1 同一套代码，只换配置：sim 实验 mujoco_xlerobot + core 实验 mujoco_xlerobot",
                  "the G1's code with other configs: sim exp mujoco_xlerobot + core exp mujoco_xlerobot"), sec)
    c = T(f"""
.venv/bin/python -m workstation.sim.fetch_assets     # «一次：XLeRobot MJCF + 网格（Apache-2.0，固定 commit）‖once: the XLeRobot MJCF + meshes (Apache-2.0, pinned commit)»
{RUN} --robot xlerobot TASK     # TASK = A B C D E F G H I J K
#   -> data_out/videos/xlerobot_<T>.mp4«；判定用仿真真值；先 D 后 E（同一个 RH_DATA_ROOT）‖, judged by sim ground truth; D before E (same RH_DATA_ROOT)»
{XLE_DEMO}
#   «演示：后台起 sim_server --exp mujoco_xlerobot，再起工作站栈 + dashboard http://127.0.0.1:8101/overview‖demo: sim_server --exp mujoco_xlerobot in the background, then the stack + dashboard http://127.0.0.1:8101/overview»
.venv/bin/python -m pytest -q workstation/workstation/sim/tests/test_xlerobot_sim.py
""")
    y = code_box(s, 0.35, 1.45, 12.6, c, 10.5, title=T("运行（完整步骤：skills/run-xlerobot-sim-demo/SKILL.md）",
                                                      "Run (step by step: skills/run-xlerobot-sim-demo/SKILL.md)")) + 0.3
    tbl(s, 0.35, y, 12.6, T([
        ["模块", "XLeRobot 实验", "与 G1 的不同"],
        ["仿真", "mujoco_xlerobot", "上游 MJCF 加载时改造：轮速驱动底盘、SO-101 位置伺服 + 重力补偿、夹爪物理抓取 YCB 物体；"
         "头部 RGB-D，没有激光雷达；轮式里程计带漂移与打滑"],
        ["SLAM", "depth_xlerobot", "头部深度图当 2-D 扫描：约 56° 扇区、最远 4 m、1.1 m 高、下俯 26°；建图时每个房间原地转 7 次"],
        ["导航", "sim_xlerobot", "A* + 纯追踪；膨胀 0.26 m（0.40 m 的推车），最后 0.5 m 全向侧移到位"],
        ["操作", "sim_xlerobot", "两条 SO-101 的 MuJoCo IK、夹爪物理抓取；空着且更近的手臂去抓，物体在顶层上方搬运"],
        ["感知 / harness", "sim / sim_xlerobot", "YOLO11 + 渲染的深度（同 G1）；同一个 agent 与技能，默认 mock LLM"],
    ], [
        ["Module", "XLeRobot exp", "What differs from the G1"],
        ["Sim", "mujoco_xlerobot", "upstream MJCF adapted at load time: the wheels drive the base, position-servoed "
         "SO-101 arms with gravity compensation, physical jaw grasps of YCB objects; head RGB-D, no lidar; wheel "
         "odometry with drift and slip"],
        ["SLAM", "depth_xlerobot", "the head depth image as a 2-D scan: a ~56° wedge out to 4 m, 1.1 m up, pitched "
         "26° down; mapping turns 7 times on the spot in each room"],
        ["Navigation", "sim_xlerobot", "A* + pure pursuit; 0.26 m inflation (the 0.40 m cart), the last 0.5 m "
         "side-stepping holonomically"],
        ["Manipulation", "sim_xlerobot", "MuJoCo IK for both SO-101 arms, physical jaw grasps; the free arm nearer "
         "the object grasps, carrying above the top shelf"],
        ["Perception / harness", "sim / sim_xlerobot", "YOLO11 + rendered depth (as the G1); the same agent and "
         "skills, mock LLM by default"],
    ]), T([1.55, 1.75, 9.3], [1.95, 1.75, 8.9]), 10.5, row_h=0.42)
    for ref in ("core/tests/test_embodiments_mock.py::test_xlerobot_drives_to_a_table_and_picks",
                "harness/tests/test_integration_embodiments.py::test_xlerobot_puts_a_toy_in_the_basket"):
        resolve(ref)
    sim_tests = count_label("sim/tests/test_xlerobot_sim.py")
    text(s, 0.35, table_bottom(s) + 0.25, 12.6, 0.8, T(
        f"测试：sim/tests/test_xlerobot_sim.py {sim_tests} 个（MJCF 改造、全向轮运动学与 LeRobot 一致、轮子推动底盘且里程计漂移、"
        "夹爪抓住苹果、高台面放置、头部深度扫描、头部速率）；test_embodiments_mock.py::test_xlerobot_drives_to_a_table_and_picks、"
        "test_integration_embodiments.py::test_xlerobot_puts_a_toy_in_the_basket",
        f"Tests: sim/tests/test_xlerobot_sim.py, {sim_tests} cases (adapted MJCF, omni kinematics match LeRobot, the "
        "wheels move the base and odometry drifts, the jaw holds the apple, high-top placing, head depth scan, head "
        "rate); test_embodiments_mock.py::test_xlerobot_drives_to_a_table_and_picks, "
        "test_integration_embodiments.py::test_xlerobot_puts_a_toy_in_the_basket"), 10.5, GREY, italic=True)

    # ---------------------------------------------------------------- results
    failed = [t for t in XLE_TASKS if not BATCH[("xlerobot", t)][0]]
    s = d.slide(T("XLeRobot 仿真：结果", "XLeRobot simulation: results"),
                T(f"11 个录像（H、I 合一）：{n_ok} 个 PASS" + (f"，{'、'.join(failed)} FAIL" if failed else "") +
                  f"；读自最终批次日志的 RESULT 行（{XLE_LOG}），E 取 D + E 复跑",
                  f"11 recordings (H and I in one): {n_ok} PASS" + (f", {' '.join(failed)} FAIL" if failed else "") +
                  f"; from the RESULT lines of {XLE_LOG}, E from the D + E re-run"), sec)
    rows = [T(["任务", "判定（仿真真值）", "实测", "结果"], ["Task", "Pass check (sim ground truth)", "Measured", "Result"])]
    rows += [[f"{t} {names[t]}", xt[t]["check"], measured("xlerobot", t), verdict("xlerobot", t)] for t in XLE_TASKS]
    gt = tbl(s, 0.35, 1.2, 12.6, rows, T([1.7, 3.55, 6.45, 0.9], [2.0, 3.65, 6.05, 0.9]), 10.5, row_h=0.36)
    verdict_color(gt, 3)
    y = table_bottom(s) + 0.3
    if "E" in failed:
        note_box(s, 0.35, y, 6.2, T("E 没过：定位精度余量很小", "E failed: little margin in localization"), T(
            "头部深度只有约 56° 的扇区、没有回环：相机还没看过的地方误差会变大；之前一次运行通过（skill 表：最大 13.3 cm）",
            "the head depth is a ~56° wedge with no loop closure: the error grows where the camera has not looked "
            "yet; an earlier run passed (the skill's table: max 13.3 cm)"), "red", 12)
    elif ("xlerobot", "E") in RERUNS:
        bm, bx = re.search(r"SLAM error mean ([\d.]+) cm max ([\d.]+) cm", BATCH_E[1]).groups()
        note_box(s, 0.35, y, 6.2, T("E 依赖地图：3 张图里 2 张通过", "E depends on the map: passes on 2 of 3"), T(
            f"批次里 D 存的地图：均值 {bm} cm、最大 {bx} cm，FAIL；D + E 复跑通过（录像就是这次）。"
            "头部深度只有约 56° 的扇区、没有回环：D 自己漂移时 E 就过不了",
            f"on the map D saved in the batch: mean {bm} cm, max {bx} cm, FAIL; the D + E re-run passed (the video). "
            "The head depth is a ~56° wedge with no loop closure: when D's own map drifts, E fails"), "orange", 12)
    g1 = [t for t in ("B", "I", "J") if ("g1", t) in BATCH]
    if g1:
        ok = all(BATCH[("g1", t)][0] for t in g1)
        (h,), (i_n, i_s), (j_n, j_s) = (find("g1", "B", r"apple ([\d.-]+) m above"),
                                    *(find("g1", t, r"\((\d+) attempt\(s\), (\d+)s\)") for t in ("I", "J")))
        each = {"B": T(f"B 握住苹果、高出 table_a {h} m", f"B apple held {h} m above table_a"),
                "I": T(f"I g1_inspire 取物 {i_n} 次、{i_s} s", f"I g1_inspire fetch: {attempts(i_n)}, {i_s} s"),
                "J": T(f"J household 取物 {j_n} 次、{j_s} s", f"J household fetch: {attempts(j_n)}, {j_s} s")}
        note_box(s, 6.75, y, 6.2, T("XLeRobot 改动之后 G1 复测：", "The G1 re-checked after the XLeRobot changes: ") +
                 " ".join(f"{t} {verdict('g1', t)}" for t in g1), T("；", "; ").join(each[t] for t in g1),
                 "green" if ok else "red", 12)

    # ---------------------------------------------------------------- simulation videos
    for group in (("A", "B"), ("C", "D"), ("E",), ("F", "G"), ("H", "I"), ("J", "K")):
        s = d.slide(T("XLeRobot 仿真：" + "、".join(f"{t} {names[t]}" for t in group),
                      "XLeRobot sim: " + ", ".join(f"{t} {names[t]}" for t in group)),
                    T(f"{RUN} --robot xlerobot <T>；按仿真真值判定", f"{RUN} --robot xlerobot <T>; judged by sim "
                      "ground truth"), sec)
        if len(group) == 1:  # one video, with room to explain it
            t = group[0]
            v = f"xlerobot_{t}"
            bottom = video(d, s, v, 0.35, 1.1, 7.75)
            caption(s, v, 0.35, bottom + 0.03, 7.75)
            text(s, 8.4, 1.08, 4.55, 0.6, f"{t}  {xt[t]['what']}", 11.5, NAVY, bold=True)
            ok = BATCH[("xlerobot", t)][0]
            yy = note_box(s, 8.4, 1.8, 4.55, f"{verdict('xlerobot', t)} · {xt[t]['check']}", measured("xlerobot", t),
                          "green" if ok else "red", 11.5) + 0.2
            yy = note_box(s, 8.4, yy, 4.55, T("为什么误差会大", "Why the error grows"), T(
                "头部深度只有约 56° 的扇区、最远 4 m，没有回环：机器人朝向还没建过图的地方时只能靠轮式里程计，误差累积；"
                "单面墙的视野会沿墙滑动",
                "the head depth is a ~56° wedge out to 4 m with no loop closure: facing what the map has not seen, "
                "the pose rides on wheel odometry and the error builds up; a one-wall view slides along the wall"),
                "orange", 11.5) + 0.2
            yy = note_box(s, 8.4, yy, 4.55, T("余量与调参", "Margin and tuning"), T(
                "3 张地图里 2 张通过；批次那张图上均值 {} cm、最大 {} cm，没过 15 cm 的限值\n"
                "调参：slam/configs/experiments/depth_xlerobot.yaml（prior_xy_m、prior_yaw_rad）",
                "passes on 2 of the 3 maps tried; on the batch's map mean {} cm, max {} cm, over the 15 cm limit\n"
                "tuning: slam/configs/experiments/depth_xlerobot.yaml (prior_xy_m, prior_yaw_rad)").format(
                *re.search(r"SLAM error mean ([\d.]+) cm max ([\d.]+) cm", BATCH_E[1]).groups()), "grey", 11.5) + 0.2
            note_box(s, 8.4, yy, 4.55, T("地图", "The map"), T(
                "sim_house_xlerobot：E 之前刚由 D 复跑存下；定位模式不写地图",
                "sim_house_xlerobot, saved by the D re-run just before E; localization never writes it"), "teal", 11.5)
            continue
        for k, t in enumerate(group):
            x, v = 0.35 + k * 6.6, f"xlerobot_{t}"
            text(s, x, 1.05, 6.0, 0.55, f"{t}  {xt[t]['what']}", 11, NAVY, bold=True)
            bottom = video(d, s, v, x, 1.62, 6.0)
            caption(s, v, x, bottom + 0.03, 6.0)
            ok = BATCH[("xlerobot", t)][0]
            note_box(s, x, bottom + 0.4, 6.0, f"{verdict('xlerobot', t)} · {xt[t]['check']}", measured("xlerobot", t),
                     "green" if ok else "red", 11)

    # ---------------------------------------------------------------- real robot: architecture and safety
    s = d.slide(T("XLeRobot 真机：架构与安全", "The real XLeRobot: architecture and safety"),
                T("robot_server 跑在机器人的 Jetson 上，紧挨机主的 ZMQ host；只有 g1link 走 Wi-Fi",
                  "robot_server runs on the robot's Jetson next to the owner's ZMQ host; only g1link crosses the "
                  "Wi-Fi"), sec)
    box(s, 0.35, 1.2, 6.9, 0.95, T("工作站（Mac）", "Workstation (Mac)") + "\n" +
        T("栈（core 实验 real_xlerobot）· dashboard · record_real_task.py\n关节遥操作页 http://127.0.0.1:8097",
          "stack (core exp real_xlerobot) · dashboard · record_real_task.py\njoint teleop page http://127.0.0.1:8097"),
        "green", 12)
    arrow(s, 1.9, 2.15, 1.9, 2.8, TEAL, 2.0, both=True)
    text(s, 2.05, 2.3, 3.2, 0.3, "g1link · Wi-Fi · 192.168.1.71:7400", 10, GREY, italic=True)
    arrow(s, 6.1, 2.8, 6.1, 2.15, GREY, 1.75, dash=True)
    text(s, 4.3, 2.3, 1.7, 0.3, T("腕部相机 MJPEG", "wrist MJPEG"), 10, GREY, italic=True, align=PP_ALIGN.RIGHT)
    box(s, 0.35, 2.8, 6.9, 1.2, T("机器人的 Jetson Orin Nano：robot_server --exp xlerobot", "The robot's Jetson Orin "
                                  "Nano: robot_server --exp xlerobot") + "\n" +
        T("driver xlerobot：围栏 5 cm · 0.05 m/s · 30°/s · 0.3 s 无指令清零 · 急停\n相机服务 :8098（head、left_wrist、"
          "right_wrist）", "driver xlerobot: 5 cm geofence · 0.05 m/s · 30°/s · twist zeroed after 0.3 s · e-stop\n"
          "camera server :8098 (head, left_wrist, right_wrist)"), "teal", 12)
    arrow(s, 1.9, 4.0, 1.9, 4.6, TEAL, 2.0, both=True)
    text(s, 2.05, 4.15, 4.5, 0.3, T("ZMQ localhost · 5555 指令 / 5556 观测", "ZMQ localhost · 5555 commands / 5556 "
                                    "observations"), 10, GREY, italic=True)
    box(s, 0.35, 4.6, 6.9, 0.85, T("机主的 host：xlerobot_remote.host（不改动）", "The owner's host: "
                                   "xlerobot_remote.host (unmodified)") + "\n" +
        T("lerobot 0.6.0（~/xlerobot-venv）· 独占两条舵机总线和三个相机 · 0.5 s 看门狗",
          "lerobot 0.6.0 (~/xlerobot-venv) · owns both servo buses and the 3 cameras · 0.5 s watchdog"), "orange", 12)
    arrow(s, 1.9, 5.45, 1.9, 5.95, GREY, 1.75)
    arrow(s, 5.5, 5.45, 5.5, 5.95, GREY, 1.75)
    box(s, 0.35, 5.95, 3.35, 0.85, T("两条 Feetech 总线：17 × STS3215", "2 Feetech buses: 17 × STS3215") + "\n" +
        T("左臂 + 头部 / 右臂 + 三个轮子", "left arm + head / right arm + 3 wheels"), "grey", 11)
    box(s, 3.9, 5.95, 3.35, 0.85, T("3 个 USB 相机", "3 USB cameras") + "\nhead · left_wrist · right_wrist", "grey", 11)
    gt = tbl(s, 7.55, 1.2, 5.4, T([
        ["机器人端安全", "做法"],
        ["围栏", "起点周围 5 cm（轮式里程计，提前 0.5 s 预判）；旋转总是允许"],
        ["限速", "0.05 m/s、30°/s"],
        ["指令超时", "最后一次 walk 指令后 0.3 s 速度清零"],
        ["host 看门狗", "0.5 s 没有指令：停底盘、保持手臂"],
        ["急停", "dashboard、遥操作页的 E-STOP"],
    ], [
        ["Robot-side safety", "How"],
        ["Geofence", "5 cm around the start pose (wheel odometry, 0.5 s look-ahead); rotation always allowed"],
        ["Speed caps", "0.05 m/s, 30°/s"],
        ["Twist timeout", "zeroed 0.3 s after the last walk command"],
        ["Host watchdog", "0.5 s without commands: base stops, arms hold"],
        ["E-stop", "E-STOP in the dashboard and the teleop page"],
    ]), [1.45, 3.95], 10.5, row_h=0.36)
    yy = note_box(s, 7.55, table_bottom(s) + 0.3, 5.4, T("为什么 robot_server 要在 Jetson 上",
                                                         "Why robot_server runs on the Jetson"), T(
        "经 Wi-Fi 时 host 的三路相机流挤占了指令：往返均值 122 ms、最大 408 ms、间隔最长 2.7 s，第一次 +30° 转向冲到 "
        "+46.6°；在 Jetson 上起停延迟约 0.2–0.25 s",
        "over the Wi-Fi the host's three camera streams starved the commands: round trip avg 122 ms, max 408 ms, gaps "
        "up to 2.7 s, and the first +30° turn overshot to +46.6°; on the Jetson start / stop takes about 0.2–0.25 s"),
        "orange", 12) + 0.2
    note_box(s, 7.55, yy, 5.4, T("只动自己的文件", "Only our own files"), T(
        "我们的文件只在 ~/robotharness/{src,.venv,scripts,logs}；~/xlerobot、~/xlerobot-venv、标定、udev、系统都不改；"
        "不用 sudo",
        "ours live only in ~/robotharness/{src,.venv,scripts,logs}; ~/xlerobot, ~/xlerobot-venv, calibration, udev "
        "and the system are never modified; no sudo"), "grey", 12)

    # ---------------------------------------------------------------- real robot: results
    s = d.slide(T("XLeRobot 真机：结果（2026-10-26）", "The real XLeRobot: results (2026-10-26)"),
                T("yuanyuan@192.168.1.71；record_real_task.py；除注明外用轮式里程计；围栏 5 cm（fence 测试临时 3 cm）",
                  "yuanyuan@192.168.1.71; record_real_task.py; wheel odometry unless noted; geofence 5 cm (3 cm for "
                  "the fence test)"), sec)
    rows = [T(["任务", "实测", "结果"], ["Task", "Measured", "Result"])]
    rows += [[r["name"], r["got"], r["ok"]] for r in real_tasks()]
    gt = tbl(s, 0.35, 1.2, 12.6, rows, T([2.4, 8.75, 1.45], [2.55, 8.6, 1.45]), 10.5, row_h=0.33)
    verdict_color(gt, 2)
    text(s, 0.35, table_bottom(s) + 0.15, 12.6, 0.5, T(
        "harness 修复：计划目标里的 “here” / “this room” = 机器人当前所在的房间（test_validator.py；harness 210 个测试通过）。"
        f"测试：test_xlerobot_driver.py {count_label('robot_server/tests/test_xlerobot_driver.py')} 个、"
        f"test_xlerobot_cameras.py {count_label('robot_server/tests/test_xlerobot_cameras.py')} 个",
        "harness fix: “here” / “this room” in a plan goal = the room the robot is in (test_validator.py; 210 harness "
        f"tests pass). Tests: test_xlerobot_driver.py {count_label('robot_server/tests/test_xlerobot_driver.py')}, "
        f"test_xlerobot_cameras.py {count_label('robot_server/tests/test_xlerobot_cameras.py')}"), 10.5, GREY,
         italic=True)

    # ---------------------------------------------------------------- real robot: videos
    s = d.slide(T("XLeRobot 真机录像", "The real XLeRobot: recordings"),
                T("每个录像只截右半边：头部相机 + 状态（左半边没有仿真视角、地图为空）；点击播放",
                  "the right half of each recording: head camera + status (no sim view and an empty map on the left); "
                  "click to play"), sec)
    ok_of = {r["id"]: r["ok"] for r in real_tasks()}
    real_names = {r["id"]: r["name"] for r in real_tasks()}
    for i, t in enumerate(REAL_VIDEOS):
        x, y = 0.35 + (i % 6) * 2.12, 1.12 + (i // 6) * 2.95
        v = f"xlerobot_real_{t}"
        bottom = video(d, s, v, x, y, 2.0)
        text(s, x, bottom + 0.02, 2.0, 0.26, real_names[t], 9.5, NAVY, bold=True, align=PP_ALIGN.CENTER)
        ok = ok_of[t]
        text(s, x, bottom + 0.27, 2.0, 0.26, f"{ok} · {VIDEO_LEN[v]:.0f} s", 9.5,
             rgb("15803D") if ok.startswith("PASS") else rgb("B91C1C"), bold=True, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------------- joint teleop page
    s = d.slide(T("关节遥操作网页 ①：功能", "Joint teleop page 1: what it does"),
                T("workstation/workstation/teleop/joint_ui.py + static/joints.html：任意机器人模型，经 g1link",
                  "workstation/workstation/teleop/joint_ui.py + static/joints.html: any robot model, over g1link"), sec)
    b = picture(s, VIDEOS / "frames" / "joint_ui_real_head.png", 0.35, 1.15, 7.5)
    text(s, 0.35, b + 0.03, 7.5, 0.28, T("真机 XLeRobot：三路相机（头部经 g1link，左右腕来自相机服务 :8098）+ 头部卡片",
                                         "The real XLeRobot: 3 cameras (head via g1link, wrists via the camera server "
                                         ":8098), head card"), 10.5, GREY, align=PP_ALIGN.CENTER)
    items = T([
        "**相机**：每个相机；XLeRobot 的头部走 g1link，左右腕是机器人相机服务的 MJPEG",
        "**底盘**：按住方向键或 W/A/S/D/Q/E；每 100 ms 重发，服务端 0.3 s deadman",
        "**手臂**：每个关节一个滑条、−/+ 按住、1–9 选关节 + ↑/↓ 或 I/K；Tab 切换手臂 / 头部",
        "**夹爪**：按钮、滑条、G 合 / H 开",
        "**头部**：pan / tilt 滑条、−/+、J/L 左右看、U/O 上下看、Home",
        "**停止**：STOP（空格）、E-STOP（X）",
    ], [
        "**Cameras**: every camera; on the XLeRobot the head over g1link, both wrists as MJPEG from the robot's "
        "camera server",
        "**Base**: hold a pad button or W/A/S/D/Q/E; repeated every 100 ms, server deadman 0.3 s",
        "**Arms**: a slider per joint, −/+ hold buttons, 1–9 pick a joint + ↑/↓ or I/K; Tab switches arm / head",
        "**Grippers**: buttons, a slider, G close / H open",
        "**Head**: pan / tilt sliders, −/+, J/L look left / right, U/O look up / down, Home",
        "**Stop**: STOP (Space), E-STOP (X)",
    ])
    fh = est_h(items, 12, 4.8, 6)
    bullets(s, 8.15, 1.15, 4.8, fh, items, 12, gap=6)
    api = """
GET  /api/model   /api/state   /video.mjpg
POST /api/engage {on}
POST /api/joint {arm, joint, delta | target}
POST /api/home {arm}   /api/gripper {arm, value}
POST /api/base {vx, vy, wz_deg}
POST /api/stop   /api/estop
"""
    code_box(s, 8.15, min(1.15 + fh + 0.5, 6.95 - code_h(api)), 4.8, api, 10,
             title=T("HTTP API（arm = left | right | head）", "HTTP API (arm = left | right | head)"))

    s = d.slide(T("关节遥操作网页 ②：安全与运行", "Joint teleop page 2: safety and running it"),
                T("页面的上限在 robot_server 自己的上限之下；已在真机 XLeRobot 和 MuJoCo 里的 G1 上验证",
                  "the page's caps sit under robot_server's own; verified on the real XLeRobot and on the G1 in "
                  "MuJoCo"), sec)
    c = T("""
.venv/bin/python -m workstation.teleop.joint_ui     # «真机 XLeRobot（core exp real_xlerobot，192.168.1.71:7400）‖the real XLeRobot (core exp real_xlerobot, 192.168.1.71:7400)» -> :8097
.venv/bin/python -m workstation.teleop.joint_ui --core-exp real --max-v 0.3 --port 8099     # «真机 G1‖the real G1»
python -m workstation.sim.sim_server --exp mujoco_g1 --port 7500     # «G1 仿真：先起仿真，再起页面‖the G1 in the simulator: the sim, then the page»
.venv/bin/python -m workstation.teleop.joint_ui --core-exp mujoco --max-v 0.3 --port 8099 network.base_port=7500 network.robot_host=127.0.0.1
python -m workstation.sim.sim_server --exp mujoco_xlerobot --port 7300     # «XLeRobot 仿真‖the XLeRobot in the simulator»
.venv/bin/python -m workstation.teleop.joint_ui --core-exp mujoco_xlerobot network.base_port=7300 network.robot_host=127.0.0.1
""")
    y = code_box(s, 0.35, 1.45, 12.6, c, 10, title=T("运行（页面在 http://127.0.0.1:<port>）",
                                                    "Run (the page is at http://127.0.0.1:<port>)")) + 0.25
    yy = note_box(s, 0.35, y, 6.2, T("安全", "Safety"), T(
        "不点 “Enable motion” 什么都不动（请求返回 409）\n关节目标离测量值最多 0.2 rad，离限位留 0.05 rad\n"
        "页面底盘上限：XLeRobot 0.05 m/s、30°/s，G1 0.3 m/s；robot_server 的上限在下面\n"
        "任意位置抬起指针、窗口失焦、标签页隐藏：所有按住的按钮都松开",
        "nothing moves until “Enable motion” (409 otherwise)\njoint goals at most 0.2 rad from the measured value, "
        "0.05 rad inside the limits\npage base caps: XLeRobot 0.05 m/s and 30°/s, G1 0.3 m/s; robot_server's own "
        "caps underneath\npointer-up anywhere, window blur or a hidden tab releases every held button"),
        "orange", 12) + 0.2
    note_box(s, 0.35, yy, 6.2, T("已验证", "Verified"), T(
        "真机 XLeRobot：三路相机推流，头部能动\nMuJoCo 里的 G1：右肘 55.7° → 64.2°，Dex1 夹爪合上，按住 2 s（0.3 m/s）走了 0.76 m",
        "the real XLeRobot: 3 cameras streaming, the head moved\nthe G1 in MuJoCo: right elbow 55.7° → 64.2°, Dex1 "
        "gripper closed, walked 0.76 m in a 2 s hold at 0.3 m/s"), "green", 12)
    for k, (img, cap) in enumerate((("joint_ui_g1.png", T("MuJoCo 里的 G1", "The G1 in MuJoCo")),
                                    ("joint_ui_xle_head_sim.png", T("仿真 XLeRobot，头向左转", "Simulated XLeRobot, "
                                                                    "head turned left")))):
        x = 6.8 + k * 3.1
        b = picture(s, VIDEOS / "frames" / img, x, y, 3.0)
        text(s, x, b + 0.02, 3.0, 0.26, cap, 10, GREY, align=PP_ALIGN.CENTER)
    tbl(s, 6.8, b + 0.4, 6.1, [[T("测试", "Test"), T("覆盖内容", "Covers"), T("用例", "Cases")],
                               [ref_cell("teleop/tests/test_joint_ui.py"),
                                T("先 Enable 才动、关节步长与限位、底盘只在按住时动且有上限、头部、夹爪 / 急停、其他相机",
                                  "nothing before Enable, step and limit caps, base only while held, head, gripper / "
                                  "e-stop, other cameras"), count_label("teleop/tests/test_joint_ui.py")]],
        [2.6, 2.9, 0.6], 10, row_h=0.32)

    # ---------------------------------------------------------------- head control
    s = d.slide(T("XLeRobot 头部控制（协议不变）", "XLeRobot head control (no wire change)"),
                T("ArmCmd(arm=\"head\", q=[pan, tilt])，PROTOCOL_VERSION 仍是 1；驱动只发速率，由 host 积分成舵机目标",
                  "ArmCmd(arm=\"head\", q=[pan, tilt]), PROTOCOL_VERSION stays 1; the driver sends rates, the host "
                  "turns them into servo goals"), sec)
    c = T("""
«页面‖page» POST /api/joint {arm: head, joint, delta | target}
└ JointTeleop.move_joint -> G1LinkClient.send_head(q)
     = ArmCmd(arm="head", q=[pan, tilt])            # PROTOCOL_VERSION 1
└ G1LinkServerBase: cmd.arm.arm == "head" -> on_head(q)
└ GenericRobotServer.on_head
     «急停 / 没有头部关节 -> 拒绝；裁剪到关节限位‖e-stopped / no head joints -> refused; clipped to limits»
└ XLeRobotDriver.write_head: «目标限在连接姿态 ±30° 内‖goal within ±30° of the connect pose»
     «每个 30 Hz 周期‖every 30 Hz cycle»: head_<axis>.vel = 2 × «误差‖error», ≤ 15 °/s
└ «机主 host：速率积分成舵机目标，限在它启动位置 ±45°‖owner's host: rates -> servo goals within ±45° of its start»
     «（编码器 0..4095）：靠近编码器回绕的 pan 舵机不会越界‖(encoder 0..4095): the pan servo near its encoder wrap never crosses it»
«仿真‖sim»: SimServer.on_head -> MujocoPhysicsRobot.apply_head (0.26 rad/s)
""")
    y = code_box(s, 0.35, 1.45, 6.75, c, 10, title=T("调用链", "Call chain"))
    yy = note_box(s, 7.35, 1.2, 5.6, T("什么时候停", "When it stops"), T(
        "到目标（1° 死区）；1 s 没进展（行程到头）；离目标反而远了 5° 以上（方向反了）；hold / 急停\n"
        "只在头部移动时发速率（它和左臂共用总线）；0.0 读数（host 读失败）跳过；读数跨 0 / 360 解卷绕\n"
        "head_signs {head_pan: -1}（模型：+pan 向左看、+tilt 向下看）",
        "at the goal (1° deadband); after 1 s without progress (travel limit); > 5° further from the goal (wrong "
        "sign); on hold / e-stop\nrates go out only while the head moves (it shares the left-arm bus); 0.0 readings "
        "(a failed host read) are skipped; readings unwrap across 0 / 360\nhead_signs {head_pan: -1} (model: "
        "+pan looks left, +tilt looks down)"), "orange", 12) + 0.2
    yy = note_box(s, 7.35, yy, 5.6, T("真机验证（遥操作页）", "Checked on the real robot (teleop page)"), T(
        "tilt 25.8 → 30.0 → 26.4°；pan 0 → -4.4 → -0.9°；再 +pan 0 → 4.1°：相机按预期向左转",
        "tilt 25.8 → 30.0 → 26.4°; pan 0 → -4.4 → -0.9°; then +pan 0 → 4.1° turned the camera left as intended"),
        "green", 12) + 0.1
    frames = [("start", "tilt 25.8°"), ("tilt_down", "tilt 30.0°"), ("start2", "pan 0°"), ("pan_plus", "pan +4.1°")]
    for k, (f, cap) in enumerate(frames):
        x = 7.35 + k * 1.41
        b = picture(s, VIDEOS / "frames" / f"xlerobot_real_headui_{f}.jpg", x, yy, 1.36)
        text(s, x, b + 0.01, 1.36, 0.24, cap, 9, GREY, align=PP_ALIGN.CENTER)
    rows = [[T("测试（头部相关）", "Tests (head)"), T("用例", "Cases")]]
    for f, tests in HEAD_TESTS.items():
        for name in tests:
            resolve(f"{f}::{name}")
        rows.append([f"`{f}`", str(len(tests))])
    tbl(s, 0.35, y + 0.35, 6.75, rows, [6.0, 0.75], 10, row_h=0.3, first_bold=False)

    # ---------------------------------------------------------------- deployment
    s = d.slide(T("代码布局与部署：每个机器人一个文件夹", "Code layout and deployment: one folder per robot"),
                T("机器人上跑的一切都在 common/ + robot/；workstation/ 从不部署到机器人",
                  "everything that runs on a robot lives in common/ + robot/; workstation/ never goes to a robot"), sec)
    c = T("""
common/          # g1link «协议‖protocol», g1_common, configs/robot/*.yaml
robot/
  robot_server/  # «服务端与驱动（G1、XLeRobot、xArm …）‖server and drivers (G1, XLeRobot, xArm, …)»
  run_robot.sh   # «启动服务端‖starts the server»
  g1/            # deploy_g1.sh  check_g1.sh  g1-robot.service  README.md
  xlerobot/      # deploy_xlerobot.sh  setup_jetson.sh  find_ids.sh  set_ids.py
                 # xlerobot_host.sh  xlerobot_server.sh  README.md
                 # host/  «机主 host 包的只读副本‖a read-only copy of the owner's host bundle»
workstation/     # «工作站上的所有模块（不上机器人）‖every PC-side module (never on a robot)»
""")
    y = code_box(s, 0.35, 1.45, 7.0, c, 10, title=T("布局", "Layout"))
    bullets(s, 7.6, 1.2, 5.35, y - 1.2, T([
        "**G1**：PC2 上的 ~/robotharness，uv venv（Python 3.10）；出厂 Python 3.8 / ROS 2 Foxy 不动；"
        "写脚本时 G1 不在线，还没在 PC2 上跑过",
        "**XLeRobot**：只写 ~/robotharness；--new-robot 才把 host 装到 ~/xlerobot（已有就拒绝）",
        "停机顺序：先 robot_server（它在保持手臂），再 host（手臂先收好）",
        "说明：`robot/g1/README.md`、`robot/xlerobot/README.md`",
    ], [
        "**G1**: ~/robotharness on PC2 with a uv venv (Python 3.10); the factory Python 3.8 / ROS 2 Foxy stay "
        "untouched; written while the G1 was offline, not yet run on PC2",
        "**XLeRobot**: writes only ~/robotharness; --new-robot alone installs the host into ~/xlerobot (refused if "
        "it exists)",
        "Stop order: robot_server first (it holds the arms), then the host (arms folded first)",
        "Details: `robot/g1/README.md`, `robot/xlerobot/README.md`",
    ]), 11, gap=4)
    c = """
robot/g1/deploy_g1.sh unitree@192.168.123.164 [--policy unitree|DIR|FILE] [--install-service] [--restart] [--dry-run]
ssh unitree@192.168.123.164 '~/robotharness/robot/g1/check_g1.sh'
"""
    y = code_box(s, 0.35, y + 0.4, 12.6, c, 10, title=T("G1（PC2）", "G1 (PC2)"))
    c = T("""
robot/xlerobot/deploy_xlerobot.sh yuanyuan@192.168.1.71 [--new-robot] [--start] [--dry-run]
ssh yuanyuan@192.168.1.71 '~/robotharness/scripts/xlerobot_host.sh start'          # «机主的 host，不改动‖the owner's host, unmodified»
ssh yuanyuan@192.168.1.71 '~/robotharness/scripts/xlerobot_server.sh start'        # robot_server --exp xlerobot«，端口 7400；也有 stop / status‖, port 7400; also stop / status»
""")
    y = code_box(s, 0.35, y + 0.4, 12.6, c, 10, title=T("XLeRobot（Jetson）", "XLeRobot (Jetson)")) + 0.2
    tbl(s, 0.35, y, 12.6, T([
        ["新机器人", "步骤（详见各自的 README）"],
        ["G1（出厂镜像）", "网口配 192.168.123.x → CycloneDDS 0.10.x → deploy_g1.sh --policy unitree --install-service → "
         "check_g1.sh → 先用内置行走，再上自定义策略（吊架）"],
        ["XLeRobot（空白 Jetson）", "刷 JetPack 7 → deploy_xlerobot.sh --new-robot → setup_jetson.sh（一次，sudo）→ "
         "find_ids.sh + set_ids.py → 舵机检查与标定 → --start，再 probe"],
    ], [
        ["New robot", "Steps (details in each README)"],
        ["G1 (factory image)", "Ethernet on 192.168.123.x → CycloneDDS 0.10.x → deploy_g1.sh --policy unitree "
         "--install-service → check_g1.sh → builtin walking first, then the custom policy (gantry)"],
        ["XLeRobot (blank Jetson)", "flash JetPack 7 → deploy_xlerobot.sh --new-robot → setup_jetson.sh (once, sudo) → "
         "find_ids.sh + set_ids.py → motor check and calibration → --start, then probe"],
    ]), [2.4, 10.2], 10.5, row_h=0.34)


def build() -> Deck:
    d = Deck(T(f"robotharness · G1 与 XLeRobot：仿真与真机任务 · {DATE}",
               f"robotharness · G1 and XLeRobot: simulation and real-robot tasks · {DATE}"))
    d.cover(T("G1 与 XLeRobot：仿真与真机任务", "G1 and XLeRobot: sim and real"),
            T("Unitree G1 与 XLeRobot：MuJoCo 物理仿真中的 12 个任务，加 XLeRobot 真机\n"
              "A 行走 · B 抓取 · C 遥操作 · D 建图 · E SLAM · F 感知\nG LLM · H 可视化 · I 换机器人 · J 换场景 · K 换 LLM",
              "The Unitree G1 and the XLeRobot: 12 tasks in MuJoCo physics, plus the real XLeRobot\n"
              "A walk · B grasp · C teleop · D mapping · E SLAM · F perception\n"
              "G LLM · H visualization · I robot change · J scene change · K LLM change"),
            T(f"{DATE}  ·  每个任务：功能 / 调用链 / 用法 / 测试 / 录像\n视频 data_out/videos/*.mp4，由 {REC} 录制\n"
              "XLeRobot：仿真结果、真机测试、关节遥操作网页、头部控制、部署",
              f"{DATE}  ·  each task: function / call chain / usage / tests / video\n"
              f"videos data_out/videos/*.mp4, recorded with {REC}\n"
              "XLeRobot: simulation results, real-robot tests, joint teleop page, head control, deployment"))

    # ---------------------------------------------------------------- overview
    s = d.slide(T("总览：进程与 12 个任务", "Overview: processes and the 12 tasks"),
                T("仿真 / 真机进程 ⇄ g1link ⇄ 工作站进程 ⇄ LLM 服务；浏览器看 dashboard /overview",
                  "sim / real-robot process ⇄ g1link ⇄ workstation process ⇄ LLM service; the browser shows dashboard "
                  "/overview"), T("总览", "overview"))
    box(s, 0.35, 1.2, 4.95, 0.72, T("浏览器", "Browser") + "\nhttp://127.0.0.1:8080/overview", "grey", 12)
    arrow(s, 1.6, 1.92, 1.6, 2.35, GREY, 1.75, both=True)
    text(s, 1.75, 1.98, 3.4, 0.3, T("HTTP，页面每 0.7 s 轮询", "HTTP, the page polls every 0.7 s"), 10, GREY, italic=True)
    box(s, 0.35, 2.35, 3.15, 1.75, T("工作站进程", "Workstation process") + "\nlauncher → Stack → RuntimeContext\n"
        "slam · perception · navigator\nmanipulation · Agent (harness)\ndashboard  FastAPI :8080", "green", 12)
    box(s, 3.8, 2.35, 1.5, 1.75, T("LLM 服务\nlocal_server\n或 vLLM\nOpenAI API\n:8000/v1",
                                    "LLM service\nlocal_server\nor vLLM\nOpenAI API\n:8000/v1"), "pink", 12)
    arrow(s, 3.5, 3.22, 3.8, 3.22, GREY, 1.75, both=True)
    arrow(s, 1.6, 4.1, 1.6, 4.5, TEAL, 2.0, both=True)
    text(s, 1.75, 4.15, 3.4, 0.3, T("命令 / 状态 / 传感器 / 真值", "commands / state / sensors / truth"), 10, GREY,
         italic=True)
    box(s, 0.35, 4.5, 4.95, 0.66, "g1link  ZeroMQ + protobuf\nCMD :7100 · STATE :7101 · SENSORS :7102 · DEBUG :7103",
        "teal", 11)
    arrow(s, 1.55, 5.16, 1.55, 5.55, TEAL, 2.0, both=True)
    arrow(s, 4.1, 5.16, 4.1, 5.55, TEAL, 2.0, both=True)
    box(s, 0.35, 5.55, 2.4, 1.2, T("仿真进程 sim_server\nMuJoCo：mujoco_g1、\nmujoco_xlerobot\nIsaac Lab（isaac_g1）\n"
                                    "+ 真值（DEBUG）", "Sim process sim_server\nMuJoCo: mujoco_g1,\nmujoco_xlerobot\n"
                                    "Isaac Lab (isaac_g1)\n+ ground truth (DEBUG)"), "orange", 11)
    box(s, 2.9, 5.55, 2.4, 1.2, T("真机", "Real robot") + " robot_server\nG1: unitree_sdk2 · LocoRunner\n" +
        T("XLeRobot：在它的 Jetson 上，\n经机主的 ZMQ host", "XLeRobot: on its Jetson,\nvia the owner's ZMQ host"), "red", 11)
    text(s, 0.35, 6.78, 4.95, 0.28, T("二选一：--backend sim | real", "one of the two: --backend sim | real"), 10, GREY,
         italic=True, align=PP_ALIGN.CENTER)
    i2_n, i2_s = find("g1", "I2", r"\((\d+) attempt\(s\), (\d+)s\)")
    rows = T([["任务", "G1", "G1 关键指标（data_out/videos 中的最终录制）", "XLeRobot"],
              ["A 行走 / 跑步", "PASS", "3.6 s（仿真时钟）跑 2.05 m；到达 room_b、kitchen"],
              ["B 抓苹果", "PASS", "握住苹果，高出 table_a 0.19 m"],
              ["C 遥操作", "PASS", "走 1.10 m、转 77°、腕部误差 0 mm、夹爪闭合"],
              ["D 建图", "PASS", "3 个房间、已知 87.4 m²、占据 4.4 m²"],
              ["E SLAM 定位", "PASS", "误差均值 3.6 cm、最大 5.7 cm，地图不变"],
              ["F 感知", "PASS", "近处：苹果 0.9 / 香蕉 1.0 / 杯子 1.9 cm"],
              ["G LLM 规划", "PASS", "Qwen3-VL-2B 2 次尝试、98 s（首个计划被拒）"],
              ["H 可视化", "PASS", "取物全程由 dashboard 驱动；view / camera / map"],
              ["I 换机器人", "PASS", "g1_inspire 取物，1 次尝试，88 s"],
              ["I2 G1 → XLeRobot", verdict("g1", "I2"), f"XLeRobot 取物，{i2_n} 次尝试，{i2_s} s，苹果在 table_b"],
              ["J 换场景", "PASS", "household：苹果放到 0.9 m 厨房桌，1 次，82 s"],
              ["K 换 LLM", "PASS", "mock 与 Qwen3-VL-2B 都成功，都在对的房间"]],
             [["Task", "G1", "G1 key metric (final recordings in data_out/videos)", "XLeRobot"],
              ["A Walk / run", "PASS", "2.05 m in 3.6 s sim time; reached room_b, kitchen"],
              ["B Grasp the apple", "PASS", "apple held 0.19 m above table_a"],
              ["C Teleoperation", "PASS", "walked 1.10 m, turned 77°, wrist error 0 mm"],
              ["D Mapping", "PASS", "3 rooms, 87.4 m² known, 4.4 m² occupied"],
              ["E SLAM localization", "PASS", "error mean 3.6 cm, max 5.7 cm, map unchanged"],
              ["F Perception", "PASS", "near: apple 0.9 / banana 1.0 / cup 1.9 cm"],
              ["G LLM planning", "PASS", "Qwen3-VL-2B: 2 attempts, 98 s (1st plan rejected)"],
              ["H Visualization", "PASS", "the whole fetch from the dashboard; 3 images"],
              ["I Robot change", "PASS", "g1_inspire fetch, 1 attempt, 88 s"],
              ["I2 G1 → XLeRobot", verdict("g1", "I2"),
               f"XLeRobot fetch, {attempts(i2_n)}, {i2_s} s, on table_b"],
              ["J Scene change", "PASS", "household: apple onto the 0.9 m kitchen table"],
              ["K LLM change", "PASS", "mock LLM and Qwen3-VL-2B both succeeded"]])
    for r, t in zip(rows[1:], G1_VIDEOS):
        r.append("—" if t == "I2" else verdict("xlerobot", t))
    gt = table(s, 5.6, 1.2, 7.38, rows, T([1.62, 0.62, 4.17, 0.97], [1.8, 0.62, 3.99, 0.97]), 10.5, row_h=0.42)
    for i in range(1, len(rows)):
        for j in (1, 3):
            for r in gt.cell(i, j).text_frame.paragraphs[0].runs:
                r.font.color.rgb, r.font.bold = rgb({"PASS": "15803D", "FAIL": "B91C1C"}.get(r.text, "64748B")), True

    # ---------------------------------------------------------------- example
    s = d.slide(T("示例：一次完整取物（H 任务）", "Example: one complete fetch (task H)"),
                T("dashboard 驱动 mock LLM：找苹果 → 走近 → 抓取 → 去 room B → 放到 table_b",
                  "the dashboard drives the mock LLM: find the apple → approach → grasp → go to room B → place on "
                  "table_b"), T("示例", "example"))
    bottom = video(d, s, "H", 0.35, 1.1, 7.75)
    caption(s, "H", 0.35, bottom + 0.03, 7.75, T("   ·   左上 仿真  右上 相机  左下 地图  右下 agent",
                                                  "   ·   quadrants: sim, camera, map, agent"))
    text(s, 8.4, 1.08, 4.55, 0.3, T("实际网页 http://127.0.0.1:8080/overview", "The page http://127.0.0.1:8080/overview"),
         11, NAVY, bold=True)
    page = MEDIA / "page_overview.png"
    with Image.open(page) as im:
        ph = 4.55 * im.height / im.width
    s.shapes.add_picture(str(page), Inches(8.4), Inches(1.4), Inches(4.55), Inches(ph))
    bullets(s, 8.4, 1.55 + ph, 4.55, 6.95 - 1.55 - ph, T([
        "**仿真视角**：第三人称，墙体透视",
        "**头部相机**：YOLO11 检测框",
        "**SLAM 地图**：轨迹蓝、路径橙、物体红、真值绿",
        "**agent**：每个技能 / 工具的状态与耗时",
        "顶栏：任务输入、Run / Cancel / Approve / E-STOP",
    ], [
        "**Sim view**: third person, see-through walls",
        "**Head camera**: YOLO11 detection boxes",
        "**SLAM map**: trail blue, path orange, objects red, truth green",
        "**Agent**: state and time of every skill / tool",
        "Top bar: task input, Run / Cancel / Approve / E-STOP",
    ]), 11.5, gap=2)

    # ---------------------------------------------------------------- how to run
    s = d.slide(T("环境与运行 ①：安装与一条命令启动", "Setup and run 1: install and the one-command start"),
                T("uv 管理的 .venv（不用 pip）；完整物理栈一条命令：run_workstation.sh --sim-impl mujoco_g1",
                  "a uv-managed .venv (no pip); the full-physics stack in one command: run_workstation.sh --sim-impl "
                  "mujoco_g1"), T("运行", "run"))
    c1 = T("""
workstation/scripts/setup_workstation.sh                     # uv sync --python 3.10 --all-packages [--extra ...]
uv pip install --python .venv/bin/python <pkg>               # «补装单个包（不要用 pip）‖add one package (never pip)»
source .venv/bin/activate
workstation/workstation/sim/scripts/fetch_assets.sh          # «G1 MJCF + 网格、unitree_rl_lab 策略（导出 ONNX，需 torch）、YCB 物体‖G1 MJCF + meshes, unitree_rl_lab policy (the ONNX export needs torch), YCB objects»
workstation/workstation/sim/scripts/fetch_assets.sh --check  # «只报告缺什么；资源放在 workstation/workstation/sim/assets‖only reports what is missing; assets go to workstation/workstation/sim/assets»
""")
    y = code_box(s, 0.35, 1.45, 12.6, c1, title=T("安装（每台机器一次）", "Install (once per machine)")) + 0.45
    c2 = T(f"""
{DEMO} \\
    [--robot g1_inspire] [--world sim_household.yaml] [--task "pick up the apple from room A and place it to Room B"]
#  1. «后台起 sim_server --exp mujoco_g1 --port <base_port>（默认 7100，network.base_port=N 可改；日志 data_out/logs/sim_server.log）‖starts sim_server --exp mujoco_g1 --port <base_port> in the background (default 7100, network.base_port=N moves it)»
#  2. «再跑‖then runs» launcher --backend sim --core-exp mujoco«：‖: »perception=sim slam=lidar navigation=sim manipulation=sim harness=sim
#  «--robot / --world 导出 RH_ROBOT / RH_MOCK_WORLD，仿真和工作站读同一个值；退出时 trap 停掉 sim_server‖--robot / --world export RH_ROBOT / RH_MOCK_WORLD, read by the sim and the workstation; the exit trap stops sim_server»
#  «无手臂 MJCF 的代理机器人（g1d_dex1、dual_xarm6）再加 --exp manipulation=mock；XLeRobot 用 --sim-impl mujoco_xlerobot‖proxy robots without an arm MJCF (g1d_dex1, dual_xarm6) also need --exp manipulation=mock; the XLeRobot: --sim-impl mujoco_xlerobot»
""")
    y = code_box(s, 0.35, y, 12.6, c2, title=T("一条命令启动演示（仿真 + 完整工作站栈 + dashboard）",
                                               "One command starts the demo (sim + full workstation stack + dashboard)")) + 0.2
    bullets(s, 0.35, y, 12.6, 6.95 - y, T([
        "端口被占用时 dashboard 现在直接报错 `could not listen on … (port in use?)`：8080 常被占用，8090 是 CLE，"
        f"所以用 `--dashboard-port {PORT}` 之类的空闲端口",
        "完整步骤（检查资源、选空闲端口、起 LLM、验证 /api/panels/overview、停止）见 skill：`skills/run-g1-sim-demo/SKILL.md`；"
        "XLeRobot：`skills/run-xlerobot-sim-demo/SKILL.md`",
        "`mujoco_g1`：G1 29-DoF MJCF 全身物理；unitree_rl_lab 速度策略 50 Hz（0.005 s × 4）；PD 力矩；头部 RGB-D、射线激光、漂移里程计",
        "Isaac Lab 版（NVIDIA 机器）：`SIM_EXP=isaac_g1 docker compose -f workstation/docker/compose.yaml up -d isaaclab`",
    ], [
        "A busy port now stops the dashboard (`could not listen … (port in use?)`); 8080 is often taken, 8090 is CLE: "
        f"use `--dashboard-port {PORT}`",
        "Step by step (assets, a free port, the LLM, checking /api/panels/overview, stopping): the skill "
        "`skills/run-g1-sim-demo/SKILL.md`; the XLeRobot: `skills/run-xlerobot-sim-demo/SKILL.md`",
        "`mujoco_g1`: G1 29-DoF MJCF with whole-body physics; unitree_rl_lab velocity policy at 50 Hz (0.005 s × 4); PD "
        "torques; head RGB-D, ray-cast lidar, drifting odometry",
        "Isaac Lab version (NVIDIA machine): `SIM_EXP=isaac_g1 docker compose -f workstation/docker/compose.yaml up -d "
        "isaaclab`",
    ]), 12, gap=3)

    s = d.slide(T("环境与运行 ②：两个终端、本地 LLM、切换 LLM", "Setup and run 2: two terminals and the LLM"),
                T("想分开看两个进程（日志、单独重启）时用两个终端；LLM 在运行中切换",
                  "two terminals when you want the processes apart (logs, restarts); the LLM switches at runtime"),
                T("运行", "run"))
    c3 = T(f"""
workstation/workstation/sim/scripts/run_sim_server.sh --exp mujoco_g1 --port 7100     # «终端 1（--host 默认 0.0.0.0）‖terminal 1 (--host defaults to 0.0.0.0)»
python -m workstation.core.launcher --backend sim --core-exp mujoco --dashboard --dashboard-port {PORT} \\
    [network.base_port=7100] [--task "..."] [--teleop keyboard|vr] [--record] [--exp manipulation=mock]     # «终端 2‖terminal 2»
#  «机器人 / 场景：两个终端都 export RH_ROBOT=…、RH_MOCK_WORLD=…（默认 g1_dex1、sim_house.yaml）‖robot / scene: export RH_ROBOT=… and RH_MOCK_WORLD=… in both terminals (default g1_dex1, sim_house.yaml)»
#  «换 g1link 端口：两边一致 --port N 与 network.base_port=N（一条命令时只加 network.base_port=N）‖another g1link port: --port N here, network.base_port=N there (one command: just network.base_port=N)»
""")
    y = code_box(s, 0.35, 1.45, 12.6, c3, title=T("两个终端：仿真进程 + 工作站进程（launcher 新增 --core-exp）",
                                                  "Two terminals: sim process + workstation process (new launcher "
                                                  "option --core-exp)")) + 0.45
    c4 = T("""
workstation/workstation/harness/scripts/serve_llm.sh qwen3_vl_2b --transformers
#  -> python -m workstation.harness.llm.local_server qwen3_vl_2b --port 8000   «（--host 127.0.0.1，--device auto: cuda | mps | cpu）‖(--host 127.0.0.1, --device auto: cuda | mps | cpu)»
#  «OpenAI 兼容 API：‖OpenAI-compatible API: »http://127.0.0.1:8000/v1   «（/v1/chat/completions、/v1/models、/health）‖(/v1/chat/completions, /v1/models, /health)»
""")
    y = code_box(s, 0.35, y, 12.6, c4, title=T("本地 LLM（G、K 需要；Mac 无 vLLM → transformers，Qwen3-VL-2B 跑在 MPS）",
                                               "Local LLM (needed by G and K; no vLLM on a Mac → transformers, "
                                               "Qwen3-VL-2B on MPS)")) + 0.45
    c5 = T(f"""
open http://127.0.0.1:{PORT}/overview          # «页面：‖page: »Run / Cancel / Approve / Set LLM / Record / E-STOP
curl -s -X POST -H 'content-type: application/json' -d '{{"backend":"openai","preset":"qwen3_vl_2b"}}' \\
     http://127.0.0.1:{PORT}/api/panels/harness/control/set_llm      # «= 页面 Set LLM；‖= Set LLM in the page; »{{"backend":"mock"}} «切回‖switches back»
""")
    y = code_box(s, 0.35, y, 12.6, c5, title=T("浏览器与运行中切换 LLM（只在两个任务之间）",
                                               "Browser and switching the LLM at runtime (between tasks only)")) + 0.2
    bullets(s, 0.35, y, 12.6, 6.95 - y, T([
        "launcher 参数：`--backend`、`--core-exp`、`--task`、`--harness-exp`、`--exp MOD=EXP`、`--dashboard[-port]`、"
        "`--teleop`、`--record`，其余 key=value 覆盖 core 配置",
        "一条命令跑完一个任务并按真值判定：`.venv/bin/python " + REC + " <A..K>`",
    ], [
        "launcher options: `--backend`, `--core-exp`, `--task`, `--harness-exp`, `--exp MOD=EXP`, `--dashboard[-port]`, "
        "`--teleop`, `--record`; other key=value pairs override the core config",
        "One command runs a task and checks it against ground truth: `.venv/bin/python " + REC + " <A..K>`",
    ]), 12, gap=3)

    s = d.slide(T("启动命令：与原描述不同之处（已按代码更正）", "Start commands: corrections from reading the code"),
                T("lead 新增 --sim-impl mujoco_g1（run_workstation.sh）与 --core-exp mujoco（launcher），补上“没有完整栈命令”的缺口",
                  "the lead added --sim-impl mujoco_g1 and --core-exp mujoco to close the “no full-stack command” gap"), T("运行", "run"))
    tbl(s, 0.35, 1.25, 12.6, T([
        ["原描述", "代码实际行为", "正确写法"],
        ["`serve_llm.sh --transformers`", "第 1 个参数是 preset：`--transformers` 被当成 preset 名，local_server 报"
         " unrecognized arguments", "`serve_llm.sh qwen3_vl_2b --transformers`（Mac 无 vllm 时不加也走 transformers）"],
        ["`launcher --backend sim --dashboard` 即完整 MuJoCo 栈", "仍然不是：`--backend sim` 读 core 实验 `sim.yaml`"
         "（core.stack 全为 null，mock_world.yaml）；之前没有完整栈命令", "**已新增**：`run_workstation.sh --backend sim "
         "--sim-impl mujoco_g1`，或 `launcher --core-exp mujoco`"],
        ["launcher 后加 `network.base_port=…`、`robot.name=…`", "可以，但 key=value 只进 core 配置（再传给 4 个模块）；"
         "`slam.*`、`harness.*` 报 ConfigKeyError", "模块用 `--exp MOD=EXP`；机器人 / 场景用 `--robot` / `--world`；"
         "LLM 用 Set LLM"],
        ["`RH_MOCK_WORLD=…` 或 `sim.scene.name=…` 换场景", "`sim.scene.name` 只改仿真端；工作站语义地图来自 "
         "`mock_world`", "`--world sim_household.yaml`（两边都设）；两终端时都 export RH_MOCK_WORLD"],
        ["`run_workstation.sh … network.base_port=…`", "现已支持（lead 修改）：脚本从参数读 network.base_port=N，"
         "仿真也在这个端口启动", "一条命令：`run_workstation.sh … network.base_port=7200`；也可两终端："
         "`--port N` + `network.base_port=N`"],
        ["`--robot g1d_dex1`（dual_xarm6 同）", "manipulation=sim 的 MujocoIK 要手臂 MJCF，代理机器人没有：启动失败",
         "再加 `--exp manipulation=mock`；XLeRobot 有 MJCF：`--sim-impl mujoco_xlerobot`"],
        ["dashboard 默认 :8080", "端口被占用时现在直接报 could not listen …（port in use?）；8090 是 CLE",
         f"`--dashboard-port {PORT}`（任一空闲端口）"],
        ["（补充）`run_workstation.sh --sim-impl mujoco`", "通用 MuJoCo 实验 `mujoco`，四个模块设为 mock",
         "完整 G1 栈用 `--sim-impl mujoco_g1`"],
    ], [
        ["Original description", "What the code does", "Use instead"],
        ["`serve_llm.sh --transformers`", "the first argument is the preset: `--transformers` becomes the preset name "
         "and local_server fails with unrecognized arguments", "`serve_llm.sh qwen3_vl_2b --transformers` (a Mac "
         "without vllm uses transformers anyway)"],
        ["`launcher --backend sim --dashboard` is the full MuJoCo stack", "still not: `--backend sim` loads core exp "
         "`sim.yaml` (core.stack all null, mock_world.yaml); there was no full-stack command", "**New**: "
         "`run_workstation.sh --backend sim --sim-impl mujoco_g1`, or `launcher --core-exp mujoco`"],
        ["`network.base_port=…`, `robot.name=…` after the launcher", "works, but key=value only reaches the core config "
         "(passed on to the 4 modules); `slam.*`, `harness.*` raise ConfigKeyError", "modules: `--exp MOD=EXP`; robot "
         "/ scene: `--robot` / `--world`; LLM: Set LLM"],
        ["`RH_MOCK_WORLD=…` or `sim.scene.name=…` to change the scene", "`sim.scene.name` only changes the sim; the "
         "workstation's semantic map comes from `mock_world`", "`--world sim_household.yaml` (sets both); two "
         "terminals: export RH_MOCK_WORLD in both"],
        ["`run_workstation.sh … network.base_port=…`", "now supported (the lead's change): the script reads "
         "network.base_port=N from its arguments and starts the sim server on that port too", "one command: "
         "`run_workstation.sh … network.base_port=7200`; or two terminals: `--port N` + `network.base_port=N`"],
        ["`--robot g1d_dex1` (dual_xarm6 too)", "the MujocoIK of manipulation=sim needs an arm MJCF, which proxy "
         "robots lack: the start fails", "add `--exp manipulation=mock`; the XLeRobot has an MJCF: "
         "`--sim-impl mujoco_xlerobot`"],
        ["dashboard on the default :8080", "a busy port now fails with could not listen … (port in use?); 8090 is CLE",
         f"`--dashboard-port {PORT}` (any free port)"],
        ["(extra) `run_workstation.sh --sim-impl mujoco`", "the generic MuJoCo exp `mujoco`, with the four modules set "
         "to mock", "the full G1 stack is `--sim-impl mujoco_g1`"],
    ]), [3.3, 4.85, 4.45], 10.5, row_h=0.5)

    # ---------------------------------------------------------------- tests
    s = d.slide(T("测试体系 ①：怎么跑", "Testing 1: how to run the tests"),
                T("./run_all_tests.sh（仓库根目录）；pytest marker；import-linter 契约",
                  "./run_all_tests.sh (repo root); pytest markers; import-linter contracts"), T("测试", "tests"))
    c6 = T("""
./run_all_tests.sh                 # «默认：单元测试 + 契约‖default: unit tests + contracts»
./run_all_tests.sh --unit          # «只跑单元测试‖unit tests only»
./run_all_tests.sh --integration   # «单元 + 集成 + 契约‖unit + integration + contracts»
./run_all_tests.sh --all           # «全部（缺硬件时 skip）+ 契约‖all (skips without hardware) + contracts»
./run_all_tests.sh --lint          # «只跑 import 契约‖import contracts only»
./run_all_tests.sh --unit -k lift  # «其余参数传给 pytest‖other arguments go to pytest»
# «依次跑：‖in order: »common -> robot -> workstation
#         [-> integration_tests]«（--integration / --all）‖ (--integration / --all)»
# «RH_DATA_ROOT 默认 mktemp -d（不写 data_out）‖RH_DATA_ROOT defaults to mktemp -d (data_out untouched)»
# «单个模块：‖one module: »<module>/scripts/test.sh [--integration|--all]
""")
    y = code_box(s, 0.35, 1.45, 7.35, c6, title=T("run_all_tests.sh 模式", "run_all_tests.sh modes")) + 0.2
    table(s, 7.95, 1.45, 5.0, T([
        ["marker", "含义（pyproject.toml）", "何时跑"],
        ["`integration`", "跨模块：服务器、socket、多模块", "--integration"],
        ["`sim`", "需要 Isaac Lab / Isaac Sim", "--all"],
        ["`real`", "需要真 G1", "--all"],
        ["`gpu`", "需要 CUDA GPU 与模型权重", "--all"],
        ["`ros`", "需要 ROS 2（rclpy）", "--all"],
    ], [
        ["marker", "Meaning (pyproject.toml)", "Runs with"],
        ["`integration`", "across modules: servers, sockets", "--integration"],
        ["`sim`", "needs Isaac Lab / Isaac Sim", "--all"],
        ["`real`", "needs the real G1", "--all"],
        ["`gpu`", "needs a CUDA GPU and model weights", "--all"],
        ["`ros`", "needs ROS 2 (rclpy)", "--all"],
    ]), [1.15, 2.6, 1.25], 10, row_h=0.36)
    bullets(s, 0.35, y, 7.35, 6.95 - y, T([
        f"单元表达式：`{UNIT}`",
        f"集成表达式：`{INTEG}`",
        "MuJoCo 用例不标 `sim`（sim = Isaac）：缺 MuJoCo 资源时 skip（`test_mujoco_physics.py`、`test_mujoco_stack.py`）",
        f"全套通过：`--integration` ALL PASSED（{SUITE_RUN['total']} 个用例 + 3 条契约）；任务录制器在 `{REC}`",
    ], [
        f"Unit expression: `{UNIT}`",
        f"Integration expression: `{INTEG}`",
        "MuJoCo tests are not marked `sim` (sim = Isaac): they skip without the MuJoCo assets (`test_mujoco_physics.py`, "
        "`test_mujoco_stack.py`)",
        f"The full suite passes: `--integration` ALL PASSED ({SUITE_RUN['total']} cases + 3 contracts); the task "
        f"recorder is `{REC}`",
    ]), 11, gap=3)
    table(s, 7.95, 4.0, 5.0, T([
        ["import-linter 契约（lint-imports）", "为什么"],
        ["robot_server 不 import workstation", "两台机器分别部署"],
        ["workstation 不 import robot_server", "同上"],
        ["common（g1_common、g1link、g1_policy）不 import robot_server、workstation、torch、rclpy、isaaclab、fastapi",
         "在 Jetson 上也能秒级导入"],
    ], [
        ["import-linter contracts (lint-imports)", "Why"],
        ["robot_server never imports workstation", "two machines, deployed separately"],
        ["workstation never imports robot_server", "same"],
        ["common (g1_common, g1link, g1_policy) never imports robot_server, workstation, torch, rclpy, isaaclab, fastapi",
         "imports in a second on the Jetson"],
    ]), [3.3, 1.7], 10, row_h=0.36)

    s = d.slide(T("测试体系 ②：用例数量与任务录制", "Testing 2: test counts and the task recorder"),
                T(f"pytest --collect-only -q（{DATE}，参数化用例逐个计数）",
                  f"pytest --collect-only -q ({DATE}; parametrized cases counted one by one)"), T("测试", "tests"))
    tot = [sum(suite_total(x, c) for x in SUITES) for c in range(3)]
    unit_sum = sum(suite_total(x, 1) for x in SUITES[:3])
    rows = [[T("套件", "Suite"), T("默认 / --unit", "default / --unit"), "--integration", "--all", T("文件数", "Files")]]
    for x in SUITES:
        files = sum(1 for f in COUNTS if f.startswith(x + "/"))
        rows.append([x, T("—（不跑）", "— (not run)") if x == "integration_tests" else suite_total(x, 1),
                     suite_total(x, 2), suite_total(x, 0), files])
    rows.append([T("合计", "Total"), unit_sum, tot[2], tot[0], len(COUNTS)])
    table(s, 0.35, 1.3, 6.6, rows, [1.9, 1.35, 1.25, 1.0, 1.1], 12, row_h=0.42)
    bullets(s, 0.35, 4.0, 6.6, 1.15, T([
        f"默认模式另跑 3 条 import 契约；--integration 比默认多 {tot[2] - unit_sum} 个用例",
        f"--all 里另有 {tot[0] - tot[2]} 个用例需要 Isaac / GPU / ROS / 真机，不可用时 skip",
    ], [
        f"the default mode also runs the 3 import contracts; --integration adds {tot[2] - unit_sum} cases",
        f"--all adds {tot[0] - tot[2]} cases that need Isaac / GPU / ROS / the real robot and skip without them",
    ]), 12, gap=3)
    yy = note_box(s, 7.25, 1.3, 5.7, T("任务录制器 record_task.py", "Task recorder record_task.py"), T(
        "同一进程：SimServer（mujoco_g1）+ 工作站栈（core 实验 mujoco）+ Agent（harness sim）+ dashboard + OverviewRecorder\n"
        "12 个任务：A B C D E F G H I I2 J K（--help 列出说明）\n"
        "--robot xlerobot：mujoco_xlerobot 上的同一套任务（I 换成 G1，没有 I2）\n判定用仿真真值：真实位姿、物体中心、手里握着什么\n"
        "输出 RESULT <T> PASS|FAIL 与 VIDEO；FAIL 时退出码 1",
        "one process: SimServer (mujoco_g1) + workstation stack (core exp mujoco) + Agent (harness sim) + dashboard + "
        "OverviewRecorder\n12 tasks: A B C D E F G H I I2 J K (--help describes them)\n--robot xlerobot: the same tasks "
        "on mujoco_xlerobot (I changes to the G1, no I2)\njudged by sim ground truth: true pose, object centers, what "
        "the hand holds\nprints RESULT <T> PASS|FAIL and VIDEO; exit code 1 on FAIL"),
        "teal", 12)
    run = " · ".join(f"{x} {SUITE_RUN[x]}" for x in SUITES)
    xle_ok = sum(BATCH[("xlerobot", t)][0] for t in XLE_TASKS)
    note_box(s, 7.25, yy + 0.2, 5.7, T("全套测试：ALL PASSED", "Full suite: ALL PASSED"), T(
        f"./run_all_tests.sh --integration：{run} = {SUITE_RUN['total']}；3 条 import 契约保持\n"
        f"默认模式（单元 + 契约）：{unit_sum} 个用例；G1 的 12 个任务录像全部 PASS；XLeRobot {xle_ok} / {len(XLE_TASKS)}",
        f"./run_all_tests.sh --integration: {run} = {SUITE_RUN['total']}; 3 import contracts kept\n"
        f"default mode (unit + contracts): {unit_sum} cases; all 12 G1 task videos PASS; XLeRobot {xle_ok} of "
        f"{len(XLE_TASKS)}"), "green", 12)
    c7 = T(f"""
{RUN} A                          # -> data_out/videos/A.mp4
{RUN} J --out /tmp/J.mp4         # «指定输出‖explicit output»
RH_DATA_ROOT=/tmp/rh {RUN} D     # «视频和地图都写到 /tmp/rh 下‖video and map both under /tmp/rh»
""")
    y = code_box(s, 0.35, 5.45, 12.6, c7, title=T(f"{REC}：默认输出 <RH_DATA_ROOT 或 data_out>/videos/<T>.mp4",
                                                  f"{REC}: default output <RH_DATA_ROOT or data_out>/videos/<T>.mp4"))
    text(s, 0.35, y + 0.05, 12.6, 0.3, T("需要 MuJoCo 资源（fetch_assets.sh）；G、K 需要本地 LLM 服务；E 用 D 保存的"
                                          "地图；每个文件的用例数见“全部测试清单”",
                                          "needs the MuJoCo assets (fetch_assets.sh); G and K need the local LLM server; "
                                          "E uses the map D saves; per-file counts in “Full test inventory”"), 11, GREY,
         italic=True)

    # ---------------------------------------------------------------- tasks
    task_list = tasks()
    for t in task_list:
        task_intro(d, t)
        pass_check = T("判定（仿真真值）", "Pass check (sim ground truth)")
        got = T("实测", "Measured")
        if t["id"] == "I":
            i2 = xlerobot_i2()
            task_intro(d, {**t, "id": "I2", "name": i2["name"], "sub": i2["sub"]}, vid="I2", func=i2["func"],
                       chain=[("G1 → XLeRobot", i2["chain"])], result=i2["result"],
                       color="green" if BATCH[("g1", "I2")][0] else "red")
            crit = [(f"{pass_check}{T('· ', ' · ')}I", t["criterion"], "orange"),
                    (f"{got} · I", t["result"].split("·", 1)[1].strip(), "green"),
                    (f"{T('判定', 'Pass check')} · I2", i2["criterion"], "orange"),
                    (f"{got} · I2", i2["result"].split("·", 1)[1].strip(),
                     "green" if BATCH[("g1", "I2")][0] else "red")]
        else:
            crit = [(pass_check, t["criterion"], "orange"), (got, t["result"].split("·", 1)[1].strip(), "green")]
        task_usage(d, t, crit)
    xle_section(d, task_list)

    # ---------------------------------------------------------------- all tests
    groups: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for f in sorted(COUNTS):
        p = f.split("/")
        g, rel = ((f"workstation/{p[2]}", "/".join(p[3:])) if p[0] == "workstation" else
                  (f"{p[0]}/{p[1]}", "/".join(p[2:])) if p[0] in ("common", "robot") else (p[0], "/".join(p[1:])))
        groups[g].append((rel, COUNTS[f]))
    order = sorted(groups, key=lambda g: (["common", "robot", "workstation", "integration_tests"].index(g.split("/")[0]), g))
    flat = []
    for g in order:
        tot_g = [sum(c[k] for _, c in groups[g]) for k in range(3)]
        flat.append((True, [T(f"{g}（{len(groups[g])} 个文件）", f"{g} ({len(groups[g])} files)"), *tot_g]))
        flat += [(False, [f"`{rel}`", *c]) for rel, c in groups[g]]
    per_col, cols = 23, []
    while flat:
        n = min(per_col, len(flat))
        if flat[n - 1][0] and n < len(flat):  # no group title at the bottom of a column
            n -= 1
        cols.append(flat[:n])
        flat = flat[n:]
    pages = [cols[i:i + 3] for i in range(0, len(cols), 3)]
    for k, page in enumerate(pages, 1):
        s = d.slide(T(f"全部测试清单 {k}/{len(pages)}", f"Full test inventory {k}/{len(pages)}"),
                    T(f"按模块分组；总 = 不带 marker，单元 = 默认 / --unit，集成 = --integration（{len(COUNTS)} 个文件，"
                      f"{tot[0]} 个用例）", f"grouped by module; all = no marker, unit = default / --unit, integ. = "
                      f"--integration ({len(COUNTS)} files, {tot[0]} cases)"), T("测试清单", "inventory"))
        for j, col in enumerate(page):
            x = 0.35 + j * 4.25
            head = T(["文件", "总", "单元", "集成"], ["File", "All", "Unit", "Integ."])
            gt = table(s, x, 1.2, 4.1, [head] + [r for _, r in col], T([2.75, 0.45, 0.45, 0.45], [2.65, 0.45, 0.45, 0.55]),
                       9, row_h=0.235, first_bold=False)
            for i, (is_group, _) in enumerate(col, 1):
                if is_group:
                    for c in range(4):
                        cell = gt.cell(i, c)
                        cell.fill.fore_color.rgb = rgb("CCFBF1")
                        for r in cell.text_frame.paragraphs[0].runs:
                            r.font.bold = True

    # ---------------------------------------------------------------- fixes
    fixes = T([
        ["机器人走进桌子", "2-D 激光束从桌面上方穿过，把桌子的投影“刻”成空闲格",
         "navigator.obstacle_map 叠加语义地图里的桌子 / 家具；path_margin_m 0.12；正对桌沿靠近（_square_to_edge）"],
        ["香蕉定位偏 7.2 cm", "box 掩码里大部分是桌面，质心被拉向桌面", "lift 里 remove_support 去掉底部支撑层 → 1.0 cm"],
        ["苹果从 0.9 m 厨房桌被碰落", "搬运时手撞到桌沿；松手后手臂回扫把苹果带下桌",
         "高台面上方抬高搬运；place_reach 随台面高度增加；松手后先抬手；检测物体掉落"],
        ["macOS 上 SimServer.stop 段错误", "GL 上下文绑定线程，渲染器却在别的线程上关闭",
         "循环线程拥有渲染器：render_view 排队到 _loop 执行，stop 等循环线程关闭机器人"],
        ["真机 robot_server 不发里程计", "SDK 没有里程计数据，SLAM 没有预测", "CommandOdometry：IMU 航向 + 指令速度航位推算"],
        ["摔倒被报成“卡住”（stuck）", "摔倒没有被检测出来",
         "骨盆倾角 > 0.8 rad、骨盆过低或非脚部位触地 = 摔倒 → 仿真松开 walk-assist 并急停；导航报 “the robot fell”"],
        ["周期性出现 “policy output not finite”", "机器人被卡住时，策略自己未裁剪的动作发散", "|action| > 50 时重置一次策略"],
        ["面包 / 奶酪待不住冰箱", "家具是实心的",
         "家具改成空心：面包 / 奶酪留在冰箱里；ground truth 报告物体放在 / 放进哪张桌子或家具"],
        ["停下就重测，头部相机还在晃", "settle() 没有静止读数也会返回", "settle() 必须拿到一次静止读数"],
        ["正对桌沿的靠近点被挡住", "往导航地图里盖桌子时差一格（off-by-one）", "修正；桌角处也能正对靠近"],
        ["苹果被没看到的香蕉顶翻", "放置前没看台面", "放置前先看桌子，放置点避开已有物体"],
        ["倒下的苹果检测不到", "YOLO11m 只在 16 个视角中的 8 个看到它", "检测失败时从另一侧再看一次"],
    ], [
        ["The robot walked into tables", "2-D lidar beams passing over a table top carve its footprint free",
         "navigator.obstacle_map stamps the semantic map's tables / fixtures; path_margin_m 0.12; square-to-edge "
         "approach (_square_to_edge)"],
        ["Banana located 7.2 cm off", "the box mask is mostly table top, pulling the centroid onto the table",
         "lift's remove_support drops the bottom support layer → 1.0 cm"],
        ["Apple knocked off the 0.9 m kitchen table", "the carried hand hit the edge; the arm's sweep after release "
         "dragged it off", "raised carry over high tops; place_reach grows with the top's height; lift after release; "
         "fell-off detection"],
        ["SimServer.stop segfault on macOS", "GL contexts are thread-bound, but the renderers were closed on another "
         "thread", "the loop thread owns the renderers: render_view is queued to _loop, stop waits for the loop thread "
         "to close the robot"],
        ["The real robot server published no odometry", "the SDK has no odometry, so SLAM had no prediction",
         "CommandOdometry: IMU heading + commanded-velocity dead reckoning"],
        ["Falls reported as “stuck”", "falls were not detected", "pelvis tilt > 0.8 rad, a low pelvis or a non-foot "
         "body on the floor = a fall → the sim releases the walk-assist and e-stops; navigation fails with “the robot "
         "fell”"],
        ["A recurring “policy output not finite”", "while the robot was pinned, the policy's own unclipped action "
         "diverged", "reset the policy once |action| > 50"],
        ["Bread / cheese did not stay in the fridge", "fixtures were solid", "fixtures are hollow (bread / cheese stay "
         "in the fridge); ground truth names the table / fixture an object rests on or in"],
        ["Re-detecting while the head camera still swayed", "settle() could return without a still reading",
         "settle() now needs a still reading"],
        ["Square approaches blocked", "an off-by-one when stamping tables into the nav map", "fixed; square approach "
         "at table corners too"],
        ["An unseen banana tipped the apple off", "the robot placed without looking at the table", "it looks at the "
         "table first and places clear of what is there"],
        ["A tipped-over apple was not detected", "YOLO11m saw it from only 8 of 16 viewpoints", "a second look from "
         "another side after a miss"],
    ])
    tests_col = ["`test_navigator_clearance.py`\n`test_approach_surface.py`", "`test_lift_support.py`",
                 "`test_place_over_high_tops.py`\n`test_place_high_top_tools.py`",
                 "`test_sim_server_view.py`\n`test_sim_server_loop.py`", "`test_odometry.py`",
                 "`test_fall_detection.py`\n`test_navigator_halt.py`", "`test_leg_divergence.py`",
                 "`test_hollow_fixtures.py`\n`test_mujoco_physics.py`", "`test_robot_tools_motion.py`",
                 "`test_approach_cell_margin.py`", "`test_place_look_at_surface.py`", "`test_visit_surfaces_two_sides.py`"]
    for f in tests_col:
        for name in re.findall(r"`([^`]+)`", f):
            resolve(name)
    rows = [[*row, tc] for row, tc in zip(fixes, tests_col)]
    for k, part in enumerate((rows[:6], rows[6:]), 1):
        s = d.slide(T(f"本轮修复的关键问题（由录像发现）{k}/2", f"Key fixes found by the videos {k}/2"),
                    T("现象 → 根因 → 修复 → 防回归测试", "symptom → root cause → fix → regression test"), T("修复", "fixes"))
        tbl(s, 0.35, 1.25, 12.6, [T(["现象", "根因", "修复", "测试"], ["Symptom", "Root cause", "Fix", "Tests"])] + part,
            [2.1, 3.15, 4.15, 3.2], 11.5, row_h=0.72)

    # ---------------------------------------------------------------- limits
    e_mean, e_max = find("xlerobot", "E", r"SLAM error mean ([\d.]+) cm max ([\d.]+) cm")
    b_mean, b_max = re.search(r"SLAM error mean ([\d.]+) cm max ([\d.]+) cm", BATCH_E[1]).groups()
    limits = [
        (T("已知限制 / 真机注意事项 ①：G1", "Known limits / real-robot cautions 1: G1"),
         T("上真机前要确认或补上的事项", "what to confirm or add before the real robot"),
         T([("激光雷达安装位姿", "倒装、1.25 m（slam 实验 real.yaml 的 mount）是凭记忆写的，未实测；roll 错会镜像扫描"),
            ("站立", "自定义 loco 模式没有柔和起立：上真机用吊架（gantry）"),
            ("Isaac Lab", "代码在这台 Mac 上从未运行；需要 NVIDIA 机器：\nSIM_EXP=isaac_g1 docker compose -f "
             "workstation/docker/compose.yaml up -d isaaclab"),
            ("长条物体", "香蕉这类物体：夹爪还不会转到物体主轴方向"),
            ("部署脚本还没在 G1 上跑过", "deploy_g1.sh、check_g1.sh、setup_robot.sh --extra real 写的时候 G1 不在线，"
             "只检查了语法和拷贝逻辑；关节遥操作页只在 MuJoCo 里验证过")],
           [("Lidar mount", "upside down at 1.25 m (the mount in slam exp real.yaml) is from memory, not measured; a "
             "wrong roll mirrors the scan"),
            ("Standing up", "the custom loco mode has no gentle stand-up: use the gantry on the real robot"),
            ("Isaac Lab", "never run on this Mac; needs an NVIDIA machine:\nSIM_EXP=isaac_g1 docker compose -f "
             "workstation/docker/compose.yaml up -d isaaclab"),
            ("Long objects", "banana-like objects: the gripper is not yet rotated to the object's axis"),
            ("Deployment not yet run on a G1", "deploy_g1.sh, check_g1.sh and setup_robot.sh --extra real were "
             "written while the G1 was offline (only the syntax and the copy logic checked); the joint teleop page "
             "was verified in MuJoCo only")]),
         ("red", "red", "orange", "orange", "yellow")),
        (T("已知限制 / 真机注意事项 ②：XLeRobot", "Known limits / real-robot cautions 2: XLeRobot"),
         T("2026-10-26 真机会话与最终仿真批次里发现的问题", "what the real session and the final simulation batch "
           "(2026-10-26) showed"),
         T([("真机没有深度", "相机只有 RGB：感知只给方位、给不了 3-D，所以 G 失败、B 没有抓取；D / E / J 需要深度头部"
             "相机（仿真里就是）或 2-D 激光雷达"),
            ("轮式里程计多报转角", "多报约 25–35%：机主的 base.py 用的是 LeKiwi 默认底盘半径 0.125 m；信任里程计"
             "（和基于它的围栏）之前先量轮子与底盘半径"),
            ("Wi-Fi 延迟", "三路相机流挤占指令（往返均值 122 ms、最大 408 ms、间隔最长 2.7 s；第一次 +30° 转到 "
             "+46.6°）：robot_server 要跑在 Jetson 上，只让 g1link 走 Wi-Fi"),
            ("左臂总线偶发丢包", "左臂总线（与头部共用）在 host 启动时，舵机 5 / 6 偶尔通信失败：检查线缆"),
            ("头部相机视场", "水平视场约 85°（camera_hfov_deg），由头部俯仰时的图像位移估出，没用标定板；"
             "做 3-D 之前先标定"),
            ("仿真 E：SLAM 精度", f"深度扇区只有约 56°、没有回环：批次地图上均值 {b_mean} cm、最大 {b_max} cm"
             f"（限 15 cm，FAIL），D + E 复跑 {e_mean} / {e_max} cm 通过：3 张图里 2 张过，需要回环")],
           [("No depth on the real robot", "RGB cameras only: perception gives a bearing, not 3-D, so G fails and B "
             "did not grasp; D / E / J need a depth head camera (as in the simulator) or a 2-D lidar"),
            ("Wheel odometry over-reports turns", "by about 25–35%: the owner's base.py uses LeKiwi's default "
             "0.125 m base radius; measure the wheel and base radius before trusting odometry (and the geofence on it)"),
            ("Wi-Fi latency", "the three camera streams starved the commands (round trip avg 122 ms, max 408 ms, "
             "gaps up to 2.7 s; the first +30° turn went to +46.6°): robot_server runs on the Jetson, only g1link "
             "crosses the Wi-Fi"),
            ("Left-arm bus drops", "the left-arm bus (shared with the head) had intermittent comm drops on servo "
             "ids 5 / 6 at host start: check the cable"),
            ("Head camera field of view", "about 85° horizontal (camera_hfov_deg), estimated from the image shift "
             "while tilting the head, without a calibration target: calibrate before any 3-D use"),
            ("Simulated E: SLAM accuracy", f"a ~56° depth wedge and no loop closure: on the batch's map mean "
             f"{b_mean} cm, max {b_max} cm (limit 15 cm, FAIL); the D + E re-run passed at {e_mean} / {e_max} cm: "
             "2 of 3 maps pass; it needs loop closure")]),
         ("red", "red", "orange", "orange", "yellow", "yellow")),
    ]
    for title, sub, items, colors in limits:
        s = d.slide(title, sub, T("限制", "limits"))
        for i, ((a, b), col) in enumerate(zip(items, colors)):
            x, y = 0.35 + (i % 2) * 6.35, 1.3 + (i // 2) * 1.85
            w = 12.5 if i == len(items) - 1 and i % 2 == 0 else 6.15  # an odd last box spans the row
            box(s, x, y, w, 1.6, f"{a}\n{b}", col, 15, align=PP_ALIGN.LEFT)

    # ---------------------------------------------------------------- appendix
    s = d.slide(T("附录：录像清单 ①：G1", "Appendix: recordings 1: G1"),
                T("data_out/videos/*.mp4（1280×916）→ 嵌入副本 docs/slides/media/*.mp4（960 px、H.264 CRF 28、无音轨）",
                  "data_out/videos/*.mp4 (1280×916) → embedded copies docs/slides/media/*.mp4 (960 px, H.264 CRF 28, "
                  "no audio)"), T("附录", "appendix"))
    rows = [T(["视频", "任务", "时长", "帧率", "原始", "嵌入副本", "嵌入页"],
              ["Video", "Task", "Length", "Frame rate", "Original", "Embedded", "Slides"])]
    names = {t["id"]: t["name"] for t in task_list} | {"I2": xlerobot_i2()["name"]}
    for v in G1_VIDEOS:
        mp4, _ = media(v)
        rows.append([f"`{v}.mp4`", names[v], f"{VIDEO_LEN[v]:.1f} s", f"{fps(VIDEOS / f'{v}.mp4'):g} fps",
                     f"{(VIDEOS / f'{v}.mp4').stat().st_size / 1e6:.1f} MB",
                     f"{mp4.stat().st_size / 1e6:.1f} MB", ", ".join(map(str, VIDEO_SLIDES[v]))])
    table(s, 0.35, 1.25, 9.0, rows, [1.05, 2.25, 1.0, 1.0, 1.15, 1.3, 1.25], 11, row_h=0.4)
    bullets(s, 9.6, 1.3, 3.35, 5.6, T([
        "D 视频是 2 倍速（录像 speed=2）",
        "重新录制后再跑本脚本：比原视频旧的副本会自动重编码",
        f"录制：`{REC} <T>`",
        "封面帧：data_out/videos/frames/<T>.png",
    ], [
        "the D video is 2x speed (recorded with speed=2)",
        "after re-recording, rerun this script: copies older than their video are re-encoded",
        f"record: `{REC} <T>`",
        "poster frames: data_out/videos/frames/<T>.png",
    ]), 12, gap=4)

    s = d.slide(T("附录：录像清单 ②：XLeRobot", "Appendix: recordings 2: XLeRobot"),
                T(f"仿真副本 {XLE_W} px 宽；真机副本只截右半边（头部相机 + 状态，640 × 720）；H.264 CRF 28、无音轨",
                  f"sim copies {XLE_W} px wide; real copies cut to the right half (head camera + status, 640 × 720); "
                  "H.264 CRF 28, no audio"), T("附录", "appendix"))
    real_names = {r["id"]: r["name"] for r in real_tasks()}
    for k, (head, vids) in enumerate(((T("仿真 record_task.py --robot xlerobot", "Simulation: record_task.py --robot "
                                         "xlerobot"), [(f"xlerobot_{t}", f"{t} {names[t]}") for t in XLE_TASKS]),
                                      (T("真机 record_real_task.py", "Real robot: record_real_task.py"),
                                       [(f"xlerobot_real_{t}", real_names[t]) for t in REAL_VIDEOS]))):
        x = 0.35 + k * 6.35
        text(s, x, 1.1, 6.25, 0.3, head, 11, NAVY, bold=True)
        rows = [T(["视频", "任务", "时长", "原始", "嵌入", "页"], ["Video", "Task", "Length", "Orig.", "Emb.", "Slide"])]
        for v, name in vids:
            mp4, _ = xle_media(v)
            rows.append([f"`{v}.mp4`", name, f"{VIDEO_LEN[v]:.0f} s", mb(VIDEOS / f"{v}.mp4"), mb(mp4),
                         ", ".join(map(str, VIDEO_SLIDES[v]))])
        table(s, x, 1.42, 6.25, rows, T([2.05, 1.8, 0.55, 0.7, 0.7, 0.45], [2.05, 1.8, 0.55, 0.7, 0.7, 0.45]), 9,
              row_h=0.3)
    bullets(s, 0.35, 5.6, 12.6, 1.35, T([
        "xlerobot_D.mp4 是 2 倍速（16 fps）；其余仿真录像 8 fps，真机 4 fps",
        "封面帧存成 JPEG（docs/slides/media/xlerobot_*.jpg）：仿真取自 data_out/videos/frames/xlerobot_<T>.png，真机取自截取后的副本",
        "真机录制：`workstation/workstation/core/scripts/record_real_task.py --host 192.168.1.71 --port 7400 <T>`",
    ], [
        "xlerobot_D.mp4 is 2x speed (16 fps); the other simulation videos are 8 fps, the real ones 4 fps",
        "posters as JPEG (docs/slides/media/xlerobot_*.jpg): simulation from data_out/videos/frames/xlerobot_<T>.png, "
        "real ones from the cut copy",
        "real recordings: `workstation/workstation/core/scripts/record_real_task.py --host 192.168.1.71 --port 7400 <T>`",
    ]), 11, gap=3)
    d.cover(T("谢谢", "Thank you"), T("问题与讨论", "Questions and discussion"),
            f"docs/slides/build_sim_tasks_slides.py  ·  {DATE}")
    return d


def write(lang: str) -> Path:
    set_lang(lang)
    deck = build()
    if WRAPS:
        raise SystemExit(f"[{lang}] code lines that would wrap:\n" + "\n".join(WRAPS))
    if lang == "zh":
        cjk_fonts(deck.prs)
    else:
        no_cjk(deck.prs)
    path = OUT / DECKS[lang]
    deck.save(path)
    print(f"wrote {path} ({deck.n} slides, {path.stat().st_size / 1e6:.1f} MB)")
    for b in BULLET_WRAPS:
        print(f"[{lang}] two-line bullet", b)
    print(f"[{lang}] videos:", dict(VIDEO_SLIDES))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", choices=["zh", "en", "all"], default="all")
    a = ap.parse_args()
    for lang in (("zh", "en") if a.lang == "all" else (a.lang,)):
        write(lang)
    print("tests:", {x: [suite_total(x, c) for c in (1, 2, 0)] for x in SUITES}, "files", len(COUNTS))
    collected = {x: suite_total(x, 2) for x in SUITES} | {"total": sum(suite_total(x, 2) for x in SUITES)}
    if any(collected[k] != SUITE_RUN[k] for k in collected):
        print("note: collected counts differ from the recorded full-suite run SUITE_RUN:", collected)
