"""Headless PyBullet replay and MP4 export for the three course tasks."""

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pybullet as p
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .advanced.metrics import TRACKING_TOLERANCE_CM, mean_after_2s_cm, tracking_success
from .basic.env import PIDPolicy
from .common import TEST, read_rows

SIZE = (1280, 720)
VIEW = (768, 512)
INK, PANEL, LINE = "#0C1D30", "#152D44", "#33516A"
WHITE, MUTED, MINT, GOLD = "#F4F8FC", "#ADBED0", "#60E5C1", "#FFBD70"
CJK = next((f.fname for name in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC",
                                 "Microsoft YaHei", "Arial Unicode MS")
            for f in font_manager.fontManager.ttflist if f.name == name), None)


def tr(zh, en):
    return zh if CJK else en


@lru_cache(None)
def font(size, chinese):
    if chinese:
        return ImageFont.truetype(CJK, size)
    prop = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if size >= 22 else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def text(draw, x, y, value, size=20, color=WHITE, anchor="lm"):
    chinese = bool(CJK and any(ord(c) > 255 for c in value))
    draw.text((x, y), value, fill=color, font=font(size, chinese), anchor=anchor,
              stroke_width=int(chinese and size >= 28))


def video_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path, help="experiment directory")
    parser.add_argument("--video-dir", type=Path, help="destination (default: experiment directory)")
    parser.add_argument("--seed", type=int, default=11, help="training seed")
    parser.add_argument("--fps", type=int, choices=(15, 30), default=30)
    return parser


def comparison_args(description):
    """The basic and advanced videos compare three controllers on two starts."""
    parser = video_parser(description)
    parser.add_argument("--ppo", type=Path, help="pure PPO experiment (default: best validation result)")
    parser.add_argument("--episodes", nargs=2, type=int, default=[2000, 3000])
    args = parser.parse_args()
    if len(set(args.episodes)) != 2 or not set(args.episodes).issubset(TEST):
        parser.error("--episodes must select two distinct test starts")
    return args


def select_ppo(root, seed, prefix, rank):
    """Use the task's validation ranking without looking at the test episodes."""
    candidates = {}
    for parent in (root, root / "ablation"):
        for directory in parent.glob(f"{prefix}_ppo*"):
            run = directory / f"seed_{seed}"
            if not all((run / f).is_file() for f in ("best_model.zip", "best_validation.json", "config.json")):
                continue
            config = json.loads((run / "config.json").read_text())
            if config.get("source_model") or config.get("bc") or config.get("pid_warm_start"):
                continue
            candidates[directory] = rank(json.loads((run / "best_validation.json").read_text()))
    if not candidates:
        raise FileNotFoundError(f"No pure PPO run for {prefix} seed {seed} under {root}. Specify --ppo.")
    return min(candidates, key=candidates.get)


@dataclass
class Clip:
    env: object
    policy: object
    label: str
    episode: int
    scenario: str = ""
    path: str = ""
    scores: Path | None = None
    trace: Path | None = None
    xyz_mae_m: float | None = field(default=None, init=False)
    height_mae_m: float | None = field(default=None, init=False)
    peak_distance_m: float | None = field(default=None, init=False)

    @property
    def basic(self):
        return not self.path and not self.scenario

    @property
    def scene(self):
        if self.path:
            return tr("圆形", "Circle") if self.path == "circle" else tr("8 字", "Figure eight")
        return self.scenario or tr(f"初值 {self.episode}", f"Start {self.episode}")


def verify(clip, xyz, ref, steps, score):
    """Match an evaluated episode by key, never by its row number alone."""
    if clip.scores is None:
        return
    if not clip.scores.exists():
        print(f"No evaluation at {clip.scores}, skipping replay verification.", flush=True)
        return
    for index, row in enumerate(read_rows(clip.scores)):
        if int(row["episode_seed"]) != clip.episode or row.get("path", "") != clip.path:
            continue
        metric = "iae_ms" if clip.path else "steady_xyz_mae_m"
        if int(row["steps"]) != steps or not np.isclose(score, float(row[metric]), atol=1e-6, rtol=0):
            raise ValueError(f"Replay disagrees with {clip.scores} at episode {clip.episode}")
        if not clip.path and not np.isclose(clip.height_mae_m, float(row["steady_z_mae_m"]), atol=1e-6, rtol=0):
            raise ValueError(f"Height MAE disagrees with {clip.scores} at episode {clip.episode}")
        if clip.scenario and not np.isclose(clip.peak_distance_m, float(row["max_tail_distance_m"]), atol=1e-6, rtol=0):
            raise ValueError(f"Peak distance disagrees with {clip.scores} at episode {clip.episode}")
        if clip.trace:
            with np.load(clip.trace) as data:
                if clip.path:
                    saved, replay = data["xyz_ref"][index], np.c_[xyz, ref]
                else:
                    saved, replay = data["errors"][index], xyz - ref
                np.testing.assert_allclose(replay, saved, atol=1e-5, rtol=0, err_msg=str(clip.trace))
        return
    raise ValueError(f"Missing episode {clip.episode} in {clip.scores}")


def camera(clip, ref, xyz, step):
    """Project the measured flight and target with the same matrices as TinyRenderer."""
    w, h = VIEW
    if clip.path:
        center, distance, yaw, pitch = [0, 0, 1], 1.78, 0, -53
    else:
        offset = xyz[0] - ref[0]
        center = (ref[0] + xyz[0])/2
        # Leave room above the target for the pure PPO policy's initial overshoot.
        vertical_span = abs(offset[2]) * (2.25 if clip.basic else 1.85)
        distance = max(.74 if clip.scenario else .58, vertical_span + .12, np.linalg.norm(offset[:2])*1.8)
        yaw, pitch = np.degrees(np.arctan2(offset[1], offset[0])), -32
    view = p.computeViewMatrixFromYawPitchRoll(center, distance, yaw, pitch, 0, 2)
    proj = p.computeProjectionMatrixFOV(48, w / h, .02, 10)
    pixels = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER,
                              physicsClientId=clip.env.CLIENT)[2]
    img = Image.fromarray(np.asarray(pixels, dtype=np.uint8).reshape(h, w, 4)).convert("RGB")
    draw = ImageDraw.Draw(img)
    matrix = np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T

    def project(points):
        z = np.c_[points, np.ones(len(points))] @ matrix.T
        return list(map(tuple, ((z[:, :2] / z[:, 3:]) * [w/2, -h/2] + [w/2, h/2]).astype(int)))

    target = project(ref)
    if clip.path:
        for i in range(0, len(ref)-1, 6):
            draw.line(target[i:i+4], fill="#C15615", width=3)
    x, y = target[step]
    if not clip.path:
        # The vertical guide and crosshair stay fixed in world coordinates.
        draw.line((x, y+10, x, h), "#CB6929", 1)
        draw.line((x-17, y, x+17, y), "#CB6929", 2)
        draw.line((x, y-17, x, y+17), "#CB6929", 2)
    draw.ellipse((x-10, y-10, x+10, y+10), outline="#D65F12", width=3)
    path = project(xyz)
    draw.line(path, fill="#007463", width=3)
    x, y = path[-1]
    draw.ellipse((x-4, y-4, x+4, y+4), fill="#007463", outline="white", width=1)
    return img


def tracking_chart(draw, xyz, ref, step):
    text(draw, 860, 160, tr("水平轨迹", "Horizontal flight"), 24)
    text(draw, 1212, 160, tr("每格 250 mm", "250 mm / grid"), 17, MUTED, "rm")
    for offset in range(-120, 121, 60):
        draw.line((902, 328+offset, 1170, 328+offset), LINE)
        draw.line((1036+offset, 194, 1036+offset, 462), LINE)
    for points, color in ((ref, GOLD), (xyz, MINT)):
        xy = list(map(tuple, (points[:, :2] * [240, -240] + [1036, 328]).astype(int)))
        draw.line(xy, color, 3)
        x, y = xy[step]
        draw.ellipse((x-6, y-6, x+6, y+6), fill=color, outline=INK)


def hover_chart(draw, error_mm, horizon, hz, detail):
    """Draw live distance or steady-state detail inside the common right panel."""
    distances = np.linalg.norm(error_mm, axis=1)
    left, right, top = 910, 1208, 207
    if detail:
        title = tr("末 2 秒放大图", "Final 2 seconds")
        steps = 2 * hz
        distances = distances[-steps-1:]
        limit = max(5, 5*np.ceil(distances.max()/5))
        marks = (0, 100 if limit > 115 else limit/2, limit)
        bottom = 333
    else:
        title = tr("到目标的距离", "Target distance")
        steps = horizon
        limit = max(200, 100*np.ceil(distances.max()/100))
        marks = range(0, int(limit)+1, 100) if limit <= 500 else (0, 100, limit)
        bottom = 407
        draw.rectangle((left + (right-left)*.75, top, right, bottom), fill="#214754")
    text(draw, 860, 160, title, 24)
    text(draw, 1212, 160, "mm", 18, MUTED, "rm")
    for mark in marks:
        y = bottom - mark / limit * (bottom-top)
        text(draw, left-12, y, f"{mark:g}", 16, MUTED, "rm")
        draw.line((left, y, right, y), GOLD if mark == 100 else LINE, 2)
    for i in range(5):
        sec = (horizon - steps + i*steps/4) / hz
        text(draw, left + i*(right-left)/4, bottom+21, f"{sec:g}s", 15, MUTED, "mm")
    points = [(left + i*(right-left)/steps, bottom-e/limit*(bottom-top))
              for i, e in enumerate(distances)]
    draw.line(points, MINT, 3)
    x, y = points[-1]
    draw.ellipse((x-5, y-5, x+5, y+5), fill=MINT)

    if detail:
        # The sample at 6 s anchors the curve. Metrics use the next 60 samples.
        mae = np.abs(error_mm[-steps:]).mean(axis=0)
        text(draw, 860, 385, tr("各轴平均绝对误差", "Mean absolute error per axis"), 16, MUTED)
        for i, value in enumerate(mae):
            y = 411 + i*32
            text(draw, 860, y, "XYZ"[i], 17)
            draw.line((891, y, 1065, y), LINE, 8)
            draw.line((891, y, 891+174*value/limit, y), MINT, 8)
            text(draw, 1212, y, f"{value:.3f} mm", 17, WHITE, "rm")
        return ("XYZ MAE", f"{mae.mean():.3f} mm",
                tr("距离峰值", "Peak distance"), f"{distances[1:].max():.3f} mm")

    text(draw, 860, 466, tr("末 2 秒须保持在 100 mm 以内", "Final 2 s must stay within 100 mm"), 17, GOLD)
    return (tr("三维误差", "3D error"), f"{distances[-1]:.3f} mm",
            tr("高度偏差", "Height offset"), f"{error_mm[-1, 2]:+.3f} mm")


def flight_frame(clip, title, index, count, seed, ref, xyz, failed_at, *, detail=False):
    """Use the same camera viewport, plot area and metric rows across tasks."""
    step, horizon = len(xyz)-1, len(ref)-1
    hz = clip.env.CTRL_FREQ
    seconds = step / hz
    error = xyz - ref[:step+1]
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    method = clip.label if clip.basic else f"{clip.scene}    /    {clip.label}"
    text(draw, 36, 33, title, 20, MINT)
    text(draw, 36, 79, method, 34)
    text(draw, 1244, 38, f"{index:02d}   /   {count:02d}", 19, MUTED, "rm")
    text(draw, 1244, 80, f"{seconds:4.2f}  /  {horizon/hz:.2f} s", 26, WHITE, "rm")
    img.paste(camera(clip, ref, xyz, step), (36, 120))
    draw.rounded_rectangle((828, 120, 1244, 632), 16, fill=PANEL)
    if clip.path:
        text(draw, 990, 80, "1.0x", 19, GOLD, "rm")
        tracking_chart(draw, xyz, ref, step)
        distances = np.linalg.norm(error, axis=1) * 1000
        label1, value1 = tr("三维误差", "3D error"), f"{distances[-1]:.3f} mm"
        label2, value2 = "IAE", f"{distances[1:].sum()/hz:.3f} mm·s"
    else:
        rate = tr("回合结束", "End") if detail else ("0.5x" if seconds <= 2 else "1.0x")
        text(draw, 990, 80, rate, 19, GOLD, "rm")
        label1, value1, label2, value2 = hover_chart(draw, error*1000, horizon, hz, detail)
    draw.line((858, 495, 1214, 495), LINE, 2)
    text(draw, 860, 533, label1, 20, MUTED)
    text(draw, 1212, 533, value1, 26, MINT, "rm")
    text(draw, 860, 589, label2, 20, MUTED)
    text(draw, 1212, 589, value2, 26, WHITE, "rm")
    draw.line((36, 648, 1244, 648), LINE, 4)
    draw.line((36, 648, 36+int(1208*step/horizon), 648), MINT, 4)
    info = tr("橙色为目标，绿色为实际航迹", "Orange target   /   Green flight path")
    if clip.scenario:
        c = clip.env.conditions
        info = tr("橙圈为目标，绿线为航迹", "Orange target, green path")
        info += "   /   " + tr("质量", "Mass") + f"  {c['mass_kg']*1000:.2f} g"
        info += "   /   " + tr("基础风力", "Base wind") + f"  {c['wind_n']*1000:.2f} mN"
    text(draw, 36, 682, info, 19)
    train_seed = "—" if isinstance(clip.policy, PIDPolicy) else seed
    footer = f"TEST SEED   {clip.episode}      /      TRAIN SEED   {train_seed}      /      {hz} Hz"
    text(draw, 1244, 682, footer, 17, MUTED, "rm")
    if failed_at:
        draw.rectangle((36, 570, 804, 632), fill=INK)
        msg = tr("提前终止，保持末位置", "Terminated, last position held")
        text(draw, 60, 600, f"{failed_at/hz:.2f} s     {msg}", 22, GOLD)
    return img


def render_hover(args, title, number, count, clip, write):
    hz = clip.env.CTRL_FREQ

    def emit(ref, xyz, failed_at):
        step = len(xyz)-1
        if step > 2*hz and step % (hz // args.fps):
            return
        frame = flight_frame(clip, title, number, count, args.seed, ref, xyz, failed_at)
        repeats = 2*args.fps//hz if step <= 2*hz else 1
        write(frame, repeats, number == 1 and step == hz//2)
        if step == len(ref)-1:
            detail = flight_frame(clip, title, number, count, args.seed, ref, xyz, failed_at, detail=True)
            write(detail, 3*args.fps)

    return replay(clip, hz, emit)


def replay(clip, fps, emit):
    env, policy = clip.env, clip.policy
    horizon = env.CTRL_FREQ * env.EPISODE_LEN_SEC
    obs, _ = env.reset(seed=clip.episode, options={"path": clip.path} if clip.path else None)
    if isinstance(policy, PIDPolicy):
        policy.reset()
    if clip.path:
        ref = env.tables[clip.path][(env.start + np.arange(horizon+1)) % horizon, :3]
    else:
        ref = np.tile(env.TARGET_POS, (horizon+1, 1))
    xyz = np.empty_like(ref, dtype=float)
    xyz[0] = env.pos[0]
    failed_at = None
    for step in range(1, horizon+1):
        if failed_at is None:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, failed, _, _ = env.step(action)
            if failed:
                failed_at = step
        xyz[step] = env.pos[0]
        if step % (env.CTRL_FREQ // fps) == 0:
            emit(ref, xyz[:step+1], failed_at)
    err = xyz - ref
    if clip.path:
        # Use the same post-step samples as the tracking integral.
        clip.xyz_mae_m = float(np.abs(err[1:]).mean())
        clip.height_mae_m = float(np.abs(err[1:, 2]).mean())
        distance = np.linalg.norm(err[1:], axis=1)
        score = distance.sum() / env.CTRL_FREQ
        after_2s_cm = mean_after_2s_cm(distance, env.CTRL_FREQ)
        passed = tracking_success(failed_at is not None, failed_at or horizon, after_2s_cm, horizon=horizon)
    else:
        tail = err[-2*env.CTRL_FREQ:]
        score = np.abs(tail).mean()
        clip.height_mae_m = float(np.abs(tail[:, 2]).mean())
        clip.peak_distance_m = float(np.linalg.norm(tail, axis=1).max())
        passed = failed_at is None and clip.peak_distance_m <= .10
    verify(clip, xyz, ref, failed_at or horizon, score)
    return score, passed


def summary(title, clips, scores):
    """Rank each scenario and test seed by unrounded XYZ MAE."""
    tracking = bool(clips[0].path)
    challenge = bool(clips[0].scenario)
    groups = {}
    for clip, (score, passed) in zip(clips, scores, strict=True):
        xyz_mae = clip.xyz_mae_m if tracking else score
        extra = clip.peak_distance_m if challenge else score
        groups.setdefault((clip.scenario, clip.episode), []).append((xyz_mae, clip.height_mae_m, clip.label, extra, passed))
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    text(draw, 48, 36, title, 20, MINT)
    heading = tr("回放结果", "Replay results")
    if tracking:
        heading += "    /    " + clips[0].scene
        window = tr("全程 8 秒", "Full 8 s") + "    /    MAE (mm)    /    IAE (mm·s)"
    else:
        window = tr("末 2 秒平均绝对误差", "Final 2 s mean absolute error") + "    /    mm"
    text(draw, 48, 88, heading, 38)
    text(draw, 1230, 90, window, 21, MUTED, "rm")
    xyz_x, height_x = (851, 1194) if clips[0].basic else (721, 953)
    method_x = 410 if challenge else 363
    colors = ("#FFDA74", "#A6D5FF", "#E69F79")
    for group, ((scenario, episode), rows) in enumerate(groups.items()):
        top = 151 + group*255
        group_name = f"TEST SEED   {episode}"
        if tracking:
            group_name = f"{clips[0].scene}   /   TEST SEED {episode}"
        elif challenge:
            group_name = f"{scenario}   /   TEST SEED {episode}"
        text(draw, 60, top, group_name, 22 if clips[0].basic else 19, MINT)
        text(draw, method_x, top, tr("方法", "Method"), 19, MUTED)
        text(draw, xyz_x, top, "XYZ MAE", 20, MUTED, "rm")
        text(draw, height_x, top, tr("高度 MAE", "Height MAE"), 20, MUTED, "rm")
        if tracking:
            text(draw, 1194, top, "IAE", 20, MUTED, "rm")
        elif challenge:
            text(draw, 1194, top, tr("距离峰值", "Peak distance"), 20, MUTED, "rm")
        for rank, (xyz, height, label, extra, passed) in enumerate(sorted(rows), 1):
            y = top + 57 + (rank-1)*62
            color = colors[rank-1]
            winner = rank == 1
            draw.rounded_rectangle((48, y-28, 1232, y+28), 10,
                                   fill="#373729" if winner else PANEL, outline=color if winner else None, width=2)
            draw.rounded_rectangle((71, y-19, 120, y+19), 8, fill=color)
            text(draw, 96, y, str(rank), 24, INK, "mm")
            if tracking:
                status = tr("达标", "Pass") if passed else tr("未达标", "Miss")
                text(draw, 165, y, status, 21, MINT if passed else GOLD)
            size = 28 if winner else 23
            text(draw, method_x, y, label, size, color)
            text(draw, xyz_x, y, f"{1000*xyz:.3f}", size, color if winner else WHITE, "rm")
            text(draw, height_x, y, f"{1000*height:.3f}", size, WHITE, "rm")
            if tracking or challenge:
                text(draw, 1194, y, f"{1000*extra:.3f}", size, WHITE, "rm")
    note = tr("每个测试种子按 XYZ MAE 从小到大排名。", "Ranked by lowest XYZ MAE within each test seed.")
    if challenge:
        note = tr("各场景按 XYZ MAE 从小到大排名。末 2 秒的距离峰值上限为 100 mm。",
                  "Ranked by XYZ MAE per scenario. Peak distance in the last 2 s must stay within 100 mm.")
    if tracking:
        note = tr(f"按 XYZ MAE 排名。达标要求飞满 8 秒，后 6 秒平均三维距离误差 ≤ {TRACKING_TOLERANCE_CM:g} cm。",
                  f"Ranked by XYZ MAE. Pass requires 8 s of flight and mean 3D error ≤ {TRACKING_TOLERANCE_CM:g} cm over the last 6 s.")
    text(draw, 50, 678, note, 19, MUTED)
    return img


def result_pages(title, clips, scores):
    """Keep a trajectory on one page and show up to two disturbance groups per page."""
    paths = {}
    for clip, score in zip(clips, scores, strict=True):
        groups = paths.setdefault(clip.path, {})
        groups.setdefault((clip.scenario, clip.episode), []).append((clip, score))
    for groups in paths.values():
        rows = list(groups.values())
        for start in range(0, len(rows), 2):
            page = [row for group in rows[start:start+2] for row in group]
            page_clips, page_scores = zip(*page)
            yield summary(title, page_clips, page_scores)


def render_movie(args, name, title, clips):
    """Replace final files only after simulation, replay checks and encoding succeed."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg with libx264 support to record the simulation.")
    torch.set_num_threads(1)
    dest = args.video_dir or args.output
    dest.mkdir(parents=True, exist_ok=True)
    video = dest / f"{name}.mp4"
    preview = dest / ("preview.png" if name == "tracking" else f"{name}_preview.png")
    with TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp) / video.name
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "%dx%d" % SIZE, "-framerate", str(args.fps), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "18",
               "-movflags", "+faststart", str(target)]
        scores = []
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            def write(img, repeats=1, save_preview=False):
                if save_preview:
                    img.save(Path(tmp) / preview.name)
                data = img.tobytes()
                for _ in range(repeats):
                    proc.stdin.write(data)

            if clips[0].path:
                for number, clip in enumerate(clips, 1):
                    def emit(ref, xyz, failed_at):
                        img = flight_frame(clip, title, number, len(clips), args.seed, ref, xyz, failed_at)
                        write(img, save_preview=number == 1 and len(xyz)-1 == 5 * clip.env.CTRL_FREQ)

                    scores.append(replay(clip, args.fps, emit))
                    print(clip.scene, clip.label, scores[-1], flush=True)
            else:
                for number, clip in enumerate(clips, 1):
                    scores.append(render_hover(args, title, number, len(clips), clip, write))
                    print(clip.scene, clip.label, scores[-1], flush=True)
            for page in result_pages(title, clips, scores):
                write(page, 6 * args.fps)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        target.replace(video)
        (Path(tmp) / preview.name).replace(preview)
    print(video)
