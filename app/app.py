# -*- coding: utf-8 -*-
"""
情绪放映室 · CINEMOOD —— 中文电影评论情感分析系统
====================================================
Editorial Intelligence 视觉系统（增强版）：
  · 保留 5 套浅色编辑主题，新增「深色放映厅」明暗模式；
  · 新增「自由色调」：用户可自定义主色 / 次色 / 点缀 / 背景（取色器）；
  · 电影氛围：放映光束、漂浮胶片颗粒、场记板自定义光标、开场打板仪式、
    票根结果卡、情感仪表盘、历史海报墙、抽卡示例、提示音与一键复制；
  · 批量分析新增 Altair 置信度散点、情感占比环形图与筛选。

仅做视觉与交互层，推理逻辑完全不变：src/predict.py → 共用 src/preprocess.py。
外观经 query 参数 ?page= &theme= &mode= &task= 持久化，导航链接自动携带。
启动：.venv/Scripts/python.exe -m streamlit run app/app.py --server.headless true
"""

import json
import os
import sys
import io
import re
import random
import datetime

import pandas as pd
import streamlit as st
import altair as alt

# 保证能导入 src/ 下的模块(以 app/app.py 启动时 src 不在 sys.path)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# ---------- 页面全局配置(隐藏原生侧边栏,导航全部融入页面) ----------
st.set_page_config(
    page_title="情绪放映室 · CINEMOOD", page_icon="🎬",
    layout="wide", initial_sidebar_state="collapsed",
)

# ================== 预设主题库（5 套浅色编辑主题） ==================
# p 主色 / c 次级强调色 / a 暖点缀；bg 与 wash 控制页面底色和氛围色。
THEMES = {
    "electric": {
        "label": "雾蓝编辑", "p": "#38687A", "c": "#6F96A3", "a": "#C77752",
        "bg": "#F4F6F4", "wash": "#DDE9EA",
    },
    "aurora": {
        "label": "纸墨鼠尾草", "p": "#365E4B", "c": "#7B8F70", "a": "#C8734B",
        "bg": "#F6F5F0", "wash": "#E4E9DC",
    },
    "blush": {
        "label": "陶土玫瑰", "p": "#8A554D", "c": "#BC8174", "a": "#B68A48",
        "bg": "#F8F4F1", "wash": "#F0DFD8",
    },
    "amber": {
        "label": "燕麦琥珀", "p": "#745F35", "c": "#A48B58", "a": "#B96546",
        "bg": "#F7F4EC", "wash": "#EEE3C9",
    },
    "lava": {
        "label": "落日橙光", "p": "#9B523C", "c": "#CE8060", "a": "#506C5B",
        "bg": "#FAF5EF", "wash": "#F3DFD0",
    },
}
DEFAULT_THEME = "aurora"
CUSTOM_THEME = "custom"          # 自由色调主题 id
VALID_THEMES = list(THEMES.keys()) + [CUSTOM_THEME]

# 自定义取色的出厂默认值（首次进入自定义时的初始颜色）
CUSTOM_DEFAULT = {
    "p": "#365E4B", "c": "#7B8F70", "a": "#C8734B", "bg": "#F6F5F0",
}


# ================== 颜色工具函数（色板生成用） ==================
def _clamp(v: int) -> int:
    """把通道值限制在 0~255。"""
    return max(0, min(255, round(v)))


def _hex_rgb(hex_color: str):
    """'#RRGGBB' → (r, g, b) 整数三元组。"""
    h = str(hex_color).lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_hex(rgb) -> str:
    """(r, g, b) → '#RRGGBB'。"""
    return "#%02X%02X%02X" % tuple(_clamp(v) for v in rgb)


def _rgba(hex_color: str, alpha: float) -> str:
    """'#RRGGBB' + 透明度 → 'rgba(r,g,b,a)'。"""
    r, g, b = _hex_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


def _mix(hex1: str, hex2: str, t: float) -> str:
    """线性混色：t=0 返回 hex1，t=1 返回 hex2。"""
    a, b = _hex_rgb(hex1), _hex_rgb(hex2)
    return _rgb_hex(tuple(a[i] + (b[i] - a[i]) * t for i in range(3)))


def _lighten(hex_color: str, t: float) -> str:
    """向白色混合 t 比例（提亮）。"""
    return _mix(hex_color, "#FFFFFF", t)


def _darken(hex_color: str, t: float) -> str:
    """向黑色混合 t 比例（压暗）。"""
    return _mix(hex_color, "#000000", t)


def _luminance(hex_color: str) -> float:
    """WCAG 相对亮度（0~1），用于判断底色上该用黑字还是白字。"""
    def _f(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_rgb(hex_color)
    return 0.2126 * _f(r) + 0.7152 * _f(g) + 0.0722 * _f(b)


def _on(hex_color: str) -> str:
    """返回在指定底色上对比度最佳的文字色（亮底→深字，暗底→浅字）。"""
    return "#202723" if _luminance(hex_color) > 0.42 else "#FFFEFA"


# ================== 外观状态（明暗 / 自定义 / 氛围开关） ==================
def init_appearance():
    """从 query 参数恢复外观，并初始化 session_state 默认值（只在首次执行）。

    统一在这里落地，避免各页面各自读取造成不一致。
    """
    # ---- 明暗模式：?mode=light|dark ----
    mode = st.query_params.get("mode", "light")
    if mode not in ("light", "dark"):
        mode = "light"
    st.session_state.setdefault("ui_mode", mode)

    # ---- 自由取色（仅在 custom 主题下生效）----
    st.session_state.setdefault("custom_p", CUSTOM_DEFAULT["p"])
    st.session_state.setdefault("custom_c", CUSTOM_DEFAULT["c"])
    st.session_state.setdefault("custom_a", CUSTOM_DEFAULT["a"])
    st.session_state.setdefault("custom_bg", CUSTOM_DEFAULT["bg"])

    # ---- 氛围与交互开关（默认克制，避免过度动效）----
    st.session_state.setdefault("beam_on", True)    # 放映光束 + 漂浮颗粒
    st.session_state.setdefault("cursor_on", False)  # 场记板自定义光标（默认关）
    st.session_state.setdefault("sound_on", False)  # 完成提示音（默认关）
    st.session_state.setdefault("live_on", False)   # 打字实时预览（默认关）

    # ---- 排版与质感偏好（第三轮新增，全部即时生效）----
    st.session_state.setdefault("font_scale", "标准")      # 字号：紧凑/标准/舒适
    st.session_state.setdefault("font_face", "sans")       # 字体：sans 无衬线 / serif 文艺衬线
    st.session_state.setdefault("radius_style", "圆润")    # 圆角：直角/圆润/胶囊
    st.session_state.setdefault("shadow_mode", "标准")     # 阴影：扁平/标准/悬浮
    st.session_state.setdefault("motion_mode", "全开")     # 动效：全开/减弱/关闭
    st.session_state.setdefault("particle_density", "标准")  # 颗粒密度：稀疏/标准/密集

    # ---- 历史海报墙与会话抽卡 ----
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("drawn_pool", [])


def resolve_palette(theme_id: str, mode: str) -> dict:
    """把「主题 + 明暗模式」解析成一套完整色板（品牌色 + 表面色 + 语义色）。

    品牌色（p/c/a）由主题或自定义取色决定；表面色（卡片/文字/线条/阴影）
    由明暗模式决定，二者解耦，因此同一主色可在浅色与深色下分别落地。
    """
    # ---- 1. 品牌色 ----
    if theme_id == CUSTOM_THEME:
        p = st.session_state["custom_p"]
        c = st.session_state["custom_c"]
        a = st.session_state["custom_a"]
        user_bg = st.session_state["custom_bg"]
    elif theme_id in THEMES:
        p, c, a = THEMES[theme_id]["p"], THEMES[theme_id]["c"], THEMES[theme_id]["a"]
        user_bg = THEMES[theme_id]["bg"]
    else:  # 非法主题回退默认
        p, c, a = THEMES[DEFAULT_THEME]["p"], THEMES[DEFAULT_THEME]["c"], THEMES[DEFAULT_THEME]["a"]
        user_bg = THEMES[DEFAULT_THEME]["bg"]

    # ---- 2. 表面色（按明暗模式分两套）----
    if mode == "dark":
        # 深色放映厅：基底微微泛主色调，营造"被银幕光照亮的暗厅"
        bg = _mix("#101417", p, 0.10)
        wash = _mix("#1B2228", p, 0.20)
        surface = _mix("#171C20", p, 0.07)
        surface2 = _mix("#232B32", p, 0.06)
        card_bg = _rgba(surface, 0.86)
        nav_bg = _rgba(_mix("#14191D", p, 0.08), 0.82)
        input_bg = "rgba(255,255,255,.05)"
        ink, ink2, ink3 = "#ECEFF1", "#AEB6BD", "#7C868E"
        line = "rgba(255,255,255,.09)"
        line_strong = "rgba(255,255,255,.17)"
        shadow_sm = "0 2px 6px rgba(0,0,0,.35), 0 14px 34px rgba(0,0,0,.32)"
        shadow_md = "0 22px 60px rgba(0,0,0,.5)"
        # 深色下的语义色整体提亮，保证暗底可读
        pos, neg = "#5FA984", "#E08A6A"
        level_colors = ["#E07A60", "#E89472", "#9AA3AB", "#74C29C", "#56D6A8"]
    else:
        # 浅色编辑风：沿用纸张质感
        bg = user_bg
        wash = THEMES[theme_id]["wash"] if theme_id in THEMES else _lighten(p, 0.84)
        surface = _mix(bg, "#FFFFFF", 0.62)
        surface2 = _mix(bg, "#000000", 0.055)
        card_bg = _rgba(_mix(bg, "#FFFFFF", 0.7), 0.88)
        nav_bg = _rgba(_mix(bg, "#FFFFFF", 0.8), 0.9)
        input_bg = _rgba("#000000", 0.03)
        ink, ink2, ink3 = "#202723", "#5F6862", "#8A918B"
        line = "rgba(42,57,48,.13)"
        line_strong = "rgba(42,57,48,.22)"
        shadow_sm = "0 2px 5px rgba(38,46,39,.025), 0 12px 30px rgba(38,46,39,.045)"
        shadow_md = "0 18px 50px rgba(38,46,39,.075)"
        pos, neg = "#3F7758", "#BC6A48"
        level_colors = ["#AD4F45", "#BC6A48", "#7B817C", "#4F7B60", "#2F6E62"]

    return {
        "mode": mode, "p": p, "c": c, "a": a, "bg": bg, "wash": wash,
        "surface": surface, "surface2": surface2,
        "card_bg": card_bg, "nav_bg": nav_bg, "input_bg": input_bg,
        "ink": ink, "ink2": ink2, "ink3": ink3,
        "line": line, "line_strong": line_strong,
        "shadow_sm": shadow_sm, "shadow_md": shadow_md,
        "on_p": _on(p),                      # 主色按钮上的文字色
        "p_soft": _rgba(p, 0.09), "p_softer": _rgba(p, 0.055), "p_line": _rgba(p, 0.22),
        "a_soft": _rgba(a, 0.11),
        "pos": pos, "neg": neg, "level_colors": level_colors,
    }


def build_theme_css(pal: dict) -> str:
    """把色板注入统一的 CSS 设计变量（:root），所有组件共享同一套色彩语义。"""
    return f"""
<style>
:root {{
    --accent: {pal["p"]};
    --accent-2: {pal["c"]};
    --warm: {pal["a"]};
    --bg: {pal["bg"]};
    --wash: {pal["wash"]};
    --surface: {pal["surface"]};
    --surface-2: {pal["surface2"]};
    --card-bg: {pal["card_bg"]};
    --nav-bg: {pal["nav_bg"]};
    --input-bg: {pal["input_bg"]};
    --ink: {pal["ink"]};
    --ink-2: {pal["ink2"]};
    --ink-3: {pal["ink3"]};
    --line: {pal["line"]};
    --line-strong: {pal["line_strong"]};
    --shadow-sm: {pal["shadow_sm"]};
    --shadow-md: {pal["shadow_md"]};
    --on-accent: {pal["on_p"]};
    --accent-soft: {pal["p_soft"]};
    --accent-softer: {pal["p_softer"]};
    --accent-line: {pal["p_line"]};
    --warm-soft: {pal["a_soft"]};
    --pos: {pal["pos"]};
    --neg: {pal["neg"]};
    --vc: var(--accent);
}}
/* 主色按钮文字随主色明暗自动取对比色 */
.stButton > button[kind="primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p {{ color: var(--on-accent) !important; }}
</style>
"""


# ================== 排版/质感偏好（第三轮新增） ==================
FONT_SCALES = {"紧凑": 0.92, "标准": 1.0, "舒适": 1.08}
FONT_FACES = {
    "sans": (
        '"Microsoft YaHei UI","PingFang SC","Noto Sans CJK SC","Source Han Sans SC",sans-serif',
        '"Microsoft YaHei UI","PingFang SC","Noto Sans CJK SC",sans-serif',
    ),
    "serif": (
        '"Source Han Serif SC","Noto Serif CJK SC","Songti SC","SimSun",serif',
        '"Source Han Serif SC","Noto Serif CJK SC","Songti SC","SimSun",serif',
    ),
}
RADIUS = {"直角": 8, "圆润": 14, "胶囊": 22}
PARTICLE_COUNT = {"稀疏": 12, "标准": 22, "密集": 36}


def build_prefs_css() -> str:
    """根据 session 中的排版/质感偏好，生成覆盖式 CSS（字号/字体/圆角/阴影/动效）。"""
    s = st.session_state
    fscale = FONT_SCALES.get(s.get("font_scale", "标准"), 1.0)
    body_font, head_font = FONT_FACES.get(s.get("font_face", "sans"), FONT_FACES["sans"])
    radius = RADIUS.get(s.get("radius_style", "圆润"), 14)
    shadow = s.get("shadow_mode", "标准")
    motion = s.get("motion_mode", "全开")

    # 阴影：扁平=去阴影；悬浮=统一用大阴影；标准=不覆盖（沿用各组件默认）
    # .st-emotion-cache-1n187a7 是 Streamlit 1.67 中 st.container(border=True) 的稳定类，
    # 只命中真正可见的卡片，避免给透明布局块加阴影
    card_sel = ".st-emotion-cache-1n187a7"
    if shadow == "扁平":
        shadow_css = (
            f'{card_sel}, .ticket, .bento, [data-testid="stExpander"], '
            '[data-testid="stDataFrame"] { box-shadow: none !important; }'
        )
    elif shadow == "悬浮":
        shadow_css = (
            f'{card_sel}, .ticket, .bento, [data-testid="stExpander"] '
            '{ box-shadow: var(--shadow-md) !important; }'
        )
    else:
        shadow_css = "/* 标准阴影：沿用组件默认 */"

    # 动效：关闭=全部取消；减弱=极短时长且只跑一次；全开=不覆盖
    # 用 :not(#z) 把通配选择器特异性提到 (1,0,0)，以压过组件自带的 !important 过渡
    if motion == "关闭":
        motion_css = (
            '*:not(#z), *:not(#z)::before, *:not(#z)::after '
            '{ animation: none !important; transition: none !important; }'
        )
    elif motion == "减弱":
        motion_css = (
            '*:not(#z), *:not(#z)::before, *:not(#z)::after '
            '{ animation-duration: .001ms !important; animation-iteration-count: 1 !important; '
            'transition-duration: .01ms !important; scroll-behavior: auto !important; }'
        )
    else:
        motion_css = "/* 动效全开 */"

    return f"""
<style>
/* 全局字号：Streamlit 基于 rem，改根字号即可整体缩放文字 */
html {{ font-size: {16 * fscale:.2f}px; }}
:root {{
    --font-body: {body_font};
    --font-head: {head_font};
    --radius: {radius}px;
}}
/* 字体：正文与标题分别落地 */
.stApp, .stMarkdown, p, label, button, input, textarea, .stSelectbox, .stMultiSelect {{
    font-family: var(--font-body);
}}
h1, h2, h3, h4, .brand-txt, .hero-title {{ font-family: var(--font-head) !important; }}
/* 圆角：统一主要容器与交互元素（小圆点/进度条保持圆形，不在此列） */
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stPopoverButton"],
.stDownloadButton > button,
[data-testid="stPopoverBody"],
[data-testid="stTextAreaRootElement"], textarea,
[data-testid="stVerticalBlock"],
[data-testid="stExpander"], [data-testid="stDataFrame"],
.ticket, .bento, .intro-overlay {{
    border-radius: var(--radius) !important;
}}
/* 分段选择器（segmented_control）：轨道与选项跟随明暗主题，覆盖默认深色按钮 */
[data-testid="stButtonGroup"] {{
    background: var(--wash) !important;
    border: 1px solid var(--line) !important;
    padding: 4px !important; gap: 4px !important;
    border-radius: calc(var(--radius) - 4px) !important;
}}
[data-testid="stButtonGroup"] button[role="radio"],
[data-testid="stButtonGroup"] button[role="checkbox"] {{
    background: transparent !important;
    color: var(--ink-2) !important;
    border: none !important; box-shadow: none !important;
    border-radius: calc(var(--radius) - 8px) !important;
    transition: background .15s ease, color .15s ease !important;
}}
[data-testid="stButtonGroup"] button[role="radio"]:hover,
[data-testid="stButtonGroup"] button[role="checkbox"]:hover {{
    background: var(--accent-softer) !important; color: var(--ink) !important;
}}
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"],
[data-testid="stButtonGroup"] button[role="checkbox"][aria-checked="true"] {{
    background: var(--accent) !important;
    color: var(--on-accent) !important;
    box-shadow: var(--shadow-sm) !important;
}}
{shadow_css}
{motion_css}
</style>
"""


# ================== 基础样式（一）：基底 / 导航 / Hero / 卡片 / 输入 ==================
CUSTOM_CSS = """
<style>
/* ===== 页面基底与字体 ===== */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg);
    color: var(--ink);
}
.stApp {
    font-family: "Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", sans-serif;
    background-image:
        radial-gradient(circle at 92% 3%, var(--wash) 0, transparent 28rem),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='.025'/%3E%3C/svg%3E");
}
[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
.block-container {
    max-width: 1240px;
    padding-top: 1rem !important;
    padding-bottom: 3.5rem !important;
}
h1, h2, h3, h4, p, label { color: var(--ink); }
h1, h2, h3, h4 {
    font-family: "Microsoft YaHei UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    letter-spacing: -.025em;
}
a { color: var(--accent); }
::selection { background: var(--accent-soft); color: var(--accent); }
/* 深色 help 气泡：强制浅色文字，覆盖上方 p/label 全局着色，保证黑底可读 */
[data-testid="stTooltipContent"],
[data-testid="stTooltipContent"] *,
[data-testid="stTooltipErrorContent"],
[data-testid="stTooltipErrorContent"] * {
    color: #F4F6F8 !important;
}

/* ===== 氛围层：放映光束 + 漂浮胶片颗粒（纯 CSS，不拦截点击） ===== */
.ambient { position: fixed; inset: 0; z-index: 1; pointer-events: none; overflow: hidden; }
.beam {
    position: absolute;
    top: -18%;
    left: 8%;
    width: 46vw;
    height: 130vh;
    background: linear-gradient(102deg, transparent 0%,
        var(--accent-soft) 38%, var(--warm-soft) 52%, transparent 70%);
    filter: blur(34px);
    transform: rotate(7deg);
    transform-origin: top center;
    opacity: .8;
    animation: beamSway 13s ease-in-out infinite alternate;
}
.beam.beam-2 {
    left: auto; right: 4%;
    transform: rotate(-9deg);
    animation-duration: 17s;
    opacity: .55;
}
.particle {
    position: absolute;
    bottom: -12px;
    width: 4px; height: 4px;
    border-radius: 50%;
    background: var(--accent-2);
    opacity: 0;
    animation: floatUp linear infinite;
}
/* 让内容与控件浮在氛围层之上 */
.block-container { position: relative; z-index: 2; }

/* ===== 宽屏两侧装饰：胶片条 + 竖排文字（默认隐藏，宽屏显示，不拦截点击） ===== */
.side-rail {
    position: fixed; top: 50%; transform: translateY(-50%);
    z-index: 1; display: none;
    flex-direction: column; align-items: center; gap: 16px;
    pointer-events: none;
}
.rail-left { left: 30px; }
.rail-right { right: 30px; }
.rail-line {
    width: 1px; height: 70px;
    background: linear-gradient(transparent, var(--accent), transparent);
    opacity: .5;
}
.rail-film {
    display: flex; flex-direction: column; gap: 5px;
    padding: 7px 5px; border-radius: 7px;
    background: var(--accent-softer);
    border: 1px solid var(--accent-line);
}
.rail-film i {
    width: 22px; height: 15px; border-radius: 2px;
    background: var(--accent); opacity: .35;
}
.rail-film i:nth-child(odd) { opacity: .55; }
.rail-vtext {
    writing-mode: vertical-rl;
    font-size: 11px; letter-spacing: 4px;
    color: var(--accent-2); opacity: .85; font-weight: 600;
}
.rail-time {
    writing-mode: vertical-rl;
    font-family: Georgia, serif; font-size: 10px;
    letter-spacing: 2px; color: var(--warm); opacity: .9; line-height: 1.7;
}
@media (min-width: 1400px) { .side-rail { display: flex; } }
@media (min-width: 1700px) {
    .rail-left { left: 64px; }
    .rail-right { right: 64px; }
}

/* ===== 开场放映仪式：内嵌于结果区域的暗场卡片（不占全屏，自动淡出并收起） ===== */
.intro-overlay {
    position: relative; width: 100%; height: 300px; box-sizing: border-box;
    margin: 0 0 6px; overflow: hidden;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 18px;
    border: 1px solid var(--line); border-radius: 16px;
    background:
        radial-gradient(circle at 50% 36%, var(--accent-soft), transparent 62%),
        linear-gradient(155deg, #1B201C, #0F1310);
    animation: introFade 1.6s ease forwards;
}
.intro-board {
    font-size: 58px;
    animation: boardClap 1.05s cubic-bezier(.2,.9,.25,1.1) both;
}
.intro-count {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 40px; font-weight: 700; color: var(--accent);
    letter-spacing: .1em;
    animation: countPop 1s ease both;
}
.intro-txt {
    font-size: 11px; letter-spacing: 3px; color: #AEB6B0;
    text-transform: uppercase;
}

/* ===== 顶部导航（Streamlit 容器版：粘性吸顶，整页零刷新） ===== */
.topnav-mark { display: none; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark) {
    position: sticky;
    top: 12px; z-index: 100;
    margin: 0 0 10px;
    padding: 10px 12px;
    background: var(--nav-bg) !important;
    backdrop-filter: blur(18px) saturate(1.1);
    -webkit-backdrop-filter: blur(18px) saturate(1.1);
    border: 1px solid var(--line) !important;
    border-radius: 17px !important;
    box-shadow: var(--shadow-sm) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark):hover {
    border-color: var(--line) !important;
    box-shadow: var(--shadow-sm) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark) .stButton > button,
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark) .stButton > button:hover {
    min-height: 38px; padding: 6px 14px;
    border-radius: 10px !important; border: none !important;
    background: transparent !important; box-shadow: none !important;
    font-size: 13px; font-weight: 600; letter-spacing: .01em;
    transition: background .16s ease, color .16s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark) .stButton > button:hover {
    background: var(--accent-soft) !important;
    color: var(--accent) !important; transform: none !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark)
    .stButton > button[kind="primary"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark)
    .stButton > button[data-testid="stBaseButton-primary"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(.topnav-mark)
    .stButton > button[kind="primary"]:hover {
    background: var(--accent) !important;
    color: var(--on-accent) !important;
    box-shadow: 0 3px 10px rgba(0,0,0,.18) !important;
}
.brand-mark { display: inline-flex; }
.brand-mark {
    width: 40px; height: 40px; border-radius: 11px;
    align-items: center; justify-content: center;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 15px; font-weight: 700; letter-spacing: -.5px;
    background: var(--accent); color: var(--on-accent);
    transition: transform .2s ease;
}
.brand-wrap:hover .brand-mark { transform: rotate(-4deg); }
.brand-txt {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 19px; font-weight: 700; color: var(--ink);
    line-height: 1.05; letter-spacing: .02em;
}
.brand-txt small {
    display: block; margin-top: 5px;
    font-family: "Microsoft YaHei UI", sans-serif;
    font-size: 8.5px; font-weight: 500; letter-spacing: 1.7px;
    color: var(--ink-3);
}
.nav-right { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }

/* ===== Hero：杂志式标题 + 编辑注记 ===== */
.hero {
    position: relative;
    display: grid;
    grid-template-columns: minmax(0, 1.7fr) minmax(230px, .62fr);
    gap: 54px; align-items: end;
    padding: 62px 12px 42px; margin-bottom: 26px;
    border-bottom: 1px solid var(--line);
    animation: fadeUp .5s ease both;
}
.hero-kicker {
    display: flex; align-items: center; gap: 12px;
    font-family: Georgia, serif; font-size: 11px; font-weight: 700;
    letter-spacing: 2.6px; text-transform: uppercase; color: var(--accent);
}
.hero-kicker::before { content: ""; width: 28px; height: 1px; background: currentColor; }
.hero-title {
    max-width: 780px; margin: 18px 0;
    font-family: "Microsoft YaHei UI", "PingFang SC", sans-serif !important;
    font-size: clamp(40px, 4.5vw, 62px); font-weight: 700;
    letter-spacing: -.065em; line-height: 1.18; color: var(--ink);
}
.hero-title > a, .hero-title a[href="#"] { display: none !important; }
.hero-title em {
    position: relative; font-style: normal; font-weight: 500;
    font-family: "Songti SC", "STSong", "SimSun", Georgia, serif;
    letter-spacing: -.04em; white-space: nowrap; color: var(--accent);
}
.hero-title em::after {
    content: ""; position: absolute; z-index: -1;
    left: -.02em; right: -.02em; bottom: .04em; height: .18em;
    background: var(--accent-soft);
}
.hero-sub {
    max-width: 620px; margin: 0;
    color: var(--ink-2); font-size: 14px; line-height: 1.95; letter-spacing: .015em;
}
.hero-note { padding: 4px 0 4px 28px; border-left: 1px solid var(--line-strong); }
.hero-note-head {
    display: flex; justify-content: space-between; gap: 12px; padding-bottom: 12px;
    border-bottom: 1px solid var(--line); color: var(--ink-3);
    font-family: Georgia, serif; font-size: 10px; letter-spacing: 1.5px;
}
.hero-note-title {
    margin: 19px 0 16px; color: var(--ink);
    font-family: "Songti SC", "STSong", Georgia, serif;
    font-size: 27px; line-height: 1.35; letter-spacing: .04em;
}
.hero-note-flow { display: flex; align-items: center; gap: 8px; color: var(--ink-2); font-size: 11px; }
.hero-note-flow i { width: 14px; height: 1px; background: var(--line-strong); }
.hero-note-foot {
    margin-top: 24px; color: var(--ink-3);
    font-family: Georgia, serif; font-size: 9px; letter-spacing: 1.4px;
}
.hero-mini .hero-title { font-size: clamp(34px, 3.8vw, 52px); }

/* ===== 卡片与标题系统 ===== */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card-bg);
    border: 1px solid var(--line);
    border-radius: 18px;
    box-shadow: var(--shadow-sm);
    transition: border-color .2s ease, box-shadow .2s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--line-strong);
    box-shadow: var(--shadow-md);
}
.bento {
    position: relative; padding: 21px 23px;
    background: var(--card-bg); border: 1px solid var(--line);
    border-radius: 18px; box-shadow: var(--shadow-sm);
}
.card-heading { display: flex; align-items: flex-start; gap: 12px; margin: 1px 0 17px; }
.card-number {
    padding-top: 2px; font-family: Georgia, serif;
    font-size: 12px; font-weight: 700; letter-spacing: .08em; color: var(--accent);
}
.bento-title { color: var(--ink); font-size: 15px; font-weight: 700; letter-spacing: -.01em; }
.bento-hint { margin-top: 5px; color: var(--ink-3); font-size: 11.5px; line-height: 1.6; }
.control-label {
    margin: 1px 0 8px; font-size: 10px; font-weight: 700;
    letter-spacing: 1.2px; text-transform: uppercase; color: var(--accent);
}

/* ===== 外观弹层：背景与文字跟随明暗模式（覆盖 Streamlit 写死的深色 body） ===== */
[data-testid="stPopoverBody"] {
    background: var(--surface) !important;
    color: var(--ink) !important;
    border-radius: 14px !important;
}
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p {
    color: var(--ink-2) !important; font-weight: 700;
}

/* ===== 按钮与输入（用属性选择器直接命中按钮本体，不依赖任何父容器） ===== */
button[data-testid="stBaseButton-secondary"],
button[data-testid="stPopoverButton"],
.stDownloadButton > button {
    min-height: 40px; border-radius: 11px !important;
    border: 1px solid var(--line-strong) !important;
    background: var(--surface) !important; color: var(--ink-2) !important;
    font-size: 12.5px; font-weight: 600; letter-spacing: .01em;
    box-shadow: none !important;
    transition: transform .16s ease, border-color .16s ease, background .16s ease, color .16s ease !important;
}
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="stPopoverButton"]:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    border-color: var(--accent-line) !important;
    background: var(--accent-soft) !important; color: var(--accent) !important;
}
button[data-testid="stBaseButton-secondary"] *,
button[data-testid="stPopoverButton"] *,
.stDownloadButton > button * { color: inherit !important; }
button[data-testid="stBaseButton-primary"] p { color: var(--on-accent) !important; }
button[data-testid="stBaseButton-secondary"] p,
button[data-testid="stPopoverButton"] p { color: inherit !important; }
button[data-testid="stBaseButton-secondary"]:active,
button[data-testid="stPopoverButton"]:active,
.stDownloadButton > button:active { transform: translateY(0) scale(.985); }
button[data-testid="stBaseButton-primary"] {
    min-height: 45px; font-weight: 700;
    background: var(--accent) !important; border-color: var(--accent) !important;
}
button[data-testid="stBaseButton-primary"]:hover {
    background: var(--accent) !important;
    box-shadow: 0 8px 22px rgba(0,0,0,.18) !important;
}
/* 输入框共同文字样式 */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
    color: var(--ink) !important; font-family: inherit;
    font-size: 14px; line-height: 1.8;
}
/* 文本域：背景与边框由 RootElement 承载（覆盖 Streamlit 默认写死的深底） */
[data-testid="stTextAreaRootElement"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important; border-radius: 12px !important;
    transition: border-color .18s ease, box-shadow .18s ease;
}
[data-testid="stTextArea"] textarea {
    background: transparent !important; border: none !important; border-radius: 12px !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: var(--ink-3) !important; }
[data-testid="stTextAreaRootElement"]:hover { border-color: var(--line-strong) !important; }
[data-testid="stTextAreaRootElement"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}
/* 单行文本输入：父容器透明，半透明背景叠在页面上正常 */
[data-testid="stTextInput"] input {
    background: var(--input-bg) !important;
    border: 1px solid var(--line) !important; border-radius: 12px !important;
    transition: border-color .18s ease, box-shadow .18s ease, background .18s ease;
}
[data-testid="stTextInput"] input::placeholder { color: var(--ink-3) !important; }
[data-testid="stTextInput"] input:hover { border-color: var(--line-strong) !important; }
[data-testid="stTextInput"] input:focus {
    background: var(--surface) !important;
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}
[data-baseweb="select"] > div {
    background: var(--input-bg) !important;
    border-radius: 11px !important; border-color: var(--line) !important; color: var(--ink) !important;
}
[data-baseweb="select"] * { color: var(--ink); }
[data-testid="stFileUploaderDropzone"] {
    background: var(--input-bg); border: 1px dashed var(--line-strong); border-radius: 12px;
}
[data-testid="stAlert"] {
    background: var(--surface); border: 1px solid var(--line);
    border-radius: 12px; color: var(--ink-2);
}
.model-chip { display: flex; align-items: center; gap: 7px; margin-top: 9px; color: var(--ink-3); font-size: 10px; }
.model-chip .dot { width: 5px; height: 5px; border-radius: 50%; background: var(--accent-2); flex: none; }
</style>
"""

# ================== 基础样式（二）：电影组件 / 结果 / 图表 / 动画 ==================
CUSTOM_CSS_2 = """
<style>
/* ===== 电影票根结果卡 ===== */
.ticket {
    position: relative;
    margin: 20px 0 8px;
    padding: 22px 26px 20px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: var(--shadow-sm);
    overflow: hidden;
    animation: ticketIn .6s cubic-bezier(.2,.8,.25,1) both;
}
/* 左右撕齿缺口（用页面底色挖出半圆） */
.ticket::before, .ticket::after {
    content: ""; position: absolute; top: 50%;
    width: 22px; height: 22px; border-radius: 50%;
    background: var(--bg); transform: translateY(-50%);
}
.ticket::before { left: -11px; }
.ticket::after { right: -11px; }
.ticket-head { display: flex; align-items: center; gap: 14px; }
.ticket-emoji { font-size: 38px; }
.ticket-name { font-size: 22px; font-weight: 700; letter-spacing: -.02em; }
.ticket-en { font-size: 10px; letter-spacing: 1.6px; color: var(--ink-3); margin-top: 4px; }
.ticket-meta { margin-left: auto; text-align: right; font-family: Georgia, serif; }
.ticket-seat { font-size: 26px; letter-spacing: -.03em; color: var(--accent); }
.ticket-meta small { display: block; color: var(--ink-3); font-size: 9px; letter-spacing: 1.2px; }
.ticket-divider { border: none; border-top: 2px dashed var(--line); margin: 15px 0 13px; }
.ticket-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.ticket-grid .tg-item { font-size: 10.5px; color: var(--ink-3); }
.ticket-grid .tg-item b { display: block; color: var(--ink); font-size: 13px; margin-top: 3px; font-weight: 600; }
.barcode {
    height: 32px; margin-top: 14px; border-radius: 2px; opacity: .85;
    background: repeating-linear-gradient(90deg,
        var(--ink) 0 2px, transparent 2px 5px,
        var(--ink) 5px 6px, transparent 6px 10px);
}

/* ===== 情感仪表盘包裹 ===== */
.gauge-wrap {
    padding: 16px 18px 8px; border-radius: 16px;
    background: var(--surface); border: 1px solid var(--line);
    box-shadow: var(--shadow-sm); text-align: center;
}

/* ===== 结果氛围光晕（随正/负结果变色，不拦截点击） ===== */
.mood-glow {
    position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: .65;
    transition: background .8s ease;
}

/* ===== 结论卡 ===== */
.verdict {
    position: relative; display: flex; align-items: center; gap: 19px;
    margin: 22px 0 14px; padding: 23px 27px; overflow: hidden;
    background: var(--surface); border: 1px solid var(--line);
    border-radius: 18px; box-shadow: var(--shadow-sm);
    animation: fadeUp .4s ease both;
}
.verdict::before {
    content: ""; position: absolute; left: 0; top: 0; bottom: 0;
    width: 4px; background: var(--vc, var(--accent));
}
.v-emoji { font-size: 39px; line-height: 1; }
.v-label { font-size: 24px; font-weight: 700; letter-spacing: -.03em; }
.v-sub { margin-top: 6px; color: var(--ink-3); font-size: 11.5px; }
.v-pct { margin-left: auto; font-family: Georgia, serif; font-size: 42px; letter-spacing: -.045em; }
.conf-bar { height: 8px; margin: 0 3px 18px; overflow: hidden; background: var(--accent-soft); border-radius: 999px; }
.conf-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--accent), var(--accent-2)); transition: width .8s cubic-bezier(.2,.7,.3,1); }

/* ===== 注意力词（下划线粗细 + 透明度映射，悬停看权重） ===== */
.attn-word {
    display: inline-block; margin: 4px 3px; padding: 3px 7px;
    border-radius: 6px; color: var(--ink); font-size: 15px;
    border-bottom: 2px solid var(--accent);
    transition: transform .15s ease;
}
.attn-word:hover { transform: translateY(-2px); }
.attn-chip {
    display: inline-block; margin: 3px; padding: 4px 10px;
    border: 1px solid var(--accent-line); border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); font-size: 11px; font-weight: 600;
}

/* ===== 抽卡示例 ===== */
.draw-card {
    height: 100%; padding: 13px 12px; border-radius: 12px;
    background: var(--surface); border: 1px solid var(--line);
    font-size: 12px; line-height: 1.7; color: var(--ink-2);
    animation: cardFlip .5s ease both;
}
.draw-tag {
    display: inline-block; margin-bottom: 7px; font-size: 9px; font-weight: 700;
    letter-spacing: 1px; padding: 2px 7px; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent);
}

/* ===== 模型信息卡 ===== */
.model-info {
    margin-top: 14px; padding: 14px 15px; border-radius: 12px;
    background: var(--accent-soft); border: 1px solid var(--accent-line);
    animation: fadeUp .35s both;
}
.mi-row { display: flex; justify-content: space-between; gap: 8px; padding: 3.5px 0; font-size: 11px; color: var(--ink-3); }
.mi-row b { color: var(--ink); font-weight: 600; }

/* ===== 历史海报墙（可点击回看） ===== */
.film-cell-btn {
    height: 100%; text-align: left !important;
    padding: 10px 11px !important; white-space: normal !important;
    display: flex; flex-direction: column; gap: 4px;
}
.film-cell-btn .fc-top { font-size: 13px; font-weight: 700; }
.film-cell-btn .fc-text { font-size: 10px; color: var(--ink-3); line-height: 1.5;
    overflow: hidden; text-overflow: ellipsis; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.film-cell-btn .fc-conf { font-family: Georgia, serif; font-size: 11px; color: var(--accent); }

/* ===== 指标 / 表格 / 选项卡 ===== */
[data-testid="stMetric"] {
    padding: 17px 19px; background: var(--card-bg);
    border: 1px solid var(--line); border-radius: 15px; box-shadow: var(--shadow-sm);
}
[data-testid="stMetricLabel"] p { color: var(--ink-3) !important; font-size: 11px !important; }
[data-testid="stMetricValue"] { color: var(--accent) !important; font-family: Georgia, serif; font-size: 29px; letter-spacing: -.03em; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 13px; overflow: hidden; }
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--line) !important; border-radius: 13px !important; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; padding: 4px; background: var(--accent-softer); border: 1px solid var(--line); border-radius: 12px; }
.stTabs [data-baseweb="tab"] { height: 38px; padding: 7px 15px; border-radius: 8px; color: var(--ink-3) !important; font-size: 12px; font-weight: 600; }
.stTabs [data-baseweb="tab"]:hover { color: var(--accent) !important; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; box-shadow: 0 2px 8px rgba(0,0,0,.12); }
.stTabs [data-baseweb="tab-highlight"] { display: none; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ===== 批量占比条 / 页脚 ===== */
.ratio-bar { display: flex; height: 29px; margin: 8px 0 12px; overflow: hidden; background: var(--surface-2); border-radius: 8px; }
.ratio-seg { display: flex; align-items: center; justify-content: center; min-width: 0; overflow: hidden; color: #FFFEFA; font-size: 11px; font-weight: 700; transition: filter .18s ease; }
.ratio-seg:hover { filter: brightness(1.08); }
.page-footer {
    display: flex; justify-content: space-between; gap: 18px;
    margin-top: 42px; padding: 20px 2px 4px; border-top: 1px solid var(--line);
    color: var(--ink-3); font-family: Georgia, serif; font-size: 9px; letter-spacing: 1.5px; line-height: 1.8;
}
.page-footer .footer-cn { font-family: "Microsoft YaHei UI", sans-serif; letter-spacing: .8px; }

/* ===== 关键帧 ===== */
@keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes beamSway { from { transform: rotate(6deg) translateX(-2%); } to { transform: rotate(10deg) translateX(3%); } }
@keyframes floatUp {
    0% { transform: translateY(0); opacity: 0; }
    12% { opacity: .7; }
    88% { opacity: .5; }
    100% { transform: translateY(-104vh); opacity: 0; }
}
@keyframes introFade {
    0%, 66% { opacity: 1; }
    82% { opacity: 0; }
    100% { opacity: 0; height: 0; min-height: 0; padding: 0; margin: 0; border-width: 0; visibility: hidden; }
}
@keyframes boardClap {
    0% { transform: rotate(-26deg) translateY(-14px); opacity: 0; }
    42% { transform: rotate(0) translateY(0); opacity: 1; }
    55% { transform: rotate(-6deg); }
    70% { transform: rotate(0); }
    100% { transform: rotate(0); }
}
@keyframes countPop { 0% { transform: scale(.6); opacity: 0; } 30% { transform: scale(1.08); opacity: 1; } 100% { transform: scale(1); opacity: 1; } }
@keyframes ticketIn { from { opacity: 0; transform: translateY(18px) scale(.98); } to { opacity: 1; transform: none; } }
@keyframes cardFlip { 0% { opacity: 0; transform: rotateY(-35deg) translateX(8px); } 100% { opacity: 1; transform: none; } }
@keyframes softPulse { 0%,100% { box-shadow: 0 0 0 0 var(--accent-soft); } 50% { box-shadow: 0 0 0 6px transparent; } }

/* ===== 响应式 ===== */
@media (max-width: 980px) {
    .hero { grid-template-columns: 1fr; gap: 28px; padding-top: 42px; }
    .hero-note { display: none; }
}
@media (max-width: 620px) {
    .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
    .hero { padding: 34px 3px 30px; }
    .hero-title { font-size: 37px; }
    .ticket-grid { grid-template-columns: repeat(2, 1fr); }
    .verdict { align-items: flex-start; padding: 20px; gap: 12px; }
    .v-label { font-size: 20px; } .v-pct { font-size: 31px; }
    .page-footer { flex-direction: column; gap: 4px; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
"""


def build_cursor_css(pal: dict) -> str:
    """场记板自定义光标：生成跟随主色的 SVG data URI，应用到应用内所有元素。

    Streamlit 主文档不执行注入脚本，故用 CSS cursor:url() 实现全局自定义光标
    （比 JS 跟随更稳，覆盖整个应用窗口）。开关关闭时不输出任何规则。
    """
    if not st.session_state.get("cursor_on"):
        return ""
    # 32x32 场记板：顶板条纹 + 主体，主色描边、暖点缀
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'>"
        "<g transform='rotate(-12 16 16)'>"
        "<rect x='5' y='12' width='22' height='14' rx='2' fill='%23FFFEFA' stroke='%23" + pal["p"].lstrip("#") + "' stroke-width='2'/>"
        "<rect x='5' y='7' width='22' height='6' rx='1.5' fill='%23" + pal["p"].lstrip("#") + "'/>"
        "<rect x='7' y='7' width='3' height='6' fill='%23FFFEFA'/><rect x='13' y='7' width='3' height='6' fill='%23FFFEFA'/><rect x='19' y='7' width='3' height='6' fill='%23FFFEFA'/>"
        "<circle cx='11' cy='19' r='1.6' fill='%23" + pal["a"].lstrip("#") + "'/><circle cx='16' cy='19' r='1.6' fill='%23" + pal["a"].lstrip("#") + "'/><circle cx='21' cy='19' r='1.6' fill='%23" + pal["a"].lstrip("#") + "'/>"
        "</g></svg>"
    )
    uri = "data:image/svg+xml," + svg.replace("#", "%23").replace("'", "%22")
    return (
        "<style>html,body,.stApp,.stApp *,.block-container * "
        f"{{ cursor: url('{uri}') 6 2, auto !important; }}</style>"
    )


def inject_css(theme_id: str, mode: str):
    """注入基础样式、当前主题变量与自定义光标。"""
    pal = resolve_palette(theme_id, mode)
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(CUSTOM_CSS_2, unsafe_allow_html=True)
    st.markdown(build_theme_css(pal), unsafe_allow_html=True)
    st.markdown(build_prefs_css(), unsafe_allow_html=True)
    st.markdown(build_cursor_css(pal), unsafe_allow_html=True)
    return pal


# ================== 顶部导航与外观设置 ==================
NAV_ITEMS = [
    ("analyze", "情感分析", "🎭"),
    ("dashboard", "实验仪表盘", "📊"),
    ("batch", "批量分析", "📦"),
]


def _go_page(key: str):
    """导航回调：改 query 参数触发应用内重渲染（SPA 局部刷新，浏览器零整页刷新）。"""
    st.query_params["page"] = key


def _set_mode(mode: str):
    """明暗模式切换回调：同步 session 与 query（?mode=）。"""
    st.session_state["ui_mode"] = mode
    st.query_params["mode"] = mode


def _enter_custom():
    """取色器 on_change：widget 已把颜色写入 session，这里把主题切到 custom。"""
    st.query_params["theme"] = CUSTOM_THEME


def _set_theme(tid: str):
    """预设主题切换回调：同时把该预设颜色同步到自由取色器，保证取色器与当前主题一致。"""
    t = THEMES[tid]
    st.session_state["custom_p"] = t["p"]
    st.session_state["custom_c"] = t["c"]
    st.session_state["custom_a"] = t["a"]
    st.session_state["custom_bg"] = t["bg"]
    st.query_params["theme"] = tid


def _random_theme():
    """随机抽一个预设主题（抽主题），并同步取色器。"""
    tid = random.choice(list(THEMES.keys()))
    _set_theme(tid)


def _reset_appearance():
    """一键恢复全部外观默认：取色、开关、排版与质感偏好全部回到出厂值。"""
    st.session_state["custom_p"] = CUSTOM_DEFAULT["p"]
    st.session_state["custom_c"] = CUSTOM_DEFAULT["c"]
    st.session_state["custom_a"] = CUSTOM_DEFAULT["a"]
    st.session_state["custom_bg"] = CUSTOM_DEFAULT["bg"]
    st.session_state["beam_on"] = True
    st.session_state["cursor_on"] = False
    st.session_state["sound_on"] = False
    st.session_state["live_on"] = False
    st.session_state["font_scale"] = "标准"
    st.session_state["font_face"] = "sans"
    st.session_state["radius_style"] = "圆润"
    st.session_state["shadow_mode"] = "标准"
    st.session_state["motion_mode"] = "全开"
    st.session_state["particle_density"] = "标准"
    st.session_state["ui_mode"] = "light"
    st.query_params["theme"] = DEFAULT_THEME
    st.query_params["mode"] = "light"


def appearance_panel(theme_id: str, mode: str):
    """外观设置弹层：明暗、主题、自由取色、排版质感、动效与交互开关。"""
    with st.popover("🎨 外观", width="content"):
        # ---- 明暗模式 ----
        st.caption("明暗模式")
        m1, m2 = st.columns(2)
        m1.button("☀️ 浅色", width="stretch", type="primary" if mode == "light" else "secondary",
                  on_click=_set_mode, args=("light",))
        m2.button("🌙 深色", width="stretch", type="primary" if mode == "dark" else "secondary",
                  on_click=_set_mode, args=("dark",))

        # ---- 预设主题（应用内切换，不整页刷新）----
        st.caption("预设主题")
        tcols = st.columns(5)
        for col, (tid, t) in zip(tcols, THEMES.items()):
            col.button(t["label"], key=f"theme_{tid}", width="stretch",
                       type="primary" if tid == theme_id else "secondary",
                       on_click=_set_theme, args=(tid,))

        # ---- 自由色调：4 个取色器（改变即自动进入 custom 主题）----
        st.caption("自由色调（取色后自动应用）")
        st.color_picker("主色", key="custom_p", on_change=_enter_custom)
        st.color_picker("次色", key="custom_c", on_change=_enter_custom)
        st.color_picker("点缀色", key="custom_a", on_change=_enter_custom)
        st.color_picker("背景色", key="custom_bg", on_change=_enter_custom)

        # ---- 排版：字号 + 字体 ----
        st.caption("排版")
        st.segmented_control("界面字号", ["紧凑", "标准", "舒适"], key="font_scale")
        st.segmented_control("字体风格", ["sans", "serif"], key="font_face",
                             format_func=lambda x: {"sans": "无衬线", "serif": "文艺衬线"}[x])

        # ---- 质感：圆角 + 阴影 ----
        st.caption("质感")
        st.segmented_control("圆角风格", ["直角", "圆润", "胶囊"], key="radius_style")
        st.segmented_control("卡片阴影", ["扁平", "标准", "悬浮"], key="shadow_mode")

        # ---- 动效：动画强度 + 颗粒密度 ----
        st.caption("动效与氛围")
        st.segmented_control("动画强度", ["全开", "减弱", "关闭"], key="motion_mode")
        st.segmented_control("颗粒密度", ["稀疏", "标准", "密集"], key="particle_density")

        # ---- 氛围与交互开关 ----
        st.caption("氛围与交互")
        st.toggle("放映光束与颗粒", key="beam_on")
        st.toggle("场记板自定义光标", key="cursor_on")
        st.toggle("完成提示音", key="sound_on")
        st.toggle("打字实时预览", key="live_on")

        # ---- 快捷操作：随机主题 + 恢复默认 ----
        st.caption("快捷操作")
        a1, a2 = st.columns(2)
        a1.button("🎲 随机主题", width="stretch", on_click=_random_theme)
        a2.button("↩️ 恢复默认", width="stretch", on_click=_reset_appearance)


def top_nav(active_key: str, theme_id: str, mode: str):
    """悬浮导航：品牌、页面入口、任务模式与外观设置。"""
    cur_mode_label = st.session_state.get("task_mode", "二分类")

    with st.container(border=True):
        st.markdown('<i class="topnav-mark"></i>', unsafe_allow_html=True)
        c_brand, c_n1, c_n2, c_n3, c_right = st.columns([1.55, 0.95, 1.1, 0.95, 2.0], gap="small")
        c_brand.markdown(
            '<span class="brand-wrap" style="display:flex;align-items:center;gap:11px">'
            '<span class="brand-mark">CM</span>'
            '<span class="brand-txt">CINEMOOD<small>情绪放映室 · NLP LAB</small></span></span>',
            unsafe_allow_html=True,
        )
        for col, (key, label, _icon) in zip((c_n1, c_n2, c_n3), NAV_ITEMS):
            col.button(
                label, key=f"nav_{key}", width="stretch",
                type="primary" if key == active_key else "secondary",
                on_click=_go_page, args=(key,),
            )
        with c_right:
            r1, r2 = st.columns([1.1, 1.25], gap="small")
            r1.markdown(
                f'<div style="display:flex;align-items:center;gap:7px;font-size:11px;font-weight:600;color:var(--ink-2)">'
                f'<span style="width:6px;height:6px;border-radius:50%;background:var(--accent-2)"></span>'
                f'{cur_mode_label}</div>', unsafe_allow_html=True)
            with r2:
                appearance_panel(theme_id, mode)


# ================== 氛围层与开场仪式 ==================
def ambient_layer():
    """放映光束 + 漂浮胶片颗粒（固定随机种子，重渲染不闪烁；开关关闭则不渲染）。"""
    if not st.session_state.get("beam_on"):
        return
    rnd = random.Random(2026)
    parts = []
    n_particle = PARTICLE_COUNT.get(st.session_state.get("particle_density", "标准"), 22)
    for _ in range(n_particle):
        left = rnd.uniform(0, 100)
        dur = rnd.uniform(15, 30)
        delay = rnd.uniform(0, 28)
        size = rnd.uniform(2, 5)
        op = rnd.uniform(0.22, 0.55)
        parts.append(
            f'<span class="particle" style="left:{left:.1f}%;width:{size:.1f}px;height:{size:.1f}px;'
            f'animation-duration:{dur:.1f}s;animation-delay:-{delay:.1f}s;opacity:{op:.2f}"></span>'
        )
    st.markdown(
        '<div class="ambient"><div class="beam"></div><div class="beam beam-2"></div>'
        + "".join(parts) + "</div>",
        unsafe_allow_html=True,
    )


def intro_overlay():
    """开场放映仪式覆盖层（场记板 + 倒计时，CSS 自动淡出）。"""
    st.markdown(
        '<div class="intro-overlay">'
        '<div class="intro-board">🎬</div>'
        '<div class="intro-count">3 · 2 · 1</div>'
        '<div class="intro-txt">CINEMOOD 放映中</div></div>',
        unsafe_allow_html=True,
    )


def side_rails():
    """宽屏两侧空白的电影主题装饰：竖排胶片条 + 竖排文字（纯装饰，不拦截点击）。

    仅在视口足够宽（≥1400px，内容区外确有留白）时由 CSS 显示，窄屏自动隐藏，
    因此不会与主内容重叠；pointer-events:none 保证永不干扰交互。
    """
    left = (
        '<div class="side-rail rail-left" aria-hidden="true">'
        '<div class="rail-line"></div>'
        '<div class="rail-film"><i></i><i></i><i></i><i></i><i></i></div>'
        '<div class="rail-vtext">CINEMOOD · 情绪放映室</div>'
        '<div class="rail-line"></div></div>'
    )
    right = (
        '<div class="side-rail rail-right" aria-hidden="true">'
        '<div class="rail-line"></div>'
        '<div class="rail-vtext">影评 · 情绪 · 理解 · 放映 · NLP</div>'
        '<div class="rail-film"><i></i><i></i><i></i><i></i><i></i></div>'
        '<div class="rail-time">REEL 01<br>24 FPS</div>'
        '<div class="rail-line"></div></div>'
    )
    st.markdown(left + right, unsafe_allow_html=True)



# ================== Hero 与页脚 ==================
def hero_block(page_key: str, title_html: str, sub: str, kicker: str, mini: bool = False):
    """编辑式页头：大标题、导言与当前页面的语义注记。"""
    notes = {
        "analyze": ("01 / SEMANTIC LENS", "从文字<br>到情绪", ("输入", "理解", "判断")),
        "dashboard": ("02 / EXPERIMENT LOG", "从实验<br>到证据", ("训练", "评估", "对比")),
        "batch": ("03 / BATCH STUDIO", "从单句<br>到群体", ("导入", "推理", "导出")),
    }
    note_head, note_title, flow = notes.get(page_key, notes["analyze"])
    flow_html = "".join(
        f'<span>{item}</span>' + ('<i></i>' if i < len(flow) - 1 else '')
        for i, item in enumerate(flow)
    )
    st.markdown(
        f'<header class="hero{" hero-mini" if mini else ""}">'
        f'<div class="hero-copy"><div class="hero-kicker">{kicker}</div>'
        f'<h1 class="hero-title">{title_html}</h1>'
        f'<p class="hero-sub">{sub}</p></div>'
        f'<aside class="hero-note"><div class="hero-note-head"><span>{note_head}</span><span>CINEMOOD</span></div>'
        f'<div class="hero-note-title">{note_title}</div>'
        f'<div class="hero-note-flow">{flow_html}</div>'
        f'<div class="hero-note-foot">BI-LSTM · ATTENTION · NLP</div></aside></header>',
        unsafe_allow_html=True,
    )


def page_footer():
    st.markdown(
        '<footer class="page-footer"><span>CINEMOOD / NLP LAB · 2026</span>'
        '<span class="footer-cn">中文评论情感分析 · Bi-LSTM / Attention / BERT</span></footer>',
        unsafe_allow_html=True,
    )


# ================== 模型加载（推理逻辑原样保留） ==================
@st.cache_resource(show_spinner=False)
def list_model_runs():
    """列出 outputs/ 下所有【二分类】模型 run 名（排除五级 ckpt，防混列）。"""
    if not os.path.isdir(OUT_DIR):
        return []
    return sorted(
        p[:-len("_best.pt")] for p in os.listdir(OUT_DIR)
        if p.endswith("_best.pt") and not p.endswith("_5c_best.pt")
    )


@st.cache_resource(show_spinner=False)
def list_model_runs_5class():
    """列出 outputs/ 下所有【五级分类】模型 run 名（<run>_5c_best.pt）。"""
    if not os.path.isdir(OUT_DIR):
        return []
    return sorted(
        p[:-len("_5c_best.pt")] for p in os.listdir(OUT_DIR)
        if p.endswith("_5c_best.pt")
    )


@st.cache_resource(show_spinner=False, max_entries=4)
def get_predictor(run_name: str = None):
    """加载推理器（LRU 上限 4，逐个切换不会把全部检查点驻留内存）。"""
    from predict import SentimentPredictor

    return SentimentPredictor(run_name)


_RECENTLY_LOADED: list = []


def load_predictor(run_name: str):
    """取当前模型：冷加载显示含模型名的 spinner（BERT 附约10秒提示），缓存命中无感。"""
    cold = run_name not in _RECENTLY_LOADED
    if cold:
        hint = "(BERT 首次加载约 10 秒,请稍候)" if "bert" in str(run_name).lower() else ""
        with st.spinner(f"正在加载模型 {run_name}{hint} …"):
            predictor = get_predictor(run_name)
    else:
        predictor = get_predictor(run_name)
    if run_name in _RECENTLY_LOADED:
        _RECENTLY_LOADED.remove(run_name)
    _RECENTLY_LOADED.insert(0, run_name)
    del _RECENTLY_LOADED[4:]
    return predictor


@st.cache_data
def load_summary_csv():
    path = os.path.join(OUT_DIR, "experiments_summary.csv")
    return pd.read_csv(path, encoding="utf-8-sig") if os.path.exists(path) else None


@st.cache_data
def load_summary_csv_5class():
    path = os.path.join(OUT_DIR, "experiments_summary_5class.csv")
    return pd.read_csv(path, encoding="utf-8-sig") if os.path.exists(path) else None


def metric_available(df) -> bool:
    """指标总表是否可用（CSV 缺失时才回退 best_model_info.json）。"""
    return df is not None and len(df) > 0 and "run_name" in df.columns


# ================== 情感等级元数据（颜色随色板，深浅模式自适应） ==================
# 名称 / 表情 / 英文标注；具体颜色从 pal["level_colors"] 取，不在此写死。
LEVEL_META = [
    ("非常负面", "😡", "VERY NEGATIVE"),
    ("负面", "😞", "NEGATIVE"),
    ("中性", "😐", "NEUTRAL"),
    ("正面", "🙂", "POSITIVE"),
    ("非常正面", "🤩", "VERY POSITIVE"),
]
BIN_META = {
    1: ("正面", "😊", "POSITIVE"),
    0: ("负面", "😞", "NEGATIVE"),
}


def level_style(index: int, pal: dict):
    """五级某等级的 (名称, 表情, 颜色, 英文)。"""
    name, emoji, en = LEVEL_META[index]
    return name, emoji, pal["level_colors"][index], en


def bin_style(label: int, pal: dict):
    """二元某标签的 (名称, 表情, 颜色, 英文)。"""
    name, emoji, en = BIN_META[label]
    return name, emoji, pal["pos"] if label == 1 else pal["neg"], en


# ================== 快捷示例 + 影评抽卡池 ==================
EXAMPLES = {
    "正面示例": "这部电影叙事节奏恰到好处，情感真挚动人，结尾的长镜头让我回味了很久，是一部值得二刷的佳作。",
    "负面示例": "剧情松散又缺乏逻辑，演员表演生硬尴尬，特效也十分粗糙，是我今年看过最失望的一部片子。",
    "电影评论": "这部电影太精彩了,剧情紧凑不拖沓,演员演技在线,强烈推荐!",
    "否定句测试": "我并不讨厌这部电影，只是它没能讲好一个完整的故事，节奏也不够紧凑，实在谈不上推荐。",
}

# 电影评论池（正/负各半，用于随机抽卡）
CINE_POS = [
    "导演的镜头语言太有张力了，长镜头一气呵成，看完久久不能平静。",
    "配乐和剧情完美融合，高潮部分响起主题曲时瞬间起鸡皮疙瘩。",
    "主演把角色的隐忍与挣扎演得入木三分，眼神戏里全是细节。",
    "剧本扎实，三条线索最后巧妙交汇，反转既意外又在情理之中。",
    "画面构图像油画一样精致，每一帧都值得截图收藏。",
    "节奏紧凑毫无尿点，两个半小时的片长竟然一点都不觉得久。",
    "人物成长弧光完整，结尾的救赎让人热泪盈眶，温暖又有力量。",
    "动作设计拳拳到肉，实拍带来的质感是特效堆砌比不了的。",
    "编剧对情感的拿捏非常克制，没有强行煽情却格外动人。",
    "群像戏个个出彩，连配角都立得住，看完想立刻二刷。",
    "美术指导太绝了，从服装到陈设都高度还原了那个年代的质感。",
    "色彩运用大胆又细腻，冷暖色调的切换精准呼应了人物心境。",
    "剪辑凌厉干净，多线叙事被梳理得井井有条，毫无杂乱感。",
    "导演很懂得留白，几个无声的特写比任何台词都更有力量。",
]
CINE_NEG = [
    "剧情漏洞百出，前后逻辑完全对不上，看到一半就想离场。",
    "演员全程面瘫，台词念得像背书，完全没有代入感。",
    "节奏拖沓，大量无关支线注水，剪辑混乱得让人昏昏欲睡。",
    "特效五毛感十足，绿幕抠图边缘都没处理干净，非常出戏。",
    "剧本改编得面目全非，把原著的精髓丢得一干二净。",
    "笑点尴尬又密集，强行搞笑反而让全场冷场，如坐针毡。",
    "结局强行大团圆，前面铺垫的悬念草草收场，纯属烂尾。",
    "配乐喧宾夺主，煽情段落全靠音乐硬撑，反而显得廉价。",
    "人物动机莫名其妙，主角的很多选择根本站不住脚。",
    "摄影大量手持晃动，看得人头晕目眩，观影体验很不舒服。",
    "3D效果几乎看不出，全程画面偏暗，戴着眼镜反而更费眼睛。",
    "剧情大量照搬前作毫无新意，纯粹是吃老本的圈钱之作。",
    "满屏都是生硬的广告植入，尴尬到让人频频出戏。",
    "故事散得像一盘沙，看到结尾也不知道它到底想讲什么。",
]


def _fill_example(sample: str):
    """示例/抽卡回调：填入文本并让旧结论失效。"""
    st.session_state["review_text"] = sample
    st.session_state.pop("analyze_result", None)


def _draw_new():
    """换一批：正/负各抽 2 条，打乱后存入 drawn_pool（含极性标签）。"""
    pos = random.sample(CINE_POS, 2)
    neg = random.sample(CINE_NEG, 2)
    pool = [{"text": t, "tag": "正面"} for t in pos] + [{"text": t, "tag": "负面"} for t in neg]
    random.shuffle(pool)
    st.session_state["drawn_pool"] = pool
    st.session_state["draw_nonce"] = random.randint(1, 10 ** 6)  # 保证按钮 key 唯一
    st.session_state.pop("analyze_result", None)


def ensure_drawn():
    """首次进入时初始化抽卡池。"""
    if not st.session_state.get("drawn_pool"):
        _draw_new()


def _invalidate_result():
    """模型下拉变化回调：结论对应的模型已切换，立即失效。"""
    st.session_state.pop("analyze_result", None)


def _has_valid_tokens(text: str) -> bool:
    """空/纯符号/纯数字/纯字母输入防呆：分词后没有含汉字的词，就不进模型。"""
    try:
        from preprocess import tokenize

        return any(re.search(r"[一-鿿]", str(t)) for t in tokenize(text))
    except Exception:  # noqa: BLE001
        return True


def _theme_c_rgb(pal: dict) -> str:
    """次色的 'r,g,b'（注意力词高亮透明度渐变用）。"""
    r, g, b = _hex_rgb(pal["c"])
    return f"{r},{g},{b}"


# ================== 历史海报墙 ==================
def push_history(r: dict, run_name: str, text: str):
    """把一次成功分析追加到历史墙（上限 12 条，最新在前）。"""
    item = {
        "text": text, "polarity": r["polarity"], "label": r["label"],
        "confidence": r["confidence"], "run": run_name,
        "num_classes": r["num_classes"],
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
    }
    st.session_state["history"].insert(0, item)
    del st.session_state["history"][12:]


def _recall_history(idx: int):
    """回看历史：回填文本（不自动重推理），旧结论失效。"""
    item = st.session_state["history"][idx]
    st.session_state["review_text"] = item["text"]
    st.session_state.pop("analyze_result", None)


def _clear_history():
    st.session_state["history"] = []


# ================== 控制台（任务模式 + 模型选择 + 模型信息卡） ==================
def _switch_task_mode(mode: str):
    """任务模式切换回调：同步 session 与 query（?task=），一次点击只渲染一次。"""
    if st.session_state.get("task_mode") != mode:
        st.session_state["task_mode"] = mode
        st.session_state.pop("analyze_result", None)
        st.query_params["task"] = "five" if mode == "五级分类" else "binary"


_STRONG_RUN_MARKS = ("pretrained", "pretune", "bert", "mixdom", "5c300k")


def _rank_and_annotate(runs: list, df, five: bool):
    """下拉排序与显示名：按指标降序，加推荐/耗时/基线标注（提交值仍是原始 run 名）。"""
    metric, emb = {}, {}
    if df is not None and len(df):
        if five:
            mcol = "test_macro_f1"
        else:
            # 优先按外部电影评论成绩排序，缺该列则退回同域 test_f1
            mcol = "ext_movie_f1" if "ext_movie_f1" in df.columns else "test_f1"
        if mcol in df.columns:
            metric = dict(zip(df["run_name"].astype(str), df[mcol]))
        if "embedding" in df.columns:
            emb = dict(zip(df["run_name"].astype(str), df["embedding"].astype(str)))
    ranked = sorted(runs, key=lambda r: (-(metric.get(r, float("-inf"))), r))

    names = {}
    for i, run in enumerate(ranked):
        label = f"★ 推荐 · {run}" if (i == 0 and metric and metric.get(run) is not None) else run
        is_bert = emb.get(run) == "bert" or "bert" in run.lower()
        if five:
            is_baseline = not is_bert and not run.startswith("5c300k")
        elif run in emb:
            is_baseline = emb[run] == "random"
        else:
            is_baseline = not any(m in run for m in _STRONG_RUN_MARKS)
        if is_baseline:
            label += "(基线实验)"
        names[run] = label
    return ranked, names


def _model_kind(run_name: str):
    """按 run 名判断 (模型类型, 规模, 速度)。"""
    n = run_name.lower()
    if "bert" in n:
        return "BERT 预训练模型", "大 · 亿级参数", "较慢 · 首次约10秒"
    if "attn" in n:
        return "Bi-LSTM + Attention", "小 · 百万级参数", "快 · 秒出"
    return "Bi-LSTM", "小 · 百万级参数", "快 · 秒出"


def render_model_info(run_name: str, five: bool):
    """模型信息卡：类型、规模、速度与测试指标（切换时淡入）。"""
    kind, scale, speed = _model_kind(run_name)
    df = load_summary_csv_5class() if five else load_summary_csv()
    acc_txt, f1_txt, movie_txt = "—", "—", "—"
    if df is not None and len(df):
        row = df[df["run_name"].astype(str) == run_name]
        if len(row):
            r0 = row.iloc[0]
            acc_txt = f"{float(r0['test_acc']):.2%}"
            f1col = "test_macro_f1" if five and "test_macro_f1" in df.columns else "test_f1"
            if f1col in df.columns:
                f1_txt = f"{float(r0[f1col]):.4f}"
            # 二元模型：外部电影评论 F1（缺该列或空值时显示 —）
            if not five and "ext_movie_f1" in df.columns:
                mv = r0.get("ext_movie_f1")
                if pd.notna(mv) and str(mv).strip() != "":
                    movie_txt = f"{float(mv):.2%}"
    if five:
        rows_html = (
            f'<div class="mi-row"><span>测试准确率</span><b>{acc_txt}</b></div>'
            f'<div class="mi-row"><span>测试 macro-F1</span><b>{f1_txt}</b></div>'
        )
    else:
        rows_html = (
            f'<div class="mi-row"><span>同域测试准确率</span><b>{acc_txt}</b></div>'
            f'<div class="mi-row"><span>同域测试 F1</span><b>{f1_txt}</b></div>'
            f'<div class="mi-row"><span>电影评论 F1</span><b>{movie_txt}</b></div>'
        )
    st.markdown(
        '<div class="model-info">'
        f'<div class="mi-row"><span>模型类型</span><b>{kind}</b></div>'
        f'<div class="mi-row"><span>规模</span><b>{scale}</b></div>'
        f'<div class="mi-row"><span>推理速度</span><b>{speed}</b></div>'
        + rows_html
        + "</div>",
        unsafe_allow_html=True,
    )


def render_control():
    """任务模式分段、模型选择下拉与模型信息卡。"""
    cur_mode = st.session_state.get("task_mode", "二分类")
    five = cur_mode == "五级分类"

    st.markdown('<div class="control-label">01 · 任务模式</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.button("二元情感", key="mode_binary", width="stretch",
              type="primary" if not five else "secondary",
              on_click=_switch_task_mode, args=("二分类",))
    c2.button("五级情感", key="mode_five", width="stretch",
              type="primary" if five else "secondary",
              help="豆瓣 1–5 星 → 非常负面至非常正面",
              on_click=_switch_task_mode, args=("五级分类",))

    cur_mode = st.session_state.get("task_mode", "二分类")
    five = cur_mode == "五级分类"
    if five:
        runs = list_model_runs_5class()
        df_metric = load_summary_csv_5class()
        ranked, names = _rank_and_annotate(runs, df_metric, five=True)
    else:
        runs = list_model_runs()
        df_metric = load_summary_csv()
        ranked, names = _rank_and_annotate(runs, df_metric, five=False)
    default_run = ranked[0] if ranked else None

    if not metric_available(df_metric) and not five:
        best_log = os.path.join(OUT_DIR, "best_model_info.json")
        if os.path.exists(best_log):
            with open(best_log, encoding="utf-8") as f:
                fallback = json.load(f).get("run_name")
            if fallback in runs:
                default_run = fallback

    st.markdown('<div class="control-label" style="margin-top:15px">02 · 预测模型</div>',
                unsafe_allow_html=True)
    selected_run = st.selectbox(
        "模型", ranked, index=ranked.index(default_run) if default_run in ranked else 0,
        format_func=lambda r: names.get(r, r),
        disabled=not runs, label_visibility="collapsed",
        on_change=_invalidate_result,
    )
    if not runs:
        st.warning("该模式下暂无模型检查点" +
                   ("（请先运行 train_5class.py）" if five else ""))
    else:
        st.markdown(
            '<div class="model-chip"><span class="dot"></span>'
            f'<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">当前检查点 · {selected_run}</span></div>',
            unsafe_allow_html=True,
        )
        render_model_info(selected_run, five)
    st.session_state["selected_run"] = selected_run


# ================== 情感仪表盘 / 提示音 / 复制（components.html） ==================
GAUGE_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;text-align:center;background:transparent;font-family:"Microsoft YaHei UI",sans-serif;}
.g{position:relative;width:100%;max-width:320px;margin:0 auto;}
.gnum{position:absolute;left:0;right:0;bottom:4px;font-family:Georgia,serif;font-size:27px;color:__COLOR__;letter-spacing:-.03em;}
svg{display:block;width:100%;}
</style></head><body>
<div class="g">
<svg viewBox="0 0 220 158">
  <path d="M24 110 A86 86 0 0 1 196 110" fill="none" stroke="__COLOR__" stroke-opacity=".13" stroke-width="14"/>
  <path id="arc" d="M24 110 A86 86 0 0 1 196 110" fill="none" stroke="__COLOR__"
        stroke-width="14" stroke-linecap="round" stroke-dasharray="270.18" stroke-dashoffset="270.18"/>
  <g id="needle" style="transform-origin:110px 110px;transform:rotate(-90deg)">
    <line x1="110" y1="110" x2="110" y2="38" stroke="__COLOR__" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="110" cy="110" r="9" fill="__COLOR__"/>
  </g>
</svg>
<div class="gnum" id="num">0.0%</div>
</div>
<script>
const target=__VALUE__, arcLen=270.18;
const arc=document.getElementById('arc'), needle=document.getElementById('needle'), num=document.getElementById('num');
const t0=performance.now(), dur=1150;
const ease=t=>1-Math.pow(1-t,3);
function frame(now){
  const p=Math.min((now-t0)/dur,1), e=ease(p), v=e*target;
  arc.setAttribute('stroke-dashoffset', arcLen*(1-v));
  needle.style.transform='rotate('+(-90+180*v)+'deg)';
  num.textContent=(v*100).toFixed(1)+'%';
  if(p<1) requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>
</body></html>"""


def gauge_chart(confidence: float, color: str, height: int = 216):
    """半环形情感仪表盘：弹性指针 + 数字滚动（颜色经参数传入 iframe）。"""
    import streamlit.components.v1 as components

    # 传完整精度（repr），只由页面脚本 toFixed(1) 取整一次，避免 Python/JS 两次取整不一致
    html = (GAUGE_HTML
            .replace("__COLOR__", color)
            .replace("__VALUE__", repr(float(confidence))))
    components.html(html, height=height)


DING_HTML = """<!DOCTYPE html><html><body><script>
try{
  const ctx=new (window.AudioContext||window.webkitAudioContext)();
  if(ctx.state==='suspended') ctx.resume();
  function tone(f,t){
    const o=ctx.createOscillator(), g=ctx.createGain();
    o.type='sine'; o.frequency.value=f;
    o.connect(g); g.connect(ctx.destination);
    const st=ctx.currentTime+t;
    g.gain.setValueAtTime(0,st);
    g.gain.linearRampToValueAtTime(.2,st+.02);
    g.gain.exponentialRampToValueAtTime(.001,st+.38);
    o.start(st); o.stop(st+.42);
  }
  tone(880,0); tone(1320,.13);
}catch(e){}
</script></body></html>"""


def ding_sound():
    """完成提示音（WebAudio 合成，无需音频文件；极小 iframe 承载）。"""
    import streamlit.components.v1 as components

    components.html(DING_HTML, height=6, width=6)


COPY_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
.cb{width:100%;min-height:40px;border-radius:10px;border:1px solid rgba(0,0,0,.18);
 background:#fff;color:#333;font-size:12.5px;font-weight:600;cursor:pointer;
 font-family:"Segoe UI Emoji","Microsoft YaHei UI",sans-serif;
 transition:all .16s ease;}
.cb:hover{border-color:__COLOR__;color:__COLOR__;background:__COLOR__14;}
</style></head><body>
<button id="cb" class="cb">📋 一键复制结论</button>
<script>
const btn=document.getElementById('cb');
btn.addEventListener('click',async()=>{
  const payload=__TEXT__;
  try{ await navigator.clipboard.writeText(payload); }
  catch(e){
    const ta=document.createElement('textarea'); ta.value=payload;
    document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
  }
  btn.textContent='✅ 已复制';
  setTimeout(()=>btn.textContent='📋 一键复制结论',1600);
});
</script></body></html>"""


def copy_button(text: str, color: str):
    """一键复制结论按钮（clipboard API，含降级方案）。"""
    import streamlit.components.v1 as components

    html = (COPY_HTML
            .replace("__COLOR__", color)
            .replace("__TEXT__", json.dumps(text, ensure_ascii=False)))
    components.html(html, height=46)


def _live_preview():
    """打字实时预览回调：用当前模型快速预判（BERT 较重，自动跳过防卡顿）。"""
    if not st.session_state.get("live_on"):
        st.session_state.pop("live_result", None)
        return
    run = st.session_state.get("selected_run")
    text = (st.session_state.get("review_text") or "").strip()
    if not run or not text:
        st.session_state.pop("live_result", None)
        return
    predictor = get_predictor(run)  # 走缓存，模型已预加载
    if predictor.is_bert:
        st.session_state["live_bert"] = True
        st.session_state.pop("live_result", None)
        return
    st.session_state.pop("live_bert", None)
    try:
        st.session_state["live_result"] = predictor.predict(text)
    except Exception:  # noqa: BLE001
        pass


def _render_live(pal: dict):
    """渲染实时预览迷你指示条（仅在开关打开时）。"""
    if not st.session_state.get("live_on"):
        return
    if st.session_state.get("live_bert"):
        st.caption("ℹ️ BERT 模型较重，实时预览已自动关闭，可直接点「开始分析」")
        return
    lr = st.session_state.get("live_result")
    if not lr:
        return
    if lr["num_classes"] == 5:
        name, emoji, color, _en = level_style(lr["label"], pal)
    else:
        name, emoji, color, _en = bin_style(lr["label"], pal)
    conf = lr["confidence"]
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin:10px 2px 2px;padding:9px 12px;'
        'border-radius:10px;background:var(--accent-softer);border:1px solid var(--line)">'
        f'<span style="font-size:18px">{emoji}</span><div style="flex:1">'
        f'<div style="font-size:12px;font-weight:700;color:{color}">实时倾向 · {name}</div>'
        '<div style="height:4px;border-radius:99px;background:var(--accent-soft);margin-top:5px">'
        f'<div style="height:100%;width:{conf*100:.1f}%;background:{color};border-radius:99px"></div></div></div>'
        f'<span style="font-family:Georgia,serif;font-size:13px;color:{color}">{conf:.1%}</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("实时预览为轻量预判，最终结论以「开始分析」为准")


# ================== 页面 1：情感分析 ==================
def page_analyze(theme_id: str):
    mode = st.session_state["ui_mode"]
    pal = resolve_palette(theme_id, mode)
    hero_block(
        "analyze",
        "读懂每一条影评的<em>心绪</em>",
        "当评论流过放映机的光，情绪便有了形状。输入一段中文评论，"
        "即刻得到情感极性、置信度，以及模型目光停留的词。",
        "CINEMOOD · EMOTIONAL INTELLIGENCE",
    )

    c_input, c_deck = st.columns([3.6, 1.55], gap="large")
    with c_input:
        with st.container(border=True):
            st.markdown(
                '<div class="card-heading"><span class="card-number">01</span><div>'
                '<div class="bento-title">写下此刻的评论</div>'
                '<div class="bento-hint">选择快捷示例或随机影评，也可直接输入</div></div></div>',
                unsafe_allow_html=True,
            )
            # ---- 分类快捷示例 ----
            cols = st.columns(len(EXAMPLES))
            for col, (name, sample) in zip(cols, EXAMPLES.items()):
                col.button(name, key=f"ex_{name}", on_click=_fill_example,
                           args=(sample,), width="stretch")
            # ---- 随机影评抽卡 ----
            st.markdown(
                '<div class="control-label" style="margin:16px 0 9px">🎲 随机影评抽卡</div>',
                unsafe_allow_html=True,
            )
            ensure_drawn()
            nonce = st.session_state.setdefault("draw_nonce", random.randint(1, 10 ** 6))
            dcols = st.columns(4)
            for i, (col, item) in enumerate(zip(dcols, st.session_state["drawn_pool"])):
                t = item["text"]
                dot = "🟢" if item["tag"] == "正面" else "🔴"
                lab = dot + (t[:12] + "…" if len(t) > 12 else t)
                col.button(lab, key=f"draw_{nonce}_{i}", on_click=_fill_example,
                           args=(t,), width="stretch", help=t)
            st.button("🔄 换一批", key=f"refresh_{nonce}", on_click=_draw_new, width="stretch")
            # ---- 文本输入（on_change 驱动实时预览）----
            st.session_state.setdefault(
                "review_text",
                "这部电影镜头语言极具美感，叙事克制而有力量，几位主演的表演细腻动人，结尾更是让人久久回味。",
            )
            text = st.text_area(
                "请输入中文评论", key="review_text", height=140,
                label_visibility="collapsed",
                placeholder="在这里输入评论，模型将分析它的情感倾向……",
                on_change=_live_preview,
            )
            _render_live(pal)
            analyze = st.button("开始分析  →", key="btn_analyze", type="primary", width="stretch")
    with c_deck:
        with st.container(border=True):
            st.markdown(
                '<div class="card-heading"><span class="card-number">02</span><div>'
                '<div class="bento-title">模型控制台</div>'
                '<div class="bento-hint">选择任务粒度与已训练的检查点</div></div></div>',
                unsafe_allow_html=True,
            )
            render_control()

    # 预加载当前模型（冷加载有 spinner，缓存命中零打扰）
    predictor = load_predictor(st.session_state.get("selected_run"))

    if analyze:
        st.session_state.pop("analyze_result", None)
        clicked = (text or "").strip()
        if not clicked:
            st.warning("请输入评论内容")
        elif not _has_valid_tokens(clicked):
            st.warning("输入未包含可分析的有效词语,无法判断")
        else:
            st.session_state["show_intro"] = True  # 触发开场放映仪式
            with st.spinner("模型推理中…"):
                r = predictor.predict(clicked)
            st.session_state["analyze_result"] = {
                "r": r, "run": predictor.run_name,
                "mode": st.session_state.get("task_mode", "二分类"),
                "text": clicked,
            }
            push_history(r, predictor.run_name, clicked)

    # 开场仪式：pop 取值后立即移除（当前帧仍渲染，CSS 自动淡出）
    if st.session_state.pop("show_intro", False):
        intro_overlay()

    # 严格路径渲染结论（模式/模型必须匹配）
    res = st.session_state.get("analyze_result")
    if res is not None:
        if (res["mode"] == st.session_state.get("task_mode", "二分类")
                and res["run"] == st.session_state.get("selected_run")):
            _render_analysis(pal, res["r"], res["text"], res["run"])
        else:
            st.session_state.pop("analyze_result", None)

    render_history(pal)
    page_footer()


def ticket_card(r: dict, run_name: str, pal: dict):
    """电影票根结果卡：撕齿、座位号、条形码与出票动画。"""
    if r["num_classes"] == 5:
        name, emoji, color, en = level_style(r["label"], pal)
    else:
        name, emoji, color, en = bin_style(r["label"], pal)
    seat = f"{r['label'] + 1:02d}"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    st.markdown(
        '<div class="ticket"><div class="ticket-head">'
        f'<span class="ticket-emoji">{emoji}</span>'
        f'<div><div class="ticket-name" style="color:{color}">{name}</div>'
        f'<div class="ticket-en">{en}</div></div>'
        f'<div class="ticket-meta"><div class="ticket-seat">{seat}</div>'
        '<small>SEAT 座位号</small></div></div>'
        '<hr class="ticket-divider"><div class="ticket-grid">'
        f'<div class="tg-item">放映模型<b style="color:var(--ink)">{run_name}</b></div>'
        f'<div class="tg-item">置信度<b style="color:{color}">{r["confidence"]:.1%}</b></div>'
        f'<div class="tg-item">放映时间<b style="color:var(--ink)">{now}</b></div>'
        '</div><div class="barcode"></div></div>',
        unsafe_allow_html=True,
    )


def _render_analysis(pal: dict, r: dict, text: str, run_name: str):
    """渲染一次成功预测：氛围光晕、票根、仪表盘、概率、注意力、复制与导出。"""
    if r["num_classes"] == 5:
        name, emoji, color, en = level_style(r["label"], pal)
    else:
        name, emoji, color, en = bin_style(r["label"], pal)

    # ---- 结果氛围光晕（随正/负变色，平滑过渡）----
    st.markdown(
        '<div class="mood-glow" style="background:radial-gradient(circle at 50% 112%,'
        f'{_rgba(color, .30)} 0, transparent 56%)"></div>',
        unsafe_allow_html=True,
    )

    # ---- 票根 + 仪表盘并排 ----
    t1, t2 = st.columns([2, 1.15], gap="large")
    with t1:
        ticket_card(r, run_name, pal)
    with t2:
        st.markdown(
            '<div class="control-label" style="margin:8px 4px 6px">情感置信度仪表盘</div>',
            unsafe_allow_html=True,
        )
        gauge_chart(r["confidence"], color)

    # ---- 概率明细 ----
    if r["num_classes"] == 5:
        pcols = st.columns(5)
        for i, (n, _e, _en) in enumerate(LEVEL_META):
            pcols[i].metric(f"{n}概率", f"{r['probs'][n]:.1%}")
    else:
        c1, c2 = st.columns(2)
        c1.metric("负面概率", f"{r['probs']['负面']:.1%}")
        c2.metric("正面概率", f"{r['probs']['正面']:.1%}")

    # ---- 注意力：下划线粗细 + 透明度双映射，悬停看具体权重 ----
    if r["attn_weights"] is not None:
        with st.container(border=True):
            st.markdown(
                '<div class="card-heading"><span class="card-number">03</span><div>'
                '<div class="bento-title">模型的目光 · 注意力权重</div>'
                '<div class="bento-hint">底色越深、下划线越粗代表越关注；悬停词语查看具体权重</div>'
                '</div></div>',
                unsafe_allow_html=True,
            )
            cr = _theme_c_rgb(pal)
            weights = r["attn_weights"]
            wmax = max(weights) if max(weights) > 0 else 1.0
            spans = []
            for w, wt in zip(r["tokens"], weights):
                ratio = wt / wmax
                alpha = 0.10 + 0.68 * ratio
                bw = 1 + 5 * ratio
                spans.append(
                    f'<span class="attn-word" title="{w}：{wt:.1%}" '
                    f'style="background-color:rgba({cr},{alpha:.2f});border-bottom-width:{bw:.1f}px">{w}</span>'
                )
            st.markdown('<div style="line-height:2.2">' + " ".join(spans) + "</div>",
                        unsafe_allow_html=True)
            top = sorted(zip(r["tokens"], weights), key=lambda x: -x[1])[:6]
            chips = " ".join(f'<span class="attn-chip">{w} · {wt:.0%}</span>' for w, wt in top)
            st.markdown(
                f'<div style="margin-top:10px;color:var(--ink-3);font-size:11.5px">注意力最高的词：{chips}</div>',
                unsafe_allow_html=True,
            )
    elif "bert" in run_name.lower():
        st.info("当前加载的是 BERT 模型，不提供词级注意力高亮。可在控制台选择 Bi-LSTM+Attention 模型获得关键词高亮。")
    else:
        st.info("当前加载的是基础 Bi-LSTM（无注意力层）。可在控制台选择 Bi-LSTM+Attention 模型获得关键词高亮。")

    # ---- 复制 / 导出 ----
    copy_txt = (
        "【CINEMOOD 情绪放映室】\n"
        f"评论：{text}\n结论：{name}（{en}）\n"
        f"置信度：{r['confidence']:.1%}\n模型：{run_name}"
    )
    cc1, cc2 = st.columns(2, gap="small")
    with cc1:
        copy_button(copy_txt, color)
    with cc2:
        st.download_button(
            "📄 导出结论 TXT", data=copy_txt.encode("utf-8"),
            file_name="cinemood_result.txt", width="stretch",
        )


# ================== 历史海报墙 ==================
_EMOJI_OF = {
    "非常负面": "😡", "负面": "😞", "中性": "😐",
    "正面": "🙂", "非常正面": "🤩",
}


def render_history(pal: dict):
    """本会话历史海报墙：可点击回看、清空、导出 CSV。"""
    hist = st.session_state.get("history", [])
    if not hist:
        return
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        h1.markdown(
            '<div class="card-heading" style="margin:2px 0 6px"><span class="card-number">04</span><div>'
            '<div class="bento-title">胶片海报墙 · 本会话分析记录</div>'
            '<div class="bento-hint">点击任意卡片回看该评论</div></div></div>',
            unsafe_allow_html=True,
        )
        h2.button("🗑 清空历史", on_click=_clear_history, width="stretch")
        n = min(len(hist), 6)
        hcols = st.columns(n)
        for i in range(n):
            item = hist[i]
            em = _EMOJI_OF.get(item["polarity"], "•")
            hcols[i].button(
                f"{em} {item['polarity']} {item['confidence']:.0%}",
                key=f"hist_{i}", on_click=_recall_history, args=(i,),
                width="stretch",
                help=f"{item['time']} · {item['run']}\n{item['text']}",
            )
        hdf = pd.DataFrame([
            {"时间": h["time"], "评论": h["text"], "情感": h["polarity"],
             "置信度": f"{h['confidence']:.1%}", "模型": h["run"]}
            for h in hist
        ])
        st.download_button(
            "📊 导出历史 CSV",
            data=hdf.to_csv(index=False).encode("utf-8-sig"),
            file_name="cinemood_history.csv", width="stretch",
        )
    if st.session_state.get("sound_on"):
        ding_sound()


# ================== 页面 2：实验仪表盘 ==================
def page_dashboard(theme_id: str):
    mode = st.session_state["ui_mode"]
    pal = resolve_palette(theme_id, mode)
    df = load_summary_csv()
    df5 = load_summary_csv_5class()
    n_bin = len(df) if df is not None else 0
    n_5c = len(df5) if df5 is not None else 0
    if n_bin:
        title_html = f"{n_bin} 组实验的<em>全景</em>"
        sub = (f"二分类 {n_bin} 组对比实验"
               + (f"与五级分类 {n_5c} 组拓展实验" if n_5c else "与五级分类拓展实验")
               + "，集中呈现训练曲线、混淆矩阵、超参数与模型结构。")
    else:
        title_html = "全部实验的<em>全景</em>"
        sub = "二分类与五级分类实验，集中呈现训练曲线、混淆矩阵、超参数与模型结构。"
    hero_block("dashboard", title_html, sub, "EXPERIMENT ARCHIVE · EVIDENCE")

    # ---- 顶部指标 Bento ----
    if df is not None and len(df):
        # 最佳模型按外部电影评论 F1 选取（idxmax 自动跳过空值），缺该列则退回同域 test_f1
        if "ext_movie_f1" in df.columns and df["ext_movie_f1"].notna().any():
            best = df.loc[df["ext_movie_f1"].idxmax()]
            movie_f1_txt = f"{float(best['ext_movie_f1']):.4f}"
        else:
            best = df.loc[df["test_f1"].idxmax()]
            movie_f1_txt = "—"
        size_txt = (str(int(best["test_size"]))
                    if "test_size" in df.columns and pd.notna(best.get("test_size")) else "906")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("最佳电影评论 F1", movie_f1_txt)
        m2.metric("同域测试准确率", f"{best['test_acc']:.4f}")
        m3.metric("对比实验组数", f"{len(df)} 组")
        m4.metric("测试集规模", f"{size_txt} 条")
        st.markdown(
            '<div class="bento" style="margin:14px 0 10px;display:flex;align-items:center;gap:12px;flex-wrap:wrap">'
            '<span class="card-number">BEST</span><b style="color:var(--ink)">当前最佳模型</b>'
            f'<span style="color:var(--accent);font-weight:700">{best["run_name"]}</span>'
            f'<span style="color:var(--ink-3);font-size:11.5px">电影F1={movie_f1_txt} · 同域P={best["test_precision"]:.4f} · '
            f'R={best["test_recall"]:.4f} · Acc={best["test_acc"]:.4f}</span></div>',
            unsafe_allow_html=True,
        )

    tab_table, tab_curves, tab_attn, tab_5c, tab_model = st.tabs(
        ["超参对比总表", "训练曲线与混淆矩阵", "注意力热力图", "五级分类实验", "模型结构"]
    )
    with tab_table:
        if df is not None and len(df):
            show = df.copy()
            show.insert(0, "★", "")
            # ★ 与顶部"当前最佳"一致：优先按外部电影评论 F1，缺列退回同域 test_f1
            if "ext_movie_f1" in show.columns and show["ext_movie_f1"].notna().any():
                show.loc[df["ext_movie_f1"].idxmax(), "★"] = "★"
            else:
                show.loc[df["test_f1"].idxmax(), "★"] = "★"
            # 标注哪些 run 在 outputs/ 下有随包检查点（可直接在分析页选用）
            available = set(list_model_runs())
            show["随包可用"] = show["run_name"].map(lambda r: "✔" if r in available else "")
            st.dataframe(show, width="stretch", hide_index=True, height=420)
            st.caption("★ 列为电影评论 F1 最高组；「随包可用」指 outputs/ 下有对应检查点；完整数据见 experiments_summary.csv")
        else:
            st.warning("尚未找到 outputs/experiments_summary.csv，请先完成训练实验。")

    with tab_curves:
        # 仅列二分类曲线：显式排除五级 _5c_curves.png，避免混入五级实验
        runs = sorted({p[:-len("_curves.png")] for p in os.listdir(OUT_DIR)
                       if p.endswith("_curves.png") and not p.endswith("_5c_curves.png")}) \
            if os.path.isdir(OUT_DIR) else []
        best_run = best["run_name"] if "best" in locals() else (runs[0] if runs else None)
        if runs:
            for run in runs:
                # 默认展开当前最佳模型那一组，而非固定第一个
                with st.expander(f"实验 · {run}", expanded=(run == best_run)):
                    c1, c2 = st.columns(2)
                    curves = os.path.join(OUT_DIR, f"{run}_curves.png")
                    conf = os.path.join(OUT_DIR, f"{run}_confusion.png")
                    if os.path.exists(curves):
                        c1.image(curves, caption="训练/验证损失与准确率曲线")
                    if os.path.exists(conf):
                        c2.image(conf, caption="测试集混淆矩阵")
        else:
            st.info("outputs/ 下暂无训练曲线图。")

    with tab_attn:
        attn_imgs = sorted(p for p in os.listdir(OUT_DIR)
                           if p.startswith("attention_") and p.endswith(".png")) \
            if os.path.isdir(OUT_DIR) else []
        if attn_imgs:
            a1, a2 = st.columns(2)
            for i, img in enumerate(attn_imgs[:6]):
                (a1 if i % 2 == 0 else a2).image(os.path.join(OUT_DIR, img), caption=img)
        else:
            st.info("暂无注意力热力图。")

    with tab_5c:
        df5 = load_summary_csv_5class()
        if df5 is not None and len(df5):
            best5 = df5.loc[df5["test_macro_f1"].idxmax()]
            b1, b2, b3 = st.columns(3)
            b1.metric("最佳测试 macro-F1", f"{best5['test_macro_f1']:.4f}")
            b2.metric("对应测试准确率", f"{best5['test_acc']:.4f}")
            b3.metric("实验组数", f"{len(df5)} 组")
            show5 = df5.copy()
            show5.insert(0, "★", "")
            show5.loc[df5["test_macro_f1"].idxmax(), "★"] = "★"
            st.dataframe(show5, width="stretch", hide_index=True)
            # 数据规模读 test_size 列：普通五级为 5 万条，5c300k 为 30 万条
            if "test_size" in df5.columns:
                sizes = sorted({int(x) for x in df5["test_size"].dropna()})
                size_note = "、".join(f"{s/10000:g} 万条" for s in sizes)
            else:
                size_note = "5 万条"
            st.caption(
                f"拓展任务：豆瓣短评 1–5 星映射五类，数据 {size_note}；当前最佳：{best5['run_name']}。"
                "相邻星级语义连续，细粒度分类难度高，macro-F1 偏低属正常。"
            )
            runs5 = sorted({p[:-len("_5c_curves.png")] for p in os.listdir(OUT_DIR)
                            if p.endswith("_5c_curves.png")}) if os.path.isdir(OUT_DIR) else []
            for run in runs5:
                with st.expander(f"五级实验 · {run}", expanded=(run == runs5[0])):
                    c1, c2 = st.columns(2)
                    curves = os.path.join(OUT_DIR, f"{run}_5c_curves.png")
                    conf = os.path.join(OUT_DIR, f"{run}_5c_confusion.png")
                    if os.path.exists(curves):
                        c1.image(curves, caption="训练/验证损失与 macro-F1 曲线")
                    if os.path.exists(conf):
                        c2.image(conf, caption="5×5 混淆矩阵")
        else:
            st.info("尚未运行五级分类实验（运行 src/train_5class.py 后展示）。")

    with tab_model:
        st.markdown(
            """
**1. 基础模型 Bi-LSTM**（`src/models/bilstm.py`）

```
输入 [B,128] 整数序列
  → Embedding(vocab,300)
  → Bi-LSTM(hidden=128,双向)，拼接 256 维
  → mask 平均池化
  → Dropout(0.3~0.5)
  → Linear(256→2)
```

**2. Bi-LSTM + Bahdanau Attention**（`src/models/attn_bilstm.py`）

```
Bi-LSTM 输出 [B,128,256]
  → score_t = vᵀ·tanh(W·h_t)
  → PAD 位置置 -inf 后 softmax
  → context = Σ α_t·h_t
  → Dropout → Linear(256→2)
```

**3. BERT**（`src/models/bert.py`）

```
hfl/chinese-roberta-wwm-ext（12 层 Transformer，hidden 768，权重在 models/bert-base）
  → 取 [ CLS ] 池化输出
  → Dropout(0.1)
  → Linear(768→类别数)
```
BERT 不输出词级注意力权重，故 BERT 模式下界面不画关键词高亮。

**4. 训练设置**：CrossEntropyLoss + Adam；种子 42；早停 patience=3
并恢复最佳权重；数据 8:1:1，词汇表仅由训练集构建（防泄漏）。
"""
        )
    page_footer()


# ================== 页面 3：批量分析 ==================
def _polarity_scale(pal: dict, is_5c: bool):
    """极性 → 颜色的 Altair 色阶（跟随当前色板）。"""
    if is_5c:
        return alt.Scale(domain=[m[0] for m in LEVEL_META], range=pal["level_colors"])
    return alt.Scale(domain=["负面", "正面"], range=[pal["neg"], pal["pos"]])


def _donut_chart(valid_df, pal: dict, is_5c: bool):
    """情感占比环形图。"""
    cnt = valid_df.groupby("polarity").size().reset_index(name="数量")
    pie = alt.Chart(cnt).mark_arc(innerRadius=52, outerRadius=88, padAngle=0.02).encode(
        theta="数量:Q",
        color=alt.Color("polarity:N", scale=_polarity_scale(pal, is_5c),
                        legend=alt.Legend(title="情感")),
        tooltip=["polarity", "数量"],
    ).properties(height=270)
    st.altair_chart(pie, width="stretch")


def _scatter_chart(valid_df, pal: dict, is_5c: bool):
    """置信度散点图（可悬停、缩放）。"""
    sc = alt.Chart(valid_df).mark_circle(size=78, opacity=.85).encode(
        x=alt.X("序号:Q", axis=alt.Axis(format="d", tickMinStep=1)),
        y=alt.Y("confidence:Q", scale=alt.Scale(domain=[0, 1]), title="置信度"),
        color=alt.Color("polarity:N", scale=_polarity_scale(pal, is_5c)),
        tooltip=["序号", "polarity",
                 alt.Tooltip("confidence:Q", format=".1%"), "text"],
    ).properties(height=300).interactive()
    st.altair_chart(sc, width="stretch")


def _read_csv_any(up) -> pd.DataFrame:
    """依次尝试 UTF-8 → GBK（Excel 普通“CSV”）→ UTF-16，都失败再报中文提示。"""
    raw = up.getvalue()
    for enc in ("utf-8-sig", "gbk", "utf-16"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except UnicodeError:
            continue
    raise ValueError("无法识别文件编码，请在 Excel 中另存为“CSV UTF-8”后重新上传")


def page_batch(theme_id: str):
    mode = st.session_state["ui_mode"]
    pal = resolve_palette(theme_id, mode)
    hero_block(
        "batch",
        "千百条心声，<em>一场映毕</em>",
        "上传含 text 列的 CSV，或粘贴多行评论。批量预测、图表统计并下载结果。",
        "BATCH STUDIO · COLLECTIVE EMOTION",
    )

    with st.container(border=True):
        st.markdown(
            '<div class="card-heading"><span class="card-number">01</span><div>'
            '<div class="bento-title">任务模式与模型</div>'
            '<div class="bento-hint">批量任务与单句分析共用同一套模型配置</div></div></div>',
            unsafe_allow_html=True,
        )
        cd1, cd2 = st.columns([1.2, 1.8], gap="large")
        with cd1:
            render_control()
        with cd2:
            st.markdown(
                '<div style="color:var(--ink-2);font-size:12px;line-height:2;padding:6px 0">'
                '<b style="color:var(--ink)">批量处理说明</b><br>'
                '支持二分类与五级分类。CSV 需包含 <b>text</b> 列；'
                '也可在粘贴区直接输入，每行一条。</div>',
                unsafe_allow_html=True,
            )

    predictor = load_predictor(st.session_state.get("selected_run"))
    texts = []
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-heading"><span class="card-number">02</span><div>'
                '<div class="bento-title">上传 CSV</div>'
                '<div class="bento-hint">需包含 text 列，适合较大集合</div></div></div>',
                unsafe_allow_html=True,
            )
            up = st.file_uploader("上传 CSV(UTF-8 编码,含 text 列)", type=["csv"])
        if up is not None:
            try:
                df = _read_csv_any(up)
                if "text" not in df.columns:
                    st.error(f"未找到 text 列，实际列：{list(df.columns)}")
                else:
                    texts = df["text"].dropna().astype(str).tolist()
                    st.info(f"已读取 {len(texts)} 条评论")
            except Exception as e:  # noqa: BLE001
                st.error(f"CSV 解析失败：{e}")
    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-heading"><span class="card-number">03</span><div>'
                '<div class="bento-title">粘贴多行评论</div>'
                '<div class="bento-hint">每行一条，适合快速体验</div></div></div>',
                unsafe_allow_html=True,
            )
            pasted = st.text_area(
                "粘贴评论",
                value="屏幕效果非常好,系统流畅,值得购买。\n电池太不耐用,半天就没电,后悔买了。",
                height=150, label_visibility="collapsed",
            )
            run_batch = st.button("开始批量预测  →", type="primary", width="stretch")

    # 粘贴内容：点“开始批量预测”时固定到 session；粘贴框被清空时一并清除。
    # 这样改筛选/切页面后粘贴结果不会消失（上传的 CSV 文本则无需点按钮）。
    pasted_lines = [ln.strip() for ln in pasted.splitlines() if ln.strip()]
    if run_batch:
        st.session_state["batch_pasted"] = pasted_lines
    if not pasted.strip():
        st.session_state.pop("batch_pasted", None)
    texts += st.session_state.get("batch_pasted", [])
    if not texts:
        st.info("请上传 CSV 或粘贴评论后点击批量预测")
        page_footer()
        return

    # ---- 同一模型 + 同一批输入不重复推理：结果缓存 ----
    cache_key = (predictor.run_name, tuple(texts))
    if st.session_state.get("batch_key") == cache_key and "batch_bdf" in st.session_state:
        bdf = st.session_state["batch_bdf"]
    else:
        # 批量推理（分块 + 进度条，仅在缓存未命中时执行）
        valid_texts = [t for t in texts if _has_valid_tokens(t)]
        progress = st.progress(0.0, text=f"批量推理中… 共 {len(valid_texts)} 条有效评论")
        if valid_texts:
            labels, confs = [], []
            CHUNK = 64
            for i in range(0, len(valid_texts), CHUNK):
                pl, pc = predictor.predict_batch(valid_texts[i:i + CHUNK], batch_size=CHUNK)
                labels.extend(pl); confs.extend(pc)
                progress.progress(min((i + CHUNK) / max(len(valid_texts), 1), 1.0),
                                  text=f"批量推理中… {min(i+CHUNK,len(valid_texts))}/{len(valid_texts)}")
            if predictor.num_classes == 5:
                from preprocess_5class import CLASS_NAMES
                polarity_of = {k: v for k, v in enumerate(CLASS_NAMES)}
            else:
                polarity_of = {0: "负面", 1: "正面"}
            pred_map = {t: (polarity_of.get(l, str(l)), c)
                        for t, l, c in zip(valid_texts, labels, confs)}
            progress.progress(1.0, text=f"批量推理完成 · {len(valid_texts)} 条")
        else:
            pred_map = {}
            progress.progress(1.0, text="无有效评论可分析")

        # 组装 DataFrame：存完整文本（不截断），显示阶段再按需截断
        data_rows = []
        for seq, t in enumerate(texts, start=1):
            if t in pred_map:
                pol, conf = pred_map[t]
                data_rows.append({"序号": seq, "text": t, "polarity": pol, "confidence": conf})
            else:
                data_rows.append({"序号": seq, "text": t, "polarity": "无法判断", "confidence": None})
        bdf = pd.DataFrame(data_rows)
        st.session_state["batch_key"] = cache_key
        st.session_state["batch_bdf"] = bdf
    valid_df = bdf[bdf["confidence"].notna()].copy()
    is_5c = predictor.num_classes == 5
    n_invalid = len(bdf) - len(valid_df)

    st.markdown(
        '<div class="card-heading" style="margin:28px 0 12px"><span class="card-number">04</span><div>'
        f'<div class="bento-title">预测结果 · 共 {len(bdf)} 条</div>'
        '<div class="bento-hint">占比、置信度分布与逐条明细</div></div></div>',
        unsafe_allow_html=True,
    )

    # ---- 占比条（颜色用当前色板）----
    if len(valid_df):
        if is_5c:
            segs = ""
            for i, (n, _e, _en) in enumerate(LEVEL_META):
                cnum = int((valid_df["polarity"] == n).sum())
                w = cnum / len(valid_df) * 100
                segs += (f'<div class="ratio-seg" style="width:{w:.1f}%;background:{pal["level_colors"][i]}" '
                         f'title="{n} {cnum}">{round(w)}%</div>')
            st.markdown(f'<div class="ratio-bar">{segs}</div>', unsafe_allow_html=True)
            st.caption(" · ".join(
                f"{n} {int((valid_df['polarity']==n).sum())}" for n, _e, _en in LEVEL_META))
        else:
            n_pos = int((valid_df["polarity"] == "正面").sum())
            n_neg = len(valid_df) - n_pos
            pct_pos = n_pos / len(valid_df) * 100
            st.markdown(
                '<div class="ratio-bar">'
                f'<div class="ratio-seg" style="width:{pct_pos:.1f}%;background:{pal["pos"]}">正面 {n_pos}（{pct_pos:.0f}%）</div>'
                f'<div class="ratio-seg" style="width:{100-pct_pos:.1f}%;background:{pal["neg"]}">负面 {n_neg}（{100-pct_pos:.0f}%）</div></div>',
                unsafe_allow_html=True,
            )
    if n_invalid:
        st.caption(f"{n_invalid} 条为空或纯符号，已标注「无法判断」并跳过模型。")

    # ---- 图表：环形图 + 置信度散点 ----
    if len(valid_df):
        g1, g2 = st.columns([1, 1.5], gap="large")
        with g1:
            st.markdown('<div class="control-label" style="margin:4px">情感占比</div>',
                        unsafe_allow_html=True)
            _donut_chart(valid_df, pal, is_5c)
        with g2:
            st.markdown('<div class="control-label" style="margin:4px">置信度分布</div>',
                        unsafe_allow_html=True)
            _scatter_chart(valid_df, pal, is_5c)

    # ---- 筛选 + 明细表 ----
    opts = ["全部"] + list(valid_df["polarity"].unique())
    filt = st.selectbox("筛选极性", opts, key="batch_filter")
    show = bdf if filt == "全部" else bdf[bdf["polarity"] == filt]
    disp = pd.DataFrame({
        "序号": show["序号"],
        "评论": show["text"].map(lambda s: s if len(s) <= 200 else s[:200] + "…"),
        "情感极性": show["polarity"],
        "置信度": show["confidence"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}"),
    })
    st.dataframe(disp, width="stretch", hide_index=True)
    st.download_button(
        "下载预测结果 CSV",
        data=pd.DataFrame({
            "text": bdf["text"], "情感极性": bdf["polarity"],
            "置信度": bdf["confidence"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}"),
        }).to_csv(index=False).encode("utf-8-sig"),
        file_name="batch_predictions.csv", mime="text/csv", width="stretch",
    )
    page_footer()


# ================== 主入口：query 路由（page + theme + mode + task） ==================
def main():
    # ---- 页面 ----
    page = st.query_params.get("page", "analyze")
    if page not in {key for key, *_ in NAV_ITEMS}:
        page = "analyze"

    # ---- 主题（含 custom）----
    theme_id = st.query_params.get("theme", DEFAULT_THEME)
    if theme_id not in VALID_THEMES:
        theme_id = DEFAULT_THEME

    # 初始化外观默认值（session 落地）
    init_appearance()

    # ---- 明暗模式：query 优先（色点链接携带 mode），同步到 session ----
    qmode = st.query_params.get("mode")
    if qmode in ("light", "dark"):
        st.session_state["ui_mode"] = qmode
    mode = st.session_state["ui_mode"]

    # ---- 任务模式：query 恢复，跨页保持 ----
    task_param = st.query_params.get("task", "")
    if task_param == "five":
        st.session_state["task_mode"] = "五级分类"
    elif task_param == "binary":
        st.session_state["task_mode"] = "二分类"
    st.session_state.setdefault("task_mode", "二分类")

    # 氛围层（底层，先渲染）→ 全局样式 → 导航 → 页面
    ambient_layer()
    side_rails()
    inject_css(theme_id, mode)
    top_nav(page, theme_id, mode)

    if page == "analyze":
        page_analyze(theme_id)
    elif page == "dashboard":
        page_dashboard(theme_id)
    else:
        page_batch(theme_id)


if __name__ == "__main__":
    main()
