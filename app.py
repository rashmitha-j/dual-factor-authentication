
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.filedialog as filedialog
import tkinter.font as tkfont
import tkinter.messagebox as messagebox
import tkinter.ttk as ttk
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, os.path.dirname(__file__))

# ── Colours & constants ───────────────────────────────────────────────

BG       = "#1a1a2e"     
BG2      = "#16213e"      
BG3      = "#0f3460"      
CARD     = "#1e2a45"      
ACCENT   = "#00e5a0"     
ACCENT2  = "#3b8bd4"    
DANGER   = "#e85d24"     
TEXT     = "#e8e8e8"      
TEXT2    = "#9a9ab0"      
TEXT3    = "#6a6a80"    
BORDER   = "#2a3a5c"      

FONT_TITLE  = ("Segoe UI", 18, "bold")
FONT_HEAD   = ("Segoe UI", 13, "bold")
FONT_BODY   = ("Segoe UI", 11)
FONT_SMALL  = ("Segoe UI", 9)
FONT_MONO   = ("Consolas", 10)
FONT_BIG    = ("Segoe UI", 28, "bold")

CAM_W, CAM_H = 640, 480   


# ── Helper widgets ────────────────────────────────────────────────────

def _btn(parent, text, cmd, accent=False, danger=False, width=18):
    bg  = ACCENT  if accent else (DANGER if danger else CARD)
    fg  = "#0a1a12" if accent else TEXT
    hbg = "#00c488" if accent else (DANGER if danger else BG3)
    b = tk.Button(
        parent, text=text, command=cmd,
        bg=bg, fg=fg, activebackground=hbg, activeforeground=fg,
        relief="flat", bd=0, padx=14, pady=8,
        font=FONT_BODY, cursor="hand2", width=width,
    )
    return b


def _label(parent, text, size=11, color=TEXT, bold=False, **kw):
    font = ("Segoe UI", size, "bold" if bold else "normal")
    return tk.Label(parent, text=text, bg=kw.pop("bg", BG),
                    fg=color, font=font, **kw)


def _card(parent, **kw):
    return tk.Frame(parent, bg=CARD,
                    highlightbackground=BORDER,
                    highlightthickness=1, **kw)


def _sep(parent, orient="horizontal"):
    f = tk.Frame(parent, bg=BORDER,
                 height=1 if orient == "horizontal" else 0,
                 width=0 if orient == "horizontal" else 1)
    return f


# ── Main App ──────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Eye Blink Liveness Verification")
        self.geometry("1100x720")
        self.minsize(900, 620)
        self.configure(bg=BG)
        self.resizable(True, True)

        # Try to set taskbar icon
        try:
            self.iconbitmap(default="")
        except Exception:
            pass

        # ── Shared state ──────────────────────────────────────────────
        self.cfg = self._load_config()

        # Queue for background threads → UI
        self.q: queue.Queue = queue.Queue()

        # Camera / session state
        self._cam_running   = False
        self._cam_thread:   Optional[threading.Thread] = None
        self._verifier      = None
        self._session_active = False

        # Training state
        self._train_running = False
        self._train_thread: Optional[threading.Thread] = None

        self._build_ui()
        self._poll_queue()

    # ── Config ────────────────────────────────────────────────────────

    def _load_config(self) -> dict:
        defaults = {
            "model_path":   "models/eye_cnn.pkl",
            "dataset_path": "",
            "camera_idx":   0,
            "challenges":   3,
            "timeout":      15,
            "epochs":       15,
            "batch_size":   64,
            "lr":           0.001,
            "max_per_class": 0,
            "detector":     "auto",
            "eye_size":     24,
        }
        try:
            if os.path.isfile("config.json"):
                with open("config.json") as f:
                    saved = json.load(f)
                defaults.update(saved)
        except Exception:
            pass
        return defaults

    def _save_config(self):
        try:
            with open("config.json", "w") as f:
                json.dump(self.cfg, f, indent=2)
        except Exception:
            pass

    # ── Main UI build ─────────────────────────────────────────────────

    def _build_ui(self):
        # Sidebar
        self._build_sidebar()
        # Content area
        self._content = tk.Frame(self, bg=BG)
        self._content.pack(side="left", fill="both", expand=True)

        # Pages dict
        self._pages: dict[str, tk.Frame] = {}
        for name, builder in [
            ("verify",   self._build_verify_page),
            ("train",    self._build_train_page),
            ("settings", self._build_settings_page),
            ("about",    self._build_about_page),
        ]:
            page = tk.Frame(self._content, bg=BG)
            page.place(relx=0, rely=0, relwidth=1, relheight=1)
            self._pages[name] = page
            builder(page)

        self._show_page("verify")

    def _build_sidebar(self):
        sb = tk.Frame(self, bg=BG2, width=200)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)

        # Logo area
        logo_frame = tk.Frame(sb, bg=BG2, pady=24)
        logo_frame.pack(fill="x")
        tk.Label(logo_frame, text="Liveness",
                 bg=BG2, fg=ACCENT, font=("Segoe UI", 16, "bold")).pack()
        tk.Label(logo_frame, text="Eye Blink Verification",
                 bg=BG2, fg=TEXT3, font=FONT_SMALL).pack()

        _sep(sb).pack(fill="x", padx=16, pady=4)

        # Nav buttons
        self._nav_btns: dict[str, tk.Button] = {}
        nav_items = [
            ("verify",   "  Verify",     "Webcam liveness check"),
            ("train",    "  Train",      "Train CNN on MRL dataset"),
            ("settings", "  Settings",   "Configure model & camera"),
            ("about",    "  About",      "How it works"),
        ]
        for key, label, tip in nav_items:
            btn = tk.Button(
                sb, text=label, anchor="w",
                bg=BG2, fg=TEXT2, activebackground=BG3,
                activeforeground=TEXT, relief="flat", bd=0,
                padx=22, pady=12, font=FONT_BODY, cursor="hand2",
                command=lambda k=key: self._show_page(k),
            )
            btn.pack(fill="x")
            self._nav_btns[key] = btn

        # Bottom status
        self._status_var = tk.StringVar(value="")
        tk.Label(sb, textvariable=self._status_var,
                 bg=BG2, fg=TEXT3, font=FONT_SMALL,
                 wraplength=170, justify="left").pack(
                     side="bottom", padx=16, pady=16, anchor="w")

    def _show_page(self, name: str):
        for key, btn in self._nav_btns.items():
            btn.configure(
                bg=BG3 if key == name else BG2,
                fg=ACCENT if key == name else TEXT2,
                font=("Segoe UI", 11, "bold") if key == name else FONT_BODY,
            )
        self._pages[name].lift()

        if name == "verify" and not self._cam_running:
            self._start_camera_preview()
        elif name != "verify" and self._cam_running and not self._session_active:
            self._stop_camera()

    # ── VERIFY PAGE ───────────────────────────────────────────────────

    def _build_verify_page(self, page: tk.Frame):
        page.columnconfigure(0, weight=3)
        page.columnconfigure(1, weight=1)
        page.rowconfigure(1, weight=1)

        # Title bar
        bar = tk.Frame(page, bg=BG, pady=12, padx=20)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        _label(bar, "Liveness Verification", size=16, bold=True).pack(side="left")
        _label(bar, "Real-time eye blink challenge", size=10,
               color=TEXT3).pack(side="left", padx=14)

        # Camera feed
        cam_card = _card(page, padx=4, pady=4)
        cam_card.grid(row=1, column=0, padx=(16,8), pady=(0,16), sticky="nsew")

        self._cam_label = tk.Label(cam_card, bg="#000000",
                                    width=CAM_W, height=CAM_H)
        self._cam_label.pack(fill="both", expand=True)

        # Right panel
        right = tk.Frame(page, bg=BG)
        right.grid(row=1, column=1, padx=(8,16), pady=(0,16), sticky="nsew")
        right.rowconfigure(3, weight=1)

        # Session status card
        stat_card = _card(right, padx=16, pady=14)
        stat_card.pack(fill="x", pady=(0, 10))

        _label(stat_card, "Session Status", size=10, color=TEXT3,
               bg=CARD).pack(anchor="w")
        self._session_status_var = tk.StringVar(value="Not started")
        tk.Label(stat_card, textvariable=self._session_status_var,
                 bg=CARD, fg=ACCENT, font=("Segoe UI", 14, "bold")).pack(
                     anchor="w", pady=(4, 0))

        # Challenge card
        ch_card = _card(right, padx=16, pady=14)
        ch_card.pack(fill="x", pady=(0, 10))
        _label(ch_card, "Current Challenge", size=10, color=TEXT3,
               bg=CARD).pack(anchor="w")
        self._challenge_var = tk.StringVar(value="—")
        tk.Label(ch_card, textvariable=self._challenge_var,
                 bg=CARD, fg=TEXT, font=("Segoe UI", 13, "bold"),
                 wraplength=200, justify="left").pack(anchor="w", pady=(4,0))

        self._challenge_hint_var = tk.StringVar(value="Press Start to begin")
        tk.Label(ch_card, textvariable=self._challenge_hint_var,
                 bg=CARD, fg=TEXT2, font=FONT_SMALL,
                 wraplength=200, justify="left").pack(anchor="w")

        # Progress card
        prog_card = _card(right, padx=16, pady=14)
        prog_card.pack(fill="x", pady=(0, 10))
        _label(prog_card, "Progress", size=10, color=TEXT3, bg=CARD).pack(anchor="w")

        self._prog_var = tk.StringVar(value="0 / 0")
        tk.Label(prog_card, textvariable=self._prog_var,
                 bg=CARD, fg=TEXT, font=FONT_BODY).pack(anchor="w", pady=(4,0))

        self._prog_bar = ttk.Progressbar(prog_card, length=180,
                                          mode="determinate", maximum=100)
        self._prog_bar.pack(fill="x", pady=(6, 0))

        # Timer card
        timer_card = _card(right, padx=16, pady=14)
        timer_card.pack(fill="x", pady=(0, 10))
        _label(timer_card, "Time remaining", size=10, color=TEXT3,
               bg=CARD).pack(anchor="w")
        self._timer_var = tk.StringVar(value="—")
        tk.Label(timer_card, textvariable=self._timer_var,
                 bg=CARD, fg=ACCENT2, font=("Segoe UI", 20, "bold")).pack(
                     anchor="w", pady=(4, 0))

        # Stats row
        stats_frame = tk.Frame(right, bg=BG)
        stats_frame.pack(fill="x", pady=(0, 10))

        for var_name, label in [
            ("_stat_ear", "EAR"),
            ("_stat_cnn", "CNN"),
            ("_stat_blinks", "Blinks"),
        ]:
            sc = _card(stats_frame, padx=10, pady=8)
            sc.pack(side="left", fill="x", expand=True,
                    padx=(0,6) if label != "Blinks" else 0)
            _label(sc, label, size=9, color=TEXT3, bg=CARD).pack()
            var = tk.StringVar(value="—")
            setattr(self, var_name, var)
            tk.Label(sc, textvariable=var,
                     bg=CARD, fg=TEXT, font=("Segoe UI", 11, "bold")).pack()

        # Buttons
        btn_frame = tk.Frame(right, bg=BG)
        btn_frame.pack(fill="x", pady=(0, 0))

        self._verify_btn = _btn(btn_frame, "Start Verification",
                                 self._toggle_verification, accent=True, width=22)
        self._verify_btn.pack(fill="x", pady=(0, 8))

        

        # Result banner (hidden until session ends)
        self._result_banner = tk.Frame(right, bg=BG)
        self._result_banner.pack(fill="x", pady=(10, 0))

    # ── TRAIN PAGE ────────────────────────────────────────────────────

    def _build_train_page(self, page: tk.Frame):
        page.columnconfigure(0, weight=1)
        page.columnconfigure(1, weight=1)
        page.rowconfigure(2, weight=1)

        # Title
        bar = tk.Frame(page, bg=BG, pady=12, padx=20)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        _label(bar, "Train CNN Model", size=16, bold=True).pack(side="left")
        _label(bar, "MRL Eye Dataset", size=10,
               color=TEXT3).pack(side="left", padx=14)

        # Left: settings
        left = _card(page, padx=18, pady=16)
        left.grid(row=1, column=0, padx=(16,8), pady=(0,8), sticky="ew")

        _label(left, "Dataset Folder", size=10, color=TEXT3, bg=CARD).pack(anchor="w")
        ds_row = tk.Frame(left, bg=CARD)
        ds_row.pack(fill="x", pady=(4, 12))
        self._dataset_var = tk.StringVar(value=self.cfg.get("dataset_path", ""))
        ds_entry = tk.Entry(ds_row, textvariable=self._dataset_var,
                             bg=BG, fg=TEXT, insertbackground=TEXT,
                             relief="flat", font=FONT_BODY,
                             highlightbackground=BORDER,
                             highlightthickness=1)
        ds_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0,8))
        _btn(ds_row, "Browse...", self._browse_dataset, width=10).pack(side="left")

        # Param sliders
        params = [
            ("Epochs",         "epochs",       1,  50,  self.cfg["epochs"]),
            ("Batch size",     "batch_size",   8,  128, self.cfg["batch_size"]),
            ("Max per class",  "max_per_class",0, 10000, self.cfg["max_per_class"]),
        ]
        self._train_vars: dict[str, tk.IntVar] = {}
        for label, key, lo, hi, val in params:
            row = tk.Frame(left, bg=CARD)
            row.pack(fill="x", pady=4)
            _label(row, label, size=10, color=TEXT3, bg=CARD).pack(side="left")
            var = tk.IntVar(value=int(val))
            self._train_vars[key] = var
            val_lbl = tk.Label(row, textvariable=var,
                                bg=CARD, fg=ACCENT, font=FONT_BODY, width=6)
            val_lbl.pack(side="right")
            sc = tk.Scale(row, from_=lo, to=hi, orient="horizontal",
                           variable=var, bg=CARD, fg=TEXT,
                           troughcolor=BG, highlightthickness=0,
                           activebackground=ACCENT, showvalue=False,
                           sliderlength=16)
            sc.pack(side="right", fill="x", expand=True, padx=8)

        # LR
        lr_row = tk.Frame(left, bg=CARD)
        lr_row.pack(fill="x", pady=4)
        _label(lr_row, "Learning rate", size=10, color=TEXT3, bg=CARD).pack(side="left")
        self._lr_var = tk.StringVar(value=str(self.cfg["lr"]))
        tk.Entry(lr_row, textvariable=self._lr_var,
                  bg=BG, fg=TEXT, width=8, relief="flat",
                  highlightbackground=BORDER, highlightthickness=1,
                  font=FONT_MONO).pack(side="right", ipady=4)

        
        _sep(left).pack(fill="x", pady=12)

        btn_row = tk.Frame(left, bg=CARD)
        btn_row.pack(fill="x")
        self._train_btn = _btn(btn_row, "Start Training",
                                self._toggle_training, accent=True, width=16)
        self._train_btn.pack(side="left")
        _btn(btn_row, "Clear Log", self._clear_train_log, width=12).pack(
            side="left", padx=8)

        # Right: live metrics
        right = tk.Frame(page, bg=BG)
        right.grid(row=1, column=1, padx=(8,16), pady=(0,8), sticky="ew")
        right.columnconfigure(0, weight=1)
        right.columnconfigure(1, weight=1)

        metric_defs = [
            ("_m_epoch",   "Epoch",     "—"),
            ("_m_loss",    "Loss",      "—"),
            ("_m_acc",     "Accuracy",  "—"),
            ("_m_val_acc", "Val Acc",   "—"),
        ]
        for i, (attr, lbl, default) in enumerate(metric_defs):
            mc = _card(right, padx=12, pady=10)
            mc.grid(row=i//2, column=i%2,
                    padx=(0,4) if i%2==0 else 0,
                    pady=(0,6), sticky="ew")
            _label(mc, lbl, size=9, color=TEXT3, bg=CARD).pack(anchor="w")
            var = tk.StringVar(value=default)
            setattr(self, attr, var)
            tk.Label(mc, textvariable=var,
                     bg=CARD, fg=ACCENT,
                     font=("Segoe UI", 18, "bold")).pack(anchor="w")

        # Progress bar
        prog_card = _card(right, padx=12, pady=10)
        prog_card.grid(row=2, column=0, columnspan=2,
                       pady=(0,6), sticky="ew")
        _label(prog_card, "Training progress", size=9, color=TEXT3,
               bg=CARD).pack(anchor="w")
        self._train_prog = ttk.Progressbar(prog_card, length=300,
                                            mode="determinate", maximum=100)
        self._train_prog.pack(fill="x", pady=(6,0))
        self._train_prog_lbl = tk.StringVar(value="")
        tk.Label(prog_card, textvariable=self._train_prog_lbl,
                 bg=CARD, fg=TEXT3, font=FONT_SMALL).pack(anchor="w")

        # Training log
        log_card = _card(page, padx=0, pady=0)
        log_card.grid(row=2, column=0, columnspan=2,
                      padx=16, pady=(0,16), sticky="nsew")

        log_header = tk.Frame(log_card, bg=CARD, padx=16, pady=8)
        log_header.pack(fill="x")
        _label(log_header, "Training Log", size=10, color=TEXT3, bg=CARD).pack(
            side="left")

        self._train_log = tk.Text(
            log_card, bg=BG2, fg=TEXT, font=FONT_MONO,
            relief="flat", state="disabled",
            insertbackground=TEXT, selectbackground=BG3,
            height=10,
        )
        scrollbar = ttk.Scrollbar(log_card, command=self._train_log.yview)
        self._train_log.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._train_log.pack(fill="both", expand=True, padx=2, pady=2)

        # Tag colours for log
        self._train_log.tag_configure("accent",  foreground=ACCENT)
        self._train_log.tag_configure("info",    foreground=ACCENT2)
        self._train_log.tag_configure("warning", foreground="#ffb703")
        self._train_log.tag_configure("error",   foreground=DANGER)
        self._train_log.tag_configure("muted",   foreground=TEXT3)

    # ── SETTINGS PAGE ─────────────────────────────────────────────────

    def _build_settings_page(self, page: tk.Frame):
        page.columnconfigure(0, weight=1)
        page.columnconfigure(1, weight=1)

        bar = tk.Frame(page, bg=BG, pady=12, padx=20)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        _label(bar, "Settings", size=16, bold=True).pack(side="left")

        def _section(parent, title, row, col, colspan=1):
            c = _card(parent, padx=18, pady=16)
            c.grid(row=row, column=col, columnspan=colspan,
                   padx=(16 if col==0 else 8, 8 if col==0 else 16),
                   pady=(0,10), sticky="ew")
            _label(c, title, size=10, color=ACCENT, bg=CARD, bold=True).pack(
                anchor="w", pady=(0,10))
            _sep(c).pack(fill="x", pady=(0,10))
            return c

        def _row(parent, label, widget_factory):
            r = tk.Frame(parent, bg=CARD)
            r.pack(fill="x", pady=5)
            _label(r, label, size=10, color=TEXT2, bg=CARD).pack(
                side="left", fill="x", expand=True)
            widget_factory(r).pack(side="right")

        # Model & camera
        c1 = _section(page, "Model & Camera", 1, 0)
        self._s_model = tk.StringVar(value=self.cfg["model_path"])
        def _model_row(p):
            f = tk.Frame(p, bg=CARD)
            e = tk.Entry(f, textvariable=self._s_model, width=20,
                          bg=BG, fg=TEXT, relief="flat",
                          highlightbackground=BORDER, highlightthickness=1,
                          font=FONT_MONO)
            e.pack(side="left", ipady=5, padx=(0,4))
            _btn(f, "...", self._browse_model, width=3).pack(side="left")
            return f
        _row(c1, "Model file (.pkl)", _model_row)

        self._s_camera = tk.IntVar(value=self.cfg["camera_idx"])
        _row(c1, "Camera index",
             lambda p: tk.Spinbox(p, from_=0, to=9,
                                   textvariable=self._s_camera, width=5,
                                   bg=BG, fg=TEXT, relief="flat",
                                   highlightbackground=BORDER,
                                   highlightthickness=1))

        self._s_detector = tk.StringVar(value=self.cfg["detector"])
        for val, txt in [("auto","Auto"), ("mediapipe","MediaPipe"),
                          ("opencv","OpenCV Haar")]:
            tk.Radiobutton(
                c1, text=txt, variable=self._s_detector, value=val,
                bg=CARD, fg=TEXT2, selectcolor=BG,
                activebackground=CARD, activeforeground=TEXT,
                font=FONT_SMALL,
            ).pack(anchor="w")

        # Verification
        c2 = _section(page, "Verification", 1, 1)
        self._s_challenges = tk.IntVar(value=self.cfg["challenges"])
        _row(c2, "Number of challenges",
             lambda p: tk.Scale(p, from_=1, to=7,
                                 orient="horizontal",
                                 variable=self._s_challenges,
                                 bg=CARD, fg=TEXT, troughcolor=BG,
                                 highlightthickness=0, length=140, 
                                 activebackground=ACCENT, showvalue=True))

        self._s_timeout = tk.IntVar(value=self.cfg["timeout"])
        _row(c2, "Timeout per challenge (s)",
             lambda p: tk.Scale(p, from_=5, to=30,
                                 orient="horizontal",
                                 variable=self._s_timeout,
                                 bg=CARD, fg=TEXT, troughcolor=BG,
                                 highlightthickness=0, length=140,
                                 activebackground=ACCENT, showvalue=True))

        self._s_ear = tk.DoubleVar(value=0.21)
        _row(c2, "EAR closed threshold",
             lambda p: tk.Scale(p, from_=0.10, to=0.35, resolution=0.01,
                                 orient="horizontal",
                                 variable=self._s_ear,
                                 bg=CARD, fg=TEXT, troughcolor=BG,
                                 highlightthickness=0, length=140,
                                 activebackground=ACCENT, showvalue=True))

        # Save button
        save_card = _card(page, padx=18, pady=14)
        save_card.grid(row=2, column=0, columnspan=2,
                       padx=16, pady=(0,16), sticky="ew")
        btn_row = tk.Frame(save_card, bg=CARD)
        btn_row.pack()
        _btn(btn_row, "Save Settings", self._save_settings,
             accent=True, width=20).pack(side="left", padx=8)
        _btn(btn_row, "Reset to Defaults",
             self._reset_settings, width=20).pack(side="left")

        self._settings_status = tk.StringVar(value="")
        tk.Label(save_card, textvariable=self._settings_status,
                 bg=CARD, fg=ACCENT, font=FONT_SMALL).pack(pady=(8,0))

    # ── ABOUT PAGE ────────────────────────────────────────────────────

    def _build_about_page(self, page: tk.Frame):
        page.columnconfigure(0, weight=1)

        bar = tk.Frame(page, bg=BG, pady=12, padx=20)
        bar.grid(row=0, column=0, sticky="ew")
        _label(bar, "About", size=16, bold=True).pack(side="left")

        scroll_frame = tk.Frame(page, bg=BG)
        scroll_frame.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0,16))
        page.rowconfigure(1, weight=1)

        canvas = tk.Canvas(scroll_frame, bg=BG, highlightthickness=0)
        vsb    = ttk.Scrollbar(scroll_frame, orient="vertical",
                                command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=BG)
        win   = canvas.create_window((0,0), window=inner, anchor="nw")

        def _resize(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win, width=e.width)
        canvas.bind("<Configure>", _resize)
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))

        def _section_title(t):
            _label(inner, t, size=13, color=ACCENT, bold=True, bg=BG).pack(
                anchor="w", pady=(18,4))
            _sep(inner).pack(fill="x", pady=(0,8))

        def _para(t):
            tk.Label(inner, text=t, bg=BG, fg=TEXT2, font=FONT_BODY,
                     wraplength=700, justify="left").pack(anchor="w", pady=2)

        def _step(num, title, desc):
            row = tk.Frame(inner, bg=BG)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=str(num), bg=ACCENT, fg="#0a1a12",
                     font=("Segoe UI", 10, "bold"),
                     width=3, height=1).pack(side="left", padx=(0,12))
            col = tk.Frame(row, bg=BG)
            col.pack(side="left", fill="x", expand=True)
            _label(col, title, size=11, bold=True, bg=BG).pack(anchor="w")
            tk.Label(col, text=desc, bg=BG, fg=TEXT3, font=FONT_SMALL,
                     wraplength=650, justify="left").pack(anchor="w")

        # Content
        _label(inner, "Eye Blink Liveness Verification System",
               size=18, bold=True, bg=BG).pack(anchor="w", pady=(4,2))
        _para("CNN-based real-time liveness detection using MediaPipe face landmarks "
              "and a custom-trained open/closed eye classifier.")

        

    # ── CAMERA / VERIFY LOGIC ─────────────────────────────────────────

    def _start_camera_preview(self):
        """Start camera in preview mode (no challenge running)."""
        if self._cam_running:
            return
        self._cam_running = True
        self._cam_thread  = threading.Thread(
            target=self._camera_loop, daemon=True)
        self._cam_thread.start()

    def _stop_camera(self):
        self._cam_running = False

    def _toggle_verification(self):
        if self._session_active:
            self._session_active = False
            self._cam_running    = False
            self._verify_btn.configure(text="Start Verification",
                                        bg=ACCENT, fg="#0a1a12")
            self._session_status_var.set("Stopped")
            self._challenge_var.set("—")
            self._challenge_hint_var.set("Press Start to begin")
        else:
            # Check model exists
            model_path = self.cfg.get("model_path", "models/eye_cnn.pkl")
            if not os.path.isfile(model_path):
                messagebox.showwarning(
                    "Model not found",
                    f"Trained model not found at:\n{model_path}\n\n"
                    "Go to the Train tab first and train the CNN.",
                )
                return
            self._session_active = True
            self._cam_running    = True
            self._verify_btn.configure(text="Stop", bg=DANGER, fg=TEXT)
            self._session_status_var.set("Running…")
            self._challenge_var.set("Detecting face…")
            self._challenge_hint_var.set("Look at the camera")
            self._cam_thread = threading.Thread(
                target=self._verification_loop, daemon=True)
            self._cam_thread.start()

    def _camera_loop(self):
        """Simple preview loop — just shows camera feed, no challenges."""
        cap = cv2.VideoCapture(self.cfg.get("camera_idx", 0))
        if not cap.isOpened():
            self.q.put(("log", "error", "Camera not found. Check camera index in Settings."))
            self._cam_running = False
            return

        while self._cam_running:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            self._push_frame(frame)
            time.sleep(0.033)

        cap.release()
        self._show_placeholder()

    def _verification_loop(self):
        """Full verification session in a background thread."""
        try:
            from pipeline.verifier import LivenessVerifier

            verifier = LivenessVerifier(
                model_path=self.cfg.get("model_path", "models/eye_cnn.pkl"),
                num_challenges=self.cfg.get("challenges", 3),
                challenge_timeout=self.cfg.get("timeout", 15),
                display=False,
                eye_size=self.cfg.get("eye_size", 24),
            )

            # Monkey-patch verifier to send frames to our GUI
            _orig_loop = verifier._session_loop

            def _patched_loop(cap):
                from pipeline.landmark_detector import FaceLandmarkDetector
                from pipeline.blink_detector import BlinkDetector
                from challenge.engine import ChallengeEngine, ChallengeEvaluator
                import time as _time

                verifier.challenge_engine.reset()
                verifier.blink_detector.reset()

                challenge = verifier.challenge_engine.current
                if challenge:
                    verifier.evaluator.set_challenge(challenge)

                state = "waiting"
                challenge_start_t = None
                session_start_t   = _time.time()
                fps_t = _time.time()
                fps   = 0.0
                fc    = 0

                while self._cam_running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    fc += 1
                    if fc % 15 == 0:
                        fps = 15.0 / max(1e-6, _time.time() - fps_t)
                        fps_t = _time.time()

                    face = verifier.face_detector.detect(frame)
                    if face:
                        bf = verifier.blink_detector.process(face)

                        # Update stats in GUI
                        self.q.put(("stat_ear", f"{bf.ear:.3f}"))
                        self.q.put(("stat_cnn",
                                    "Open" if bf.cnn_state == 1 else "Closed"))
                        self.q.put(("stat_blinks", str(bf.total_blinks)))

                        if state == "waiting":
                            state = "active"
                            challenge_start_t = _time.time()
                            self.q.put(("session_status", "Active"))

                        elif state == "active":
                            time_left = (verifier.challenge_timeout
                                         - (_time.time() - challenge_start_t))
                            done, total = verifier.challenge_engine.progress
                            pct = int(done / max(total, 1) * 100)

                            if challenge:
                                self.q.put(("challenge",
                                            challenge.display_text,
                                            challenge.hint_text))
                            self.q.put(("progress", f"{done}/{total}", pct))
                            self.q.put(("timer", f"{max(0,time_left):.1f}s"))

                            if time_left <= 0:
                                state = "fail"
                                break

                            if verifier.evaluator.evaluate(bf):
                                next_ch = verifier.challenge_engine.advance()
                                if verifier.challenge_engine.is_complete:
                                    state = "pass"
                                    break
                                elif next_ch:
                                    challenge = next_ch
                                    verifier.evaluator.set_challenge(challenge)
                                    challenge_start_t = _time.time()

                    # Draw overlay on frame
                    if face:
                        self._draw_verify_overlay(frame, bf, challenge,
                                                    verifier, challenge_start_t)
                    self._push_frame(frame)
                    _time.sleep(0.01)

                elapsed = _time.time() - session_start_t
                done, total = verifier.challenge_engine.progress
                passed  = (state == "pass")
                base    = done / max(total, 1)
                conf    = base * 0.7 + max(0, 1.0 - elapsed/(total*15+1e-6)) * 0.3

                from pipeline.verifier import SessionResult
                return SessionResult(
                    passed=passed,
                    challenges_passed=done,
                    challenges_total=total,
                    total_blinks=verifier.blink_detector.total_blinks,
                    elapsed_s=round(elapsed, 2),
                    confidence_score=round(conf, 3),
                    failure_reason="" if passed else "timeout",
                )

            cap = cv2.VideoCapture(self.cfg.get("camera_idx", 0))
            if not cap.isOpened():
                self.q.put(("session_status", "Camera error"))
                return

            result = _patched_loop(cap)
            cap.release()
            verifier.face_detector.close()

            # Show result
            if result.passed:
                self.q.put(("session_result", True,
                            f"VERIFIED  ✓\n"
                            f"{result.challenges_passed}/{result.challenges_total} challenges  "
                            f"· {result.total_blinks} blinks  "
                            f"· {result.elapsed_s:.1f}s  "
                            f"· conf {result.confidence_score:.2f}"))
            else:
                self.q.put(("session_result", False,
                            f"FAILED  ✗\n"
                            f"{result.challenges_passed}/{result.challenges_total} challenges  "
                            f"· {result.elapsed_s:.1f}s"))

        except Exception as e:
            self.q.put(("session_status", f"Error: {e}"))
            import traceback; traceback.print_exc()
        finally:
            self._session_active = False
            self._cam_running    = False
            self.q.put(("verify_done",))

    def _draw_verify_overlay(self, frame, bf, challenge,
                              verifier, challenge_start_t):
        """Draw minimal HUD directly on the frame before sending to GUI."""
        if challenge is None or challenge_start_t is None:
            return
        import time as _t
        h, w = frame.shape[:2]
        time_left = verifier.challenge_timeout - (_t.time() - challenge_start_t)
        done, total = verifier.challenge_engine.progress

        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (w, 80), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Challenge text
        cv2.putText(frame, challenge.display_text,
                    (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0,229,160), 2, cv2.LINE_AA)
        cv2.putText(frame, challenge.hint_text,
                    (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (160,160,160), 1, cv2.LINE_AA)

        # Timer bar
        bar_w = w - 28
        frac  = max(0.0, time_left / verifier.challenge_timeout)
        fill  = int(bar_w * frac)
        color = (0,210,90) if frac > 0.4 else (0,185,220) if frac > 0.15 else (60,60,220)
        cv2.rectangle(frame, (14, 68), (14+bar_w, 76), (50,50,50), -1)
        cv2.rectangle(frame, (14, 68), (14+fill, 76), color, -1)

        # Progress dots
        for i in range(total):
            c = (0,210,90) if i < done else ((0,185,220) if i == done else (80,80,80))
            cv2.circle(frame, (w-20 - (total-1-i)*22, 24), 7, c, -1)

        # EAR / CNN
        ear_col = (0,210,90) if bf.ear > 0.21 else (60,60,220)
        cv2.putText(frame, f"EAR {bf.ear:.3f}",
                    (14, h-14), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    ear_col, 1, cv2.LINE_AA)

    def _run_demo(self):
        """Run the headless simulation demo."""
        def _demo_thread():
            try:
                model_path = self.cfg.get("model_path", "models/eye_cnn.pkl")
                if not os.path.isfile(model_path):
                    self.q.put(("msg", "warning",
                                "Model not found",
                                "Train the model first (Train tab)."))
                    return
                from pipeline.verifier import LivenessVerifier
                from demos.simulation import run_simulation
                import cv2 as _cv2
                _cv2.imshow=lambda*a:None; _cv2.waitKey=lambda*a:0
                _cv2.namedWindow=lambda*a:None; _cv2.resizeWindow=lambda*a:None
                _cv2.destroyAllWindows=lambda*a:None
                verifier = LivenessVerifier(model_path=model_path,
                    num_challenges=self.cfg.get("challenges",3),
                    display=False)
                self.q.put(("session_status","Demo running…"))
                result = run_simulation(verifier)
                status = "VERIFIED ✓" if result.passed else "FAILED ✗"
                self.q.put(("session_result", result.passed,
                    f"{status}\n{result.challenges_passed}/"
                    f"{result.challenges_total} challenges · "
                    f"{result.total_blinks} blinks · "
                    f"{result.elapsed_s:.1f}s"))
            except Exception as e:
                self.q.put(("session_status",f"Demo error: {e}"))
        threading.Thread(target=_demo_thread, daemon=True).start()

    # ── TRAINING LOGIC ────────────────────────────────────────────────

    def _toggle_training(self):
        if self._train_running:
            self._train_running = False
            self._train_btn.configure(text="Start Training",
                                       bg=ACCENT, fg="#0a1a12")
            self._log("Training stopped by user.", "warning")
            return

        dataset_path = self._dataset_var.get().strip()
        synthetic    = self._synthetic_var.get()

        if not synthetic and not dataset_path:
            messagebox.showwarning(
                "No dataset",
                "Please select your MRL dataset folder,\n"
                "or tick 'Use synthetic data'."
            )
            return

        if not synthetic and not os.path.isdir(dataset_path):
            messagebox.showerror("Folder not found",
                                  f"Dataset folder not found:\n{dataset_path}")
            return

        self._train_running = True
        self._train_btn.configure(text="Stop Training", bg=DANGER, fg=TEXT)

        # Read params
        params = {
            "data_root":     dataset_path,
            "use_synthetic": synthetic,
            "epochs":        self._train_vars["epochs"].get(),
            "batch_size":    self._train_vars["batch_size"].get(),
            "lr":            float(self._lr_var.get()),
            "max_per_class": self._train_vars["max_per_class"].get(),
            "image_size":    self.cfg.get("eye_size", 24),
            "model_out":     self.cfg.get("model_path","models/eye_cnn.pkl"),
        }

        # Save dataset path to config
        self.cfg["dataset_path"] = dataset_path
        self._save_config()

        self._train_thread = threading.Thread(
            target=self._train_worker, args=(params,), daemon=True)
        self._train_thread.start()

    def _train_worker(self, params: dict):
        """Run training in a background thread, posting updates to queue."""
        try:
            self.q.put(("log", "info",
                        f"Starting training… epochs={params['epochs']} "
                        f"batch={params['batch_size']}"))

            # Intercept stdout/stderr
            import io, contextlib, sys as _sys

            # Override train.py's print to capture log
            import builtins
            _orig_print = builtins.print

            def _capture_print(*args, **kwargs):
                msg = " ".join(str(a) for a in args)
                tag = ("accent" if "✓" in msg or "PASS" in msg or "Best" in msg
                       else "error" if "error" in msg.lower() or "Error" in msg
                       else "warning" if "WARN" in msg or "Warning" in msg
                       else "muted" if "%" in msg and "acc" in msg
                       else "info")
                self.q.put(("log", tag, msg))
                # Still print to terminal
                _orig_print(*args, **kwargs)

            builtins.print = _capture_print

            try:
                from train import train as _train

                total_epochs = params["epochs"]

                # Patch model to send epoch updates
                import cnn.model as _cnn_model
                _orig_adam_step = _cnn_model.Adam.step

                epoch_counter = [0]
                step_counter  = [0]

                def _patched_step(self_adam):
                    _orig_adam_step(self_adam)
                    step_counter[0] += 1

                _cnn_model.Adam.step = _patched_step

                model, history = _train(
                    data_root=params["data_root"],
                    use_synthetic=params["use_synthetic"],
                    epochs=params["epochs"],
                    batch_size=params["batch_size"],
                    lr=params["lr"],
                    max_per_class=params["max_per_class"],
                    image_size=params["image_size"],
                    model_out=params["model_out"],
                )

                _cnn_model.Adam.step = _orig_adam_step

                # Post final metrics
                for h in history:
                    ep  = h["epoch"]
                    pct = int(ep / total_epochs * 100)
                    self.q.put(("train_metrics",
                                ep, total_epochs,
                                h["train"]["loss"],
                                h["train"]["accuracy"],
                                h["val"]["accuracy"],
                                pct))

                self.q.put(("log", "accent",
                            f"Training complete! "
                            f"Best val accuracy: "
                            f"{max(h['val']['accuracy'] for h in history)*100:.1f}%"))
                self.q.put(("train_done", True))

            finally:
                builtins.print = _orig_print

        except Exception as e:
            import traceback
            self.q.put(("log", "error", f"Training error: {e}"))
            self.q.put(("log", "error", traceback.format_exc()))
            self.q.put(("train_done", False))

    def _log(self, msg: str, tag: str = ""):
        self._train_log.configure(state="normal")
        ts = time.strftime("%H:%M:%S")
        self._train_log.insert("end", f"[{ts}] {msg}\n", tag or "")
        self._train_log.see("end")
        self._train_log.configure(state="disabled")

    def _clear_train_log(self):
        self._train_log.configure(state="normal")
        self._train_log.delete("1.0", "end")
        self._train_log.configure(state="disabled")

    # ── SETTINGS ACTIONS ─────────────────────────────────────────────

    def _browse_dataset(self):
        path = filedialog.askdirectory(title="Select MRL Dataset Folder")
        if path:
            self._dataset_var.set(path)
            self.cfg["dataset_path"] = path
            self._save_config()

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Select model file",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")])
        if path:
            self._s_model.set(path)

    def _save_settings(self):
        self.cfg["model_path"]  = self._s_model.get()
        self.cfg["camera_idx"]  = self._s_camera.get()
        self.cfg["challenges"]  = self._s_challenges.get()
        self.cfg["timeout"]     = self._s_timeout.get()
        self.cfg["detector"]    = self._s_detector.get()
        self._save_config()
        self._settings_status.set("Settings saved!")
        self.after(2000, lambda: self._settings_status.set(""))

    def _reset_settings(self):
        self._s_model.set("models/eye_cnn.pkl")
        self._s_camera.set(0)
        self._s_challenges.set(3)
        self._s_timeout.set(15)
        self._s_detector.set("auto")
        self._settings_status.set("Reset to defaults.")
        self.after(2000, lambda: self._settings_status.set(""))

    # ── FRAME HELPERS ─────────────────────────────────────────────────

    def _push_frame(self, frame: np.ndarray):
        """Convert OpenCV frame → Tkinter PhotoImage and queue it."""
        try:
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            # Scale to fit label
            scale = min(CAM_W / w, CAM_H / h)
            nw, nh = int(w * scale), int(h * scale)
            rgb   = cv2.resize(rgb, (nw, nh))
            img   = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(img)
            self.q.put(("frame", photo))
        except Exception:
            pass

    def _show_placeholder(self):
        """Show a black placeholder when camera is off."""
        try:
            blank = np.zeros((CAM_H, CAM_W, 3), np.uint8)
            cv2.putText(blank, "Camera Off", (CAM_W//2-80, CAM_H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (60,60,60), 2)
            self._push_frame(blank)
        except Exception:
            pass

    # ── QUEUE POLLER ──────────────────────────────────────────────────

    def _poll_queue(self):
        """Process messages from background threads. Called every 30ms."""
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]

                if kind == "frame":
                    photo = msg[1]
                    self._cam_label.configure(image=photo)
                    self._cam_label._photo = photo  # prevent GC

                elif kind == "log":
                    _, tag, text = msg
                    self._log(text, tag)

                elif kind == "session_status":
                    self._session_status_var.set(msg[1])

                elif kind == "challenge":
                    _, text, hint = msg
                    self._challenge_var.set(text)
                    self._challenge_hint_var.set(hint)

                elif kind == "progress":
                    _, label, pct = msg
                    self._prog_var.set(label)
                    self._prog_bar["value"] = pct

                elif kind == "timer":
                    self._timer_var.set(msg[1])

                elif kind == "stat_ear":
                    self._stat_ear.set(msg[1])
                elif kind == "stat_cnn":
                    self._stat_cnn.set(msg[1])
                elif kind == "stat_blinks":
                    self._stat_blinks.set(msg[1])

                elif kind == "session_result":
                    _, passed, text = msg
                    color = ACCENT if passed else DANGER
                    self._session_status_var.set("PASSED" if passed else "FAILED")
                    # Show result in banner
                    for w in self._result_banner.winfo_children():
                        w.destroy()
                    banner = tk.Frame(self._result_banner,
                                       bg=("#0a1a12" if passed else "#1a0a0a"),
                                       highlightbackground=color,
                                       highlightthickness=2)
                    banner.pack(fill="x")
                    tk.Label(banner, text=text, bg=banner["bg"],
                              fg=color, font=("Segoe UI", 11, "bold"),
                              justify="left", padx=14, pady=10).pack(anchor="w")

                elif kind == "verify_done":
                    self._verify_btn.configure(text="Start Verification",
                                                bg=ACCENT, fg="#0a1a12")
                    self._session_active = False

                elif kind == "train_metrics":
                    _, ep, total, loss, acc, val_acc, pct = msg
                    self._m_epoch.set(f"{ep}/{total}")
                    self._m_loss.set(f"{loss:.4f}")
                    self._m_acc.set(f"{acc*100:.1f}%")
                    self._m_val_acc.set(f"{val_acc*100:.1f}%")
                    self._train_prog["value"] = pct
                    self._train_prog_lbl.set(
                        f"Epoch {ep}/{total} — {pct}% complete")

                elif kind == "train_done":
                    self._train_running = False
                    self._train_btn.configure(text="Start Training",
                                              bg=ACCENT, fg="#0a1a12")
                    self._train_prog["value"] = 100 if msg[1] else self._train_prog["value"]

                elif kind == "msg":
                    _, level, title, body = msg
                    if level == "warning":
                        messagebox.showwarning(title, body)
                    else:
                        messagebox.showerror(title, body)

        except queue.Empty:
            pass
        finally:
            self.after(30, self._poll_queue)

    # ── WINDOW CLOSE ─────────────────────────────────────────────────

    def on_close(self):
        self._cam_running    = False
        self._train_running  = False
        self._session_active = False
        self._save_config()
        self.after(200, self.destroy)


# ── Entry point ───────────────────────────────────────────────────────

def main():
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_close)

    # Start camera preview on launch
    app.after(500, app._start_camera_preview)

    # Style ttk progressbar
    style = ttk.Style(app)
    style.theme_use("clam")
    style.configure("Horizontal.TProgressbar",
                     background=ACCENT,
                     troughcolor=BG2,
                     bordercolor=BG2,
                     lightcolor=ACCENT,
                     darkcolor=ACCENT)

    app.mainloop()


if __name__ == "__main__":
    main()
