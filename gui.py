# -*- coding: utf-8 -*-
"""
Կրեդիտային ռիսկի գնահատում — GUI պատուհան և գրաֆիկների ցուցադրում
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import pandas as pd

from analysis import run_analysis


# Գույներ և ֆոնտեր
COLORS = {
    "bg": "#f0f4f8",
    "card": "#ffffff",
    "header_bg": "#1e3a5f",
    "header_fg": "#ffffff",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "text": "#1e293b",
    "text_soft": "#64748b",
    "border": "#e2e8f0",
    "log_bg": "#1e293b",
    "log_fg": "#e2e8f0",
    "success": "#059669",
}
FONTS = {
    "title": ("Segoe UI", 18, "bold"),
    "section": ("Segoe UI", 11, "bold"),
    "body": ("Segoe UI", 10),
    "log": ("Consolas", 9),
}


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Կրեդիտային ռիսկի գնահատում")
        self.geometry("1200x880")
        self.minsize(1000, 750)
        self.configure(bg=COLORS["bg"])

        self.csv_path = tk.StringVar(value="")
        self.target_column = tk.StringVar(value="SeriousDlqin2yrs")
        self.feature_columns = tk.StringVar(
            value="RevolvingUtilizationOfUnsecuredLines, age, NumberOfTime30-59DaysPastDueNotWorse, DebtRatio, MonthlyIncome, NumberOfOpenCreditLinesAndLoans, NumberOfTimes90DaysLate, NumberRealEstateLoansOrLines, NumberOfTime60-89DaysPastDueNotWorse, NumberOfDependents"
        )
        self.columns_to_drop = tk.StringVar(value="Unnamed: 0")
        self.sample_size = tk.StringVar(value="150001")
        self.test_size = tk.StringVar(value="0.2")
        self.is_running = False

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self.style.configure("TFrame", background=COLORS["bg"])
        self.style.configure("Card.TFrame", background=COLORS["card"])
        self.style.configure(
            "TLabel",
            background=COLORS["bg"],
            foreground=COLORS["text"],
            font=FONTS["body"],
        )
        self.style.configure(
            "Card.TLabel",
            background=COLORS["card"],
            foreground=COLORS["text"],
            font=FONTS["body"],
        )
        self.style.configure(
            "Section.TLabel",
            background=COLORS["card"],
            foreground=COLORS["header_bg"],
            font=FONTS["section"],
        )
        self.style.configure(
            "TEntry",
            fieldbackground=COLORS["card"],
            font=FONTS["body"],
            padding=6,
        )
        self.style.configure(
            "TButton",
            font=FONTS["body"],
            padding=(12, 6),
        )
        self.style.configure(
            "Accent.TButton",
            background=COLORS["accent"],
            foreground="white",
            font=("Segoe UI", 11, "bold"),
            padding=(20, 10),
        )
        self.style.map("Accent.TButton", background=[("active", COLORS["accent_hover"])])
        self.style.configure("Secondary.TButton", padding=(10, 6))

    def _card(self, parent, title=None):
        frame = tk.Frame(parent, bg=COLORS["card"], relief="flat", bd=0, highlightthickness=1, highlightbackground=COLORS["border"])
        if title:
            lbl = tk.Label(frame, text=title, bg=COLORS["card"], fg=COLORS["header_bg"], font=FONTS["section"])
            lbl.pack(anchor=tk.W, padx=20, pady=(16, 8))
        inner = tk.Frame(frame, bg=COLORS["card"])
        inner.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 16))
        return frame, inner

    def _build_ui(self):
        main = tk.Frame(self, bg=COLORS["bg"], padx=20, pady=16)
        main.pack(fill=tk.BOTH, expand=True)

        header = tk.Frame(main, bg=COLORS["header_bg"], height=80)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        title_block = tk.Frame(header, bg=COLORS["header_bg"])
        title_block.pack(expand=True)
        tk.Label(
            title_block,
            text="Կրեդիտային ռիսկի գնահատում",
            bg=COLORS["header_bg"],
            fg=COLORS["header_fg"],
            font=FONTS["title"],
        ).pack()
        tk.Label(
            title_block,
            text="Մոդելավորում և վերլուծություն",
            bg=COLORS["header_bg"],
            fg="#b8d4e8",
            font=("Segoe UI", 10),
        ).pack()

        content = tk.Frame(main, bg=COLORS["bg"])
        content.pack(fill=tk.BOTH, expand=True, pady=(16, 0))
        left = tk.Frame(content, bg=COLORS["bg"], width=520)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))
        left.pack_propagate(False)

        card1, inner1 = self._card(left, "Տվյալների աղբյուր")
        card1.pack(fill=tk.X, pady=(0, 12))
        self._label(inner1, "CSV ֆայլ")
        row1 = tk.Frame(inner1, bg=COLORS["card"])
        row1.pack(fill=tk.X, pady=(0, 12))
        self.entry_csv = self._entry(row1)
        self.entry_csv.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self._btn(row1, "Ընտրել...", self._browse_csv, "Secondary.TButton").pack(side=tk.LEFT)
        self._label(inner1, "Թիրախային սյունակ (target)")
        self._entry(inner1, self.target_column).pack(fill=tk.X, pady=(0, 12))
        self._label(inner1, "Հատկանիշների սյունակներ (ստորակետով, դատարկ = բոլոր մյուսը)")
        self._entry(inner1, self.feature_columns).pack(fill=tk.X, pady=(0, 12))
        self._label(inner1, "Հեռացնելի սյունակներ (ստորակետով)")
        self._entry(inner1, self.columns_to_drop).pack(fill=tk.X, pady=(0, 8))
        ttk.Button(inner1, text="Սյունակների ցանկը բեռնել ֆայլից", style="Secondary.TButton", command=self._load_columns_from_csv).pack(anchor=tk.W, pady=(4, 0))

        card2, inner2 = self._card(left, "Պարամետրեր")
        card2.pack(fill=tk.X, pady=(0, 12))
        opts = tk.Frame(inner2, bg=COLORS["card"])
        opts.pack(fill=tk.X)
        self._label(opts, "Նմուշի առավել. քանակ (0 = բոլոր)")
        self._entry(opts, self.sample_size, width=12).pack(anchor=tk.W, pady=(0, 8))
        self._label(opts, "Թեստի բաժին (օր. 0.2)")
        self._entry(opts, self.test_size, width=8).pack(anchor=tk.W, pady=(0, 0))

        btn_frame = tk.Frame(left, bg=COLORS["bg"])
        btn_frame.pack(fill=tk.X, pady=(8, 0))
        self.btn_run = ttk.Button(btn_frame, text="  Գործարկել վերլուծություն  ", style="Accent.TButton", command=self._run)
        self.btn_run.pack(fill=tk.X, pady=4)

        right = tk.Frame(content, bg=COLORS["bg"])
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        self._label(right, "Արդյունք")
        log_frame = tk.Frame(right, bg=COLORS["log_bg"], highlightthickness=1, highlightbackground=COLORS["border"])
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=28,
            wrap=tk.WORD,
            state=tk.DISABLED,
            bg=COLORS["log_bg"],
            fg=COLORS["log_fg"],
            insertbackground=COLORS["log_fg"],
            font=FONTS["log"],
            relief="flat",
            padx=12,
            pady=12,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _label(self, parent, text):
        lbl = tk.Label(parent, text=text, bg=COLORS["card"] if parent.cget("bg") == COLORS["card"] else parent.cget("bg"), fg=COLORS["text"], font=FONTS["body"])
        lbl.pack(anchor=tk.W, pady=(0, 4))
        return lbl

    def _entry(self, parent, textvariable=None, width=None):
        if textvariable is None:
            textvariable = self.csv_path
        e = ttk.Entry(parent, textvariable=textvariable, width=width or 50)
        return e

    def _btn(self, parent, text, command, style="TButton"):
        return ttk.Button(parent, text=text, style=style, command=command)

    def _log(self, msg):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)
        self.update_idletasks()

    def _browse_csv(self):
        path = filedialog.askopenfilename(
            title="Ընտրել CSV ֆայլ",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if path:
            self.csv_path.set(path)

    def _load_columns_from_csv(self):
        path = self.csv_path.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showwarning("Նախազգուշացում", "Նախ նշեք գոյություն ունեցող CSV ֆայլի ճանապարհը:")
            return
        try:
            df = pd.read_csv(path, nrows=0)
            cols = list(df.columns)
            self._log("Ֆայլի սյունակներ: " + ", ".join(cols) + "\n")
            if len(cols) > 1:
                self.feature_columns.set(", ".join([c for c in cols if c != self.target_column.get()]))
        except Exception as e:
            messagebox.showerror("Սխալ", "Ֆայլը բեռնել չհաջողվեց:\n" + str(e))

    def _run(self):
        if self.is_running:
            messagebox.showinfo("Տեղեկություն", "Վերլուծությունը արդեն կատարվում է")
            return
        path = self.csv_path.get().strip()
        if not path:
            messagebox.showwarning("Նախազգուշացում", "Նշեք CSV ֆայլի ճանապարհը")
            return
        if not os.path.isfile(path):
            messagebox.showerror("Սխալ", "Ֆայլը չի գտնվել: " + path)
            return

        try:
            sample_size = int(self.sample_size.get().strip() or "0")
        except ValueError:
            sample_size = 150001
        try:
            test_size = float(self.test_size.get().strip() or "0.2")
        except ValueError:
            test_size = 0.2

        target_column = self.target_column.get().strip()
        feature_str = self.feature_columns.get().strip()
        feature_columns = [x.strip() for x in feature_str.split(",") if x.strip()] if feature_str else None
        drop_str = self.columns_to_drop.get().strip()
        columns_to_drop = [x.strip() for x in drop_str.split(",") if x.strip()] if drop_str else []

        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.configure(state=tk.DISABLED)
        self.is_running = True

        def run_in_thread():
            result = None
            try:
                result = run_analysis(
                    csv_path=path,
                    target_column=target_column,
                    feature_columns=feature_columns,
                    columns_to_drop=columns_to_drop,
                    sample_size=sample_size,
                    test_size=test_size,
                    log_callback=self._log
                )
            except Exception as e:
                self._log("Սխալ: " + str(e) + "\n")
            finally:
                self.is_running = False
                if result and result.get("output_dir"):
                    self.after(0, lambda: self._show_gallery(result["output_dir"]))

        threading.Thread(target=run_in_thread, daemon=True).start()

    def _show_gallery(self, output_dir):
        if not HAS_PIL:
            messagebox.showinfo(
                "Պատկերների ցուցադրում",
                "Գրաֆիկները GUI-ում ցուցադրելու համար տեղադրեք Pillow:\npip install Pillow\n\nԳրաֆիկները պահպանված են: " + output_dir,
            )
            return
        if not output_dir or not os.path.isdir(output_dir):
            return
        known = [
            ("model_metrics_comparison.png", "Մետրիկների համեմատություն"),
            ("roc_curves.png", "ROC կորեր"),
            ("confusion_matrices.png", "Խառնաշփոթությունների մատրիցներ"),
        ]
        all_pngs = [f for f in os.listdir(output_dir) if f.endswith(".png")]
        feature_pngs = sorted([f for f in all_pngs if f.startswith("feature_importance_")])
        for f in feature_pngs:
            known.append((f, "Հատկանիշների կարևորություն — " + f.replace("feature_importance_", "").replace(".png", "").replace("_", " ")))
        win = tk.Toplevel(self)
        win.title("Վերլուծության գրաֆիկներ")
        win.geometry("1280x920")
        win.minsize(1000, 750)
        win.configure(bg=COLORS["card"])
        win._photo_refs = []
        nb = ttk.Notebook(win)
        nb.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        max_w = 1180
        for fname, tab_title in known:
            img_path = os.path.join(output_dir, fname)
            if not os.path.isfile(img_path):
                continue
            try:
                img = Image.open(img_path).convert("RGB")
                w, h = img.size
                if w > max_w:
                    ratio = max_w / w
                    new_size = (max_w, int(h * ratio))
                    try:
                        img = img.resize(new_size, Image.Resampling.LANCZOS)
                    except AttributeError:
                        img = img.resize(new_size, Image.LANCZOS)
                ph = ImageTk.PhotoImage(img)
                win._photo_refs.append(ph)
                frame = tk.Frame(nb, bg=COLORS["card"])
                canvas = tk.Canvas(frame, bg=COLORS["card"], highlightthickness=0)
                scroll_y = ttk.Scrollbar(frame)
                scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
                canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                scroll_y.config(command=canvas.yview)
                canvas.configure(yscrollcommand=scroll_y.set)
                canvas.create_image(0, 0, image=ph, anchor=tk.NW)
                canvas.config(scrollregion=(0, 0, ph.width(), ph.height()))
                nb.add(frame, text=tab_title)
            except Exception:
                pass
        if not win._photo_refs:
            win.destroy()
            messagebox.showinfo("Գրաֆիկներ", "Պատկերներ չեն գտնվել: " + output_dir)


def main():
    app = Application()
    app.mainloop()
