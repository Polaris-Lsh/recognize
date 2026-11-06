"""Minimal Tkinter GUI for the two-axis Claire head.

Run from repo root:
  .venv\\Scripts\\python.exe experiments\\servo_gui.py

Controls:
  - Pan/Tilt sliders (degrees relative to center)
  - Center button: P,0,0
  - Nudge buttons: +/-5 deg
  - Live status from the ESP32 (S,... lines)

The firmware limits pan to +/-60 and tilt to +/-30.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox

from devices.head_client import HeadClient, PAN_LIMIT, TILT_LIMIT


class ServoGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Claire 两轴舵机控制")
        self.root.geometry("520x360")
        self.head: HeadClient | None = None
        self.connected = False
        self.last_sent: tuple[float, float] | None = None

        self.port_var = tk.StringVar(value="COM4")
        self.pan_var = tk.DoubleVar(value=0.0)
        self.tilt_var = tk.DoubleVar(value=0.0)
        self.status_var = tk.StringVar(value="未连接")
        self.actual_var = tk.StringVar(value="实际：pan —  tilt —")

        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self._tick)

    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="串口").pack(side="left")
        ttk.Entry(top, textvariable=self.port_var, width=8).pack(side="left", padx=5)
        self.connect_btn = ttk.Button(top, text="连接", command=self.toggle_connect)
        self.connect_btn.pack(side="left")
        ttk.Button(top, text="回中 P,0,0", command=self.center).pack(side="left", padx=8)
        ttk.Button(top, text="断开", command=self.disconnect).pack(side="left")

        body = ttk.Frame(self.root, padding=10)
        body.pack(fill="both", expand=True)

        ttk.Label(body, text="Pan（左右）").grid(row=0, column=0, sticky="w")
        self.pan_scale = ttk.Scale(
            body, from_=-PAN_LIMIT, to=PAN_LIMIT, orient="horizontal",
            variable=self.pan_var, command=lambda _: self._on_slider()
        )
        self.pan_scale.grid(row=0, column=1, sticky="ew", padx=8, pady=8)
        self.pan_label = ttk.Label(body, text="0°", width=6)
        self.pan_label.grid(row=0, column=2)

        ttk.Label(body, text="Tilt（上下）").grid(row=1, column=0, sticky="w")
        self.tilt_scale = ttk.Scale(
            body, from_=-TILT_LIMIT, to=TILT_LIMIT, orient="horizontal",
            variable=self.tilt_var, command=lambda _: self._on_slider()
        )
        self.tilt_scale.grid(row=1, column=1, sticky="ew", padx=8, pady=8)
        self.tilt_label = ttk.Label(body, text="0°", width=6)
        self.tilt_label.grid(row=1, column=2)

        nudge = ttk.Frame(body)
        nudge.grid(row=2, column=0, columnspan=3, pady=10)
        ttk.Button(nudge, text="Pan -5°", command=lambda: self.nudge(-5, 0)).pack(side="left", padx=2)
        ttk.Button(nudge, text="Pan +5°", command=lambda: self.nudge(5, 0)).pack(side="left", padx=2)
        ttk.Button(nudge, text="Tilt -5°", command=lambda: self.nudge(0, -5)).pack(side="left", padx=2)
        ttk.Button(nudge, text="Tilt +5°", command=lambda: self.nudge(0, 5)).pack(side="left", padx=2)

        ttk.Label(body, textvariable=self.actual_var, font=("Consolas", 11)).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=6
        )
        ttk.Label(body, textvariable=self.status_var, foreground="#555").grid(
            row=4, column=0, columnspan=3, sticky="w"
        )
        ttk.Label(
            body,
            text="提示：先接 Pan；Tilt 未接时滑条不会动。\n"
                 "上电异常立刻拔 5V 适配器。",
            foreground="#a33",
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=8)

        body.columnconfigure(1, weight=1)

    def _on_slider(self) -> None:
        self.pan_label.config(text=f"{self.pan_var.get():.0f}°")
        self.tilt_label.config(text=f"{self.tilt_var.get():.0f}°")

    def toggle_connect(self) -> None:
        if self.connected:
            self.disconnect()
        else:
            self.connect()

    def connect(self) -> None:
        try:
            head = HeadClient(self.port_var.get().strip())
            head.connect()
            self.head = head
            self.connected = True
            self.connect_btn.config(text="已连接")
            self.status_var.set(f"已连接 {self.port_var.get().strip()}，发 P,0,0 回中")
            self.send(0.0, 0.0)
        except Exception as exc:
            self.connected = False
            self.head = None
            messagebox.showerror("连接失败", f"{type(exc).__name__}: {exc}")

    def disconnect(self) -> None:
        if self.head is not None:
            try:
                self.head.close()
            except Exception:
                pass
        self.head = None
        self.connected = False
        self.connect_btn.config(text="连接")
        self.status_var.set("未连接")

    def center(self) -> None:
        self.pan_var.set(0.0)
        self.tilt_var.set(0.0)
        self._on_slider()
        self.send(0.0, 0.0)

    def nudge(self, dpan: float, dtilt: float) -> None:
        pan = max(-PAN_LIMIT, min(PAN_LIMIT, self.pan_var.get() + dpan))
        tilt = max(-TILT_LIMIT, min(TILT_LIMIT, self.tilt_var.get() + dtilt))
        self.pan_var.set(pan)
        self.tilt_var.set(tilt)
        self._on_slider()
        self.send(pan, tilt)

    def send(self, pan: float, tilt: float) -> None:
        if not self.connected or self.head is None:
            return
        try:
            self.head.send_pose(pan, tilt)
            self.last_sent = (pan, tilt)
            self.status_var.set(f"目标：pan {pan:.0f}°, tilt {tilt:.0f}°")
        except Exception as exc:
            self.status_var.set(f"发送失败：{exc}")

    def _tick(self) -> None:
        if self.connected and self.head is not None:
            try:
                st = self.head.read_latest()
                if st is not None:
                    self.actual_var.set(
                        f"实际：pan {st.pan:+.1f}°  tilt {st.tilt:+.1f}°  "
                        f"目标：{st.target_pan:+.1f}/{st.target_tilt:+.1f}"
                    )
                else:
                    # No status line this tick; still push slider target occasionally.
                    pan, tilt = self.pan_var.get(), self.tilt_var.get()
                    if self.last_sent is None or abs(pan - self.last_sent[0]) > 0.4 or abs(tilt - self.last_sent[1]) > 0.4:
                        self.send(pan, tilt)
            except Exception as exc:
                self.status_var.set(f"读取失败：{exc}")
        self.root.after(100, self._tick)

    def close(self) -> None:
        self.disconnect()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    app = ServoGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
