
import sys
import subprocess
import tkinter as tk
from pathlib import Path
from datetime import datetime
from tkinter import messagebox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACE_AUTH_DIR = PROJECT_ROOT / "face_auth"

sys.path.insert(0, str(FACE_AUTH_DIR))

from database import get_login_history


def launch_script(script_name):
    script_path = FACE_AUTH_DIR / script_name

    if not script_path.exists():
        messagebox.showerror(
            "Error",
            f"File not found:\n{script_path}"
        )
        return

    try:
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)

        subprocess.Popen(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            creationflags=flags
        )

    except OSError as error:
        messagebox.showerror("Error", str(error))


def format_time(time_value):
    try:
        date = datetime.fromisoformat(time_value)
        return date.astimezone().strftime("%d-%m-%Y %I:%M:%S %p")
    except (ValueError, TypeError):
        return str(time_value)


def show_history():
    email = email_entry.get().strip().lower()

    if not email:
        messagebox.showwarning(
            "Email Required",
            "Please enter your registered email."
        )
        return

    history_text.config(state="normal")
    history_text.delete("1.0", tk.END)

    try:
        records = get_login_history(email)

        if not records:
            history_text.insert(
                tk.END,
                "No login records found for this email.\n",
                "normal"
            )

        else:
            history_text.insert(
                tk.END,
                f"TOTAL LOGIN ATTEMPTS: {len(records)}\n\n",
                "heading"
            )

            for index, record in enumerate(records, start=1):

                status = record["status"]

                history_text.insert(
                    tk.END,
                    f"Record {index}\n",
                    "heading"
                )

                if status == "SUCCESS":
                    status_tag = "success"
                elif status == "FAILED":
                    status_tag = "failed"
                else:
                    status_tag = "normal"

                history_text.insert(
                    tk.END,
                    f"Status : {status}\n",
                    status_tag
                )

                history_text.insert(
                    tk.END,
                    f"Reason : {record['reason'] or 'N/A'}\n",
                    "normal"
                )

                history_text.insert(
                    tk.END,
                    f"Time   : {format_time(record['login_time'])}\n",
                    "normal"
                )

                history_text.insert(
                    tk.END,
                    "-" * 55 + "\n\n",
                    "normal"
                )

    except Exception as error:
        history_text.insert(
            tk.END,
            f"Error reading login history:\n{error}",
            "failed"
        )

    history_text.config(state="disabled")


def main():
    global email_entry, history_text

    root = tk.Tk()

    root.title("Dual-Factor Authentication System")
    root.geometry("720x700")
    root.minsize(600, 550)
    root.configure(bg="#f3f5f8")

    # Main heading
    tk.Label(
        root,
        text="Dual-Factor Authentication",
        font=("Segoe UI", 21, "bold"),
        bg="#f3f5f8",
        fg="#172033"
    ).pack(pady=(22, 5))

    tk.Label(
        root,
        text="Secure Login Using Password, Face and Liveness",
        font=("Segoe UI", 10),
        bg="#f3f5f8",
        fg="#5b6472"
    ).pack(pady=(0, 18))

    # Registration section
    register_frame = tk.Frame(
        root, bg="white", padx=15, pady=12
    )
    register_frame.pack(fill="x", padx=35, pady=6)

    tk.Button(
        register_frame,
        text="Register New User",
        width=23,
        font=("Segoe UI", 11, "bold"),
        command=lambda: launch_script("register.py")
    ).pack(anchor="w")

    tk.Label(
        register_frame,
        text="Create an account and enroll your face.",
        bg="white",
        fg="#5b6472"
    ).pack(anchor="w", pady=5)

    # Login section
    login_frame = tk.Frame(
        root, bg="white", padx=15, pady=12
    )
    login_frame.pack(fill="x", padx=35, pady=6)

    tk.Button(
        login_frame,
        text="Login",
        width=23,
        font=("Segoe UI", 11, "bold"),
        command=lambda: launch_script("login.py")
    ).pack(anchor="w")

    tk.Label(
        login_frame,
        text="Verify password, face and eye-blink liveness.",
        bg="white",
        fg="#5b6472"
    ).pack(anchor="w", pady=5)

    # Login history section
    history_frame = tk.Frame(
        root, bg="white", padx=15, pady=12
    )
    history_frame.pack(
        fill="both",
        expand=True,
        padx=35,
        pady=10
    )

    tk.Label(
        history_frame,
        text="Login History",
        font=("Segoe UI", 13, "bold"),
        bg="white",
        fg="#172033"
    ).pack(anchor="w")

    tk.Label(
        history_frame,
        text="Enter your registered email:",
        bg="white",
        fg="#5b6472"
    ).pack(anchor="w", pady=(8, 4))

    email_row = tk.Frame(history_frame, bg="white")
    email_row.pack(fill="x")

    email_entry = tk.Entry(
        email_row,
        font=("Segoe UI", 10)
    )
    email_entry.pack(
        side="left",
        fill="x",
        expand=True,
        ipady=5
    )

    tk.Button(
        email_row,
        text="Show Records",
        font=("Segoe UI", 10, "bold"),
        command=show_history
    ).pack(side="left", padx=8)

    # History text and scrollbar
    output_frame = tk.Frame(history_frame)
    output_frame.pack(
        fill="both",
        expand=True,
        pady=10
    )

    history_text = tk.Text(
        output_frame,
        height=10,
        wrap="word",
        font=("Consolas", 9),
        state="disabled",
        padx=10,
        pady=10
    )

    scrollbar = tk.Scrollbar(
        output_frame,
        command=history_text.yview
    )

    history_text.configure(
        yscrollcommand=scrollbar.set
    )

    scrollbar.pack(side="right", fill="y")
    history_text.pack(
        side="left",
        fill="both",
        expand=True
    )

    # Status colors
    history_text.tag_configure(
        "success",
        foreground="#15803d",
        font=("Consolas", 9, "bold")
    )

    history_text.tag_configure(
        "failed",
        foreground="#dc2626",
        font=("Consolas", 9, "bold")
    )

    history_text.tag_configure(
        "heading",
        foreground="#1d4ed8",
        font=("Consolas", 10, "bold")
    )

    history_text.tag_configure(
        "normal",
        foreground="#334155"
    )

    root.mainloop()


if __name__ == "__main__":
    main()
