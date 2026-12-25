"""python -m fe2d_app              opens the window
python -m fe2d_app --shortcut   puts a shortcut on the desktop (Windows)"""
import argparse
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

PORT = 47821


def open_window(url):
    """A window without tabs and address bar if Edge or Chrome is installed, otherwise the default browser"""
    folders = [os.environ.get(name) for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    programs = [Path(folder) / tail for tail in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe")
                for folder in folders if folder]
    found = next((str(p) for p in programs if p.is_file()), None) or shutil.which("google-chrome") or shutil.which("chromium")
    if found:
        subprocess.Popen([found, f"--app={url}", "--window-size=1440,900"])
    else:
        webbrowser.open(url)


def create_shortcut(folder=None):
    """Shortcut 'fe2d' that starts this Python environment without a console window"""
    if sys.platform != "win32":
        sys.exit("Shortcuts are only supported on Windows.")
    python = Path(sys.executable).with_name("pythonw.exe")
    icon = Path(__file__).parent / "static" / "icon.ico"
    script = ("$folder = if ($env:FE2D_FOLDER) { $env:FE2D_FOLDER } else { [Environment]::GetFolderPath('Desktop') };"
              "$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $folder 'fe2d.lnk'));"
              "$s.TargetPath = $env:FE2D_PYTHON; $s.Arguments = '-m fe2d_app'; $s.IconLocation = $env:FE2D_ICON;"
              "$s.WorkingDirectory = $env:USERPROFILE; $s.Description = 'fe2d'; $s.Save(); $s.FullName")
    env = os.environ | {"FE2D_PYTHON": str(python), "FE2D_ICON": str(icon), "FE2D_FOLDER": str(folder or "")}
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env, capture_output=True, text=True, check=True)
    print("Created", done.stdout.strip())


def main():
    parser = argparse.ArgumentParser(prog="fe2d_app", description="Graphical application for fe2d")
    parser.add_argument("--port", type=int, default=0, help="fixed port instead of a free one")
    parser.add_argument("--no-window", action="store_true", help="only start the server; stop it with Ctrl+C")
    parser.add_argument("--shortcut", nargs="?", const="", metavar="FOLDER", help="create a shortcut (default: desktop) and exit")
    options = parser.parse_args()
    if options.shortcut is not None:
        return create_shortcut(options.shortcut)
    from .server import Server
    try:                                                            # the browser remembers the last input per port
        server = Server(options.port or PORT, stay=options.no_window)
    except OSError:
        if options.port:
            sys.exit(f"Port {options.port} is already in use.")
        server = Server(0, stay=options.no_window)
    print(f"fe2d is running at {server.url}", flush=True)
    if not options.no_window:
        open_window(server.url)
    server.run()


if __name__ == "__main__":
    main()
