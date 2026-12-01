#!/usr/bin/env python3
"""安装当前用户的 USB 扫码桌面入口及应用菜单入口。"""

import os
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parent
    user_home = Path.home()
    bus = Path(f"/run/user/{os.getuid()}/bus")
    if bus.exists():
        os.environ.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus}")
    try:
        from gi.repository import Gio, GLib
        desktop_name = GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_DESKTOP)
        desktop = Path(desktop_name) if desktop_name else user_home / "Desktop"
    except ImportError:
        Gio = None
        desktop = user_home / "Desktop"
    applications = Path(os.environ.get("XDG_DATA_HOME", str(user_home / ".local/share"))) / "applications"
    launcher = str(root / "launch.sh").replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    entry = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Version=1.0\n"
        "Name=USB扫码\n"
        "Comment=USB 摄像头二维码与条形码扫描\n"
        f'Exec="{launcher}"\n'
        "Icon=camera-web-symbolic\n"
        "Terminal=false\n"
        "StartupNotify=false\n"
        "Categories=Utility;\n"
        "Keywords=USB;二维码;扫码;条形码;\n"
    )
    desktop_entry = desktop / "USB扫码.desktop"
    for target in (desktop_entry, applications / "usb-scanner.desktop"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(entry, encoding="utf-8")
        target.chmod(0o755)
        print(f"已创建：{target}")
    subprocess.run(["gio", "set", str(desktop_entry), "metadata::trusted", "true"],
                   capture_output=True, check=False)
    if Gio is not None:
        schema_source = Gio.SettingsSchemaSource.get_default()
        if schema_source and schema_source.lookup("org.gnome.shell", True):
            settings = Gio.Settings.new("org.gnome.shell")
            favorites = settings.get_strv("favorite-apps")
            if "usb-scanner.desktop" not in favorites:
                settings.set_strv("favorite-apps", favorites + ["usb-scanner.desktop"])
                Gio.Settings.sync()
            print("已加入 GNOME 应用收藏栏。")


if __name__ == "__main__":
    main()
