#!/usr/bin/env bash
# Adds OpenPhoneCam to the application menu and puts an icon on the desktop,
# for the current user only. Run again if you move the repo.
#
# Usage: ./scripts/install_desktop_entry.sh [--uninstall]

set -euo pipefail

ROOT="$(dirname "$(dirname "$(readlink -f "$0")")")"
MENU_ENTRY="${XDG_DATA_HOME:-$HOME/.local/share}/applications/openphonecam.desktop"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
DESKTOP_ENTRY="${DESKTOP_DIR}/openphonecam.desktop"

if [[ "${1:-}" == "--uninstall" ]]; then
    rm -f "${MENU_ENTRY}" "${DESKTOP_ENTRY}"
    echo "Removed OpenPhoneCam's menu entry and desktop icon."
    exit 0
fi

mkdir -p "$(dirname "${MENU_ENTRY}")"
cat > "${MENU_ENTRY}" <<ENTRY
[Desktop Entry]
Type=Application
Name=OpenPhoneCam
Comment=Use an Android phone as a webcam
Exec="${ROOT}/run.sh"
Icon=${ROOT}/assets/openphonecam.svg
Terminal=false
Categories=AudioVideo;Video;
ENTRY
echo "Installed menu entry: ${MENU_ENTRY}"

# A desktop that is the home folder itself means the user has none.
if [[ -d "${DESKTOP_DIR}" && "${DESKTOP_DIR}" != "${HOME}" ]]; then
    cp "${MENU_ENTRY}" "${DESKTOP_ENTRY}"
    chmod +x "${DESKTOP_ENTRY}"  # KDE and GNOME require this to launch it
    echo "Installed desktop icon: ${DESKTOP_ENTRY}"
fi
