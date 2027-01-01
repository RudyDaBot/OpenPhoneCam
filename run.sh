#!/usr/bin/env bash
# Starts OpenPhoneCam from anywhere. Set OPENPHONECAM_PYTHON to use a specific
# interpreter; a .venv next to this script is picked up automatically.

ROOT="$(dirname "$(readlink -f "$0")")"

if [[ -n "${OPENPHONECAM_PYTHON:-}" ]]; then
    PYTHON="${OPENPHONECAM_PYTHON}"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PYTHON="${ROOT}/.venv/bin/python"
else
    PYTHON=python3
fi

# In a terminal, show output there as usual.
if [[ -t 1 ]]; then
    exec "${PYTHON}" "${ROOT}/src/program.py" "$@"
fi

# Double-clicked: there is no terminal, so keep the output and report crashes.
LOG_DIR="${HOME}/.local/share/OpenPhoneCam"
LOG="${LOG_DIR}/launcher.log"
mkdir -p "${LOG_DIR}"

"${PYTHON}" "${ROOT}/src/program.py" "$@" >"${LOG}" 2>&1
status=$?

if [[ ${status} -ne 0 ]]; then
    message="OpenPhoneCam closed with an error. Details: ${LOG}"
    if command -v kdialog >/dev/null; then
        kdialog --error "${message}"
    elif command -v zenity >/dev/null; then
        zenity --error --text="${message}"
    elif command -v notify-send >/dev/null; then
        notify-send "OpenPhoneCam" "${message}"
    fi
fi
exit ${status}
