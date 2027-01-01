#!/usr/bin/env bash
# Grants the current user passwordless sudo for exactly the modprobe call
# OpenPhoneCam makes to create its v4l2loopback devices - nothing else.
# Run this yourself and read it first; it edits /etc/sudoers via visudo.
#
# Usage: ./scripts/setup_v4l2loopback_sudoers.sh

set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "This is only needed on Linux (v4l2loopback is a Linux kernel module)." >&2
    exit 1
fi

MODPROBE=$(command -v modprobe)
TARGET_USER="${SUDO_USER:-$USER}"
SUDOERS_FILE="/etc/sudoers.d/openphonecam-v4l2loopback"

RULE="${TARGET_USER} ALL=(root) NOPASSWD: ${MODPROBE} v4l2loopback *"

echo "About to install this rule to ${SUDOERS_FILE}:"
echo "  ${RULE}"
read -rp "Continue? [y/N] " confirm
if [[ "${confirm}" != "y" && "${confirm}" != "Y" ]]; then
    echo "Aborted."
    exit 1
fi

echo "${RULE}" | sudo tee "${SUDOERS_FILE}" > /dev/null
sudo chmod 0440 "${SUDOERS_FILE}"
sudo visudo -cf "${SUDOERS_FILE}"

echo "Done. ${TARGET_USER} can now run 'modprobe v4l2loopback ...' via sudo"
echo "without a password prompt."
