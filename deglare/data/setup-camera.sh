#!/bin/sh
# Let the logged-in user create virtual cameras. Run once: sudo sh setup-camera.sh
set -eu
[ "$(id -u)" = 0 ] || { echo "Run this with sudo" >&2; exit 1; }
modinfo v4l2loopback >/dev/null || { echo "Install v4l2loopback first" >&2; exit 1; }

# uaccess must be set before 73-seat-late.rules grants it.
cat >/etc/udev/rules.d/70-deglare.rules <<'RULE'
SUBSYSTEM=="misc", KERNEL=="v4l2loopback", TAG+="uaccess"
RULE

# A unit instead of modprobe.d options, which would change how other apps load it.
# OBS adds its camera only when it loads the module itself, so add it here.
cat >/etc/systemd/system/deglare-camera.service <<'UNIT'
[Unit]
Description=Load v4l2loopback with a camera for OBS

[Service]
Type=oneshot
ExecStart=/usr/sbin/modprobe v4l2loopback devices=1 exclusive_caps=1 "card_label=OBS Virtual Camera"

[Install]
WantedBy=multi-user.target
UNIT

udevadm control --reload
systemctl daemon-reload
systemctl enable deglare-camera.service
systemctl restart deglare-camera.service
udevadm trigger --settle /sys/class/misc/v4l2loopback
echo "Deglare can now create its virtual camera."
