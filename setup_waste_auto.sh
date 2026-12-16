#!/bin/bash
# Install headless supervised-once auto operation; no motors move during install.
set -euo pipefail
cd /home/jetson/yolov5
python3 -m py_compile waste_sorter_auto.py waste_sorter_arm_home.py
sudo mkdir -p /etc/systemd/system/waste-yolo.service.d
sudo tee /etc/systemd/system/waste-yolo.service.d/auto.conf >/dev/null <<'EOF'
[Service]
ExecStart=
ExecStart=/usr/bin/python3 -u /home/jetson/yolov5/waste_sorter_auto.py
Environment=OPENBLAS_CORETYPE=ARMV8
Environment=PYTHONUNBUFFERED=1
EOF
sudo systemctl daemon-reload
sudo systemctl enable waste-yolo
sudo systemctl stop waste-yolo
printf 'Installed, service STOPPED. Physically check HOME then run:\n'
printf '  python3 /home/jetson/yolov5/waste_sorter_arm_home.py\n'
printf 'Do not start until you have confirmed HOME and cleared obstacles.\n'
