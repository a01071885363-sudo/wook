#!/bin/bash
set -eu
ME="$(id -un)"
BASE="$HOME/yolov5"
if [ ! -f "$BASE/detect_boot.py" ] || [ ! -f "$BASE/best_waste98.onnx" ]; then
    echo "Missing detect_boot.py or best_waste98.onnx in $BASE"
    exit 1
fi
if ! python3 -m py_compile "$BASE/detect_boot.py"; then
    echo "Python syntax check failed"
    exit 1
fi
if [ ! -e /usr/bin/python3 ]; then
    echo "Python3 not found"
    exit 1
fi
TMP="$(mktemp)"
cat > "$TMP" <<EOF
[Unit]
Description=Waste sorting YOLOv5 ONNX detector (headless)
After=multi-user.target

[Service]
Type=simple
User=$ME
WorkingDirectory=$BASE
Environment=PYTHONUNBUFFERED=1
Environment=ENABLE_COMMANDS=0
ExecStart=/usr/bin/python3 -u $BASE/detect_boot.py
Restart=always
RestartSec=15
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
sudo install -m 0644 "$TMP" /etc/systemd/system/waste-yolo.service
rm "$TMP"
sudo systemctl daemon-reload
sudo systemctl enable waste-yolo.service
echo "Installed. YOLO will start on boot in VISION-ONLY mode."
echo "To start now: sudo systemctl start waste-yolo"
echo "To inspect: sudo systemctl status waste-yolo --no-pager"
echo "To view last logs: sudo journalctl -u waste-yolo -n 20 --no-pager"
echo "To stop: sudo systemctl stop waste-yolo"
echo "Do NOT enable motor commands until wiring, homing and motion are calibrated."
