#!/usr/bin/env python3
"""Headless YOLOv5 ONNX + Arduino Uno bridge for Jetson Nano (Python 3.6).

Protocol: newline-delimited P/C/G, ACK:<letter>, DONE:<letter> at 9600 baud.
The supplied Arduino sketch handles motor motion and sends DONE after its timed sequence.
"""
import os
import sys
import time
import cv2
import numpy as np
import onnxruntime as ort
import serial
from serial.tools import list_ports

MODEL_PATH = 'best_waste98.onnx'
PORT_FALLBACK = '/dev/ttyACM0'
BAUD = 9600
CLASSES = ['plastic', 'can', 'glass']
COMMANDS = {'plastic': 'P', 'can': 'C', 'glass': 'G'}
CONF_THRES = 0.60
IOU_THRES = 0.45
SIZE = 640
STABLE_FRAMES = 4
CLEAR_FRAMES = 15
MIN_REARM_SECONDS = 8.0
ACK_TIMEOUT = 3.0
DONE_TIMEOUT = 15.0
# Boot into vision-only mode. Set ENABLE_COMMANDS=1 in the service ONLY after
# checking stepper wiring, steps per 90 degrees, homing and gate limits.
SEND_COMMANDS = os.environ.get('ENABLE_COMMANDS', '0') == '1'


def preprocess(frame):
    h, w = frame.shape[:2]
    scale = min(float(SIZE) / w, float(SIZE) / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh))
    image = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    image[py:py + nh, px:px + nw] = resized
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
    image /= 255.0
    return np.expand_dims(image, axis=0), scale, px, py


def nms(boxes, scores, threshold):
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        overlap = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area1 = max(0, boxes[i, 2] - boxes[i, 0]) * max(0, boxes[i, 3] - boxes[i, 1])
        area2 = np.maximum(0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0, boxes[rest, 3] - boxes[rest, 1])
        iou = overlap / (area1 + area2 - overlap + 1e-6)
        order = rest[iou < threshold]
    return keep


def detect_serial_port():
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in (0x2341, 0x2A03, 0x1A86):
            return p.device
    for p in ports:
        if p.device.startswith('/dev/ttyACM') or p.device.startswith('/dev/ttyUSB'):
            return p.device
    if os.path.exists(PORT_FALLBACK):
        return PORT_FALLBACK
    raise RuntimeError('Arduino serial port not found')


def wait_for_line(port, expected, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = port.readline().decode('utf-8', errors='replace').strip()
        if not line:
            continue
        print('ARDUINO:', line, flush=True)
        if line == expected:
            return True
        if line == 'UNKNOWN COMMAND':
            return False
    return False


def send_command(port, name):
    cmd = COMMANDS[name]
    port.reset_input_buffer()
    port.write((cmd + '\n').encode('ascii'))
    port.flush()
    print('JETSON SEND: {} ({})'.format(cmd, name), flush=True)
    if not wait_for_line(port, 'ACK:' + cmd, ACK_TIMEOUT):
        print('FAULT: ACK missing. No automatic retry.', flush=True)
        return False
    if not wait_for_line(port, 'DONE:' + cmd, DONE_TIMEOUT):
        print('FAULT: DONE missing. No automatic retry.', flush=True)
        return False
    return True


def classify(session, input_name, frame):
    image, _, _, _ = preprocess(frame)
    output = session.run(None, {input_name: image})[0][0]
    class_ids = np.argmax(output[:, 5:], axis=1)
    scores = output[:, 4] * np.max(output[:, 5:], axis=1)
    mask = scores >= CONF_THRES
    predictions = output[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    if len(predictions) == 0:
        return None, 0.0
    # Use class-aware NMS and the highest-scoring detection.
    boxes = predictions[:, :4].copy()
    boxes[:, 0] -= boxes[:, 2] / 2
    boxes[:, 1] -= boxes[:, 3] / 2
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    best_name, best_score = None, -1.0
    for cls in np.unique(class_ids):
        indices = np.where(class_ids == cls)[0]
        for k in nms(boxes[indices], scores[indices], IOU_THRES):
            i = indices[k]
            if scores[i] > best_score:
                best_name = CLASSES[int(cls)]
                best_score = float(scores[i])
    return best_name, best_score


def main():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_PATH)
    print('Loading model:', model_path, flush=True)
    session = ort.InferenceSession(model_path,
                                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print('Providers:', session.get_providers(), flush=True)
    print('SEND_COMMANDS:', SEND_COMMANDS, flush=True)

    # In vision-only mode the camera works even if Arduino is unplugged.
    arduino = None
    if SEND_COMMANDS:
        serial_path = detect_serial_port()
        print('Opening Arduino:', serial_path, flush=True)
        arduino = serial.Serial(serial_path, BAUD, timeout=0.2)
        time.sleep(2.0)  # Uno resets when serial is opened.
        arduino.reset_input_buffer()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        if arduino:
            arduino.close()
        raise RuntimeError('Camera unavailable')

    candidate = None
    stable = 0
    clear = 0
    locked = False
    faulted = False
    last_action = -1e9
    last_status = time.monotonic()
    frame_count = 0
    print('Ready. Headless detection running.', flush=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera read failed')
            name, score = classify(session, input_name, frame)
            frame_count += 1
            if name is None:
                candidate = None
                stable = 0
                clear += 1
                if locked and clear >= CLEAR_FRAMES and (time.monotonic() - last_action) >= MIN_REARM_SECONDS:
                    locked = False
                    print('RESET: area clear', flush=True)
            else:
                clear = 0
                if not locked and not faulted:
                    if name == candidate:
                        stable += 1
                    else:
                        candidate = name
                        stable = 1
                    if stable >= STABLE_FRAMES:
                        locked = True
                        last_action = time.monotonic()
                        print('CONFIRMED: {} {:.2f}'.format(name, score), flush=True)
                        if SEND_COMMANDS and not send_command(arduino, name):
                            # An uncertain action MUST NOT be retried automatically.
                            faulted = True
                            print('FAULT LATCHED. Service must be checked before rearming.', flush=True)
            now = time.monotonic()
            if now - last_status >= 60:
                print('STATUS: fps={:.1f} locked={} fault={}'.format(
                    frame_count / (now - last_status), locked, faulted), flush=True)
                frame_count = 0
                last_status = now
    finally:
        cap.release()
        if arduino:
            arduino.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.', flush=True)
    except Exception as e:
        print('FATAL: {}'.format(e), flush=True)
        sys.exit(1)
