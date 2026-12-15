#!/usr/bin/env python3
"""Interactive camera-view waste sorting on Jetson Nano (Python 3.6).

Uses waste_sorter_run.py for safety interlock, Arduino CHECK, and motor control;
adds a live OpenCV preview at each inference. Never run as a boot service.
"""
import cv2
import time
import waste_sorter_run as sorter
import detect_boot as base

original_classify = base.classify
original_sorted_command = sorter.sorted_command
original_query = sorter.query
pending_yolo = None

last_metal = 'not checked'
last_final = 'none'
frame_count = 0
fps_time = time.monotonic()
fps = 0.0


def classify_with_view(session, input_name, frame):
    global frame_count, fps_time, fps
    name, score = original_classify(session, input_name, frame)
    now = time.monotonic()
    frame_count += 1
    if now - fps_time >= 1.0:
        fps = frame_count / (now - fps_time)
        frame_count = 0
        fps_time = now

    view = frame.copy()
    label = '{} {:.2f}'.format(name, score) if name else 'none'
    lines = [
        'YOLO: ' + label,
        'METAL: {}    FINAL: {}'.format(last_metal, last_final),
        'FPS: {:.1f}    press q to stop'.format(fps),
    ]
    cv2.rectangle(view, (0, 0), (view.shape[1], 96), (0, 0, 0), -1)
    for idx, line in enumerate(lines):
        cv2.putText(view, line, (10, 25 + idx * 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow('Waste sorter - live camera', view)
    if (cv2.waitKey(1) & 0xff) == ord('q'):
        raise KeyboardInterrupt()
    return name, score


def query_with_view(port, command, expected, timeout=3.0):
    global last_metal, last_final
    response = original_query(port, command, expected, timeout)
    if command == 'CHECK':
        last_metal = 'C' if response == 'METAL:C' else 'N'
        last_final = 'can' if last_metal == 'C' else pending_yolo
    return response


def sorted_command_with_view(port, yolo_name):
    global last_metal, last_final, pending_yolo
    pending_yolo = yolo_name
    last_metal = 'checking'
    last_final = 'pending'
    return original_sorted_command(port, yolo_name)


def main():
    base.classify = classify_with_view
    sorter.sorted_command = sorted_command_with_view
    sorter.query = query_with_view
    try:
        sorter.main()
    finally:
        base.classify = original_classify
        sorter.sorted_command = original_sorted_command
        sorter.query = original_query
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped by operator.', flush=True)
