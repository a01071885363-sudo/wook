#!/usr/bin/env python3
"""Safe metal-priority integration test for Jetson Nano (Python 3.6).
Uses existing detect_boot.py for YOLO inference and stable-object triggering.
Sends Arduino CHECK, never sends P/C/G or drives motors.
"""
import time
import detect_boot as base

CHECK_TIMEOUT = 3.0


def check_and_preview(port, detected_name):
    # Camera has confirmed that an object is present; check metal first
    # when deciding its FINAL class. This is a dry-run only.
    port.reset_input_buffer()
    port.write(b'CHECK\n')
    port.flush()
    print('JETSON SEND: CHECK', flush=True)
    deadline = time.monotonic() + CHECK_TIMEOUT
    answer = None
    while time.monotonic() < deadline:
        line = port.readline().decode('utf-8', errors='replace').strip()
        if not line:
            continue
        print('ARDUINO:', line, flush=True)
        if line in ('METAL:C', 'METAL:N'):
            answer = line
            break
    if answer is None:
        print('FAULT: no valid METAL response; no sorting command sent', flush=True)
        return False
    final_name = 'can' if answer == 'METAL:C' else detected_name
    print('YOLO: {} | FINAL: {} | TEST ONLY (NO MOTOR COMMAND)'.format(
        detected_name, final_name), flush=True)
    return True


if __name__ == '__main__':
    # Open Arduino port through existing code, but never send sorting letters.
    base.SEND_COMMANDS = True
    base.send_command = check_and_preview
    base.main()
