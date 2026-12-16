#!/usr/bin/env python3
"""Headless Jetson Nano sorter, Python 3.6.

NO home sensor exists. Only auto-arms when a human-verified persistent HOME
marker exists. Marks UNKNOWN *before* any motion; restores HOME only after
Arduino DONE (which is sent after returning to 0). Uncertain state blocks boot.
A moved/stalled rotor cannot be detected; physical guarding is mandatory.
"""
import os
import sys
import time
import serial
import detect_boot as base

STATE_PATH = '/home/jetson/yolov5/.sorter_home_state'
BAUD = 9600
original_send = base.send_command


def read_state():
    try:
        with open(STATE_PATH, 'r') as f:
            return f.read().strip()
    except IOError:
        return 'UNKNOWN'


def write_state(value):
    if value not in ('HOME', 'UNKNOWN'):
        raise ValueError('Invalid state')
    temp = STATE_PATH + '.tmp'
    with open(temp, 'w') as f:
        f.write(value + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.rename(temp, STATE_PATH)
    directory = os.open(os.path.dirname(STATE_PATH), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def query(port, cmd, expected, timeout=3.0):
    port.reset_input_buffer()
    port.write((cmd + '\n').encode('ascii'))
    port.flush()
    print('JETSON SEND:', cmd, flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = port.readline().decode('utf-8', errors='replace').strip()
        if not line:
            continue
        print('ARDUINO:', line, flush=True)
        if line == expected:
            return True
        if line.startswith('ERR:'):
            raise RuntimeError(line)
    raise RuntimeError('Timeout waiting for ' + expected)


def sorted_command(port, name):
    try:
        # Metal decision before choosing any motor command.
        port.reset_input_buffer()
        port.write(b'CHECK\n')
        port.flush()
        print('JETSON SEND: CHECK', flush=True)
        metal = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            line = port.readline().decode('utf-8', errors='replace').strip()
            if line:
                print('ARDUINO:', line, flush=True)
            if line in ('METAL:C', 'METAL:N'):
                metal = line
                break
            if line.startswith('ERR:'):
                raise RuntimeError(line)
        if metal is None:
            raise RuntimeError('No metal sensor reply')
        selected = 'can' if metal == 'METAL:C' else name
        print('YOLO: {} | METAL: {} | FINAL: {}'.format(name, metal, selected), flush=True)
        # If power, service or serial connection dies during movement, we MUST
        # not blindly reset the motor position on the next boot.
        write_state('UNKNOWN')
        if not original_send(port, selected):
            raise RuntimeError('ACK/DONE missing; position unknown')
        write_state('HOME')
        return True
    except Exception as exc:
        print('FAULT: {}; no automatic retry'.format(exc), flush=True)
        return False


def main():
    if read_state() != 'HOME':
        print('SAFETY STOP: home position unverified. Manual re-arm required.', flush=True)
        return 2
    port = None
    real_constructor = base.serial.Serial
    real_sender = base.send_command
    try:
        path = base.detect_serial_port()
        port = serial.Serial(path, BAUD, timeout=0.2)
        time.sleep(2.2)  # Arduino Uno resets when serial is opened.
        query(port, 'STATUS', 'STATUS:DISARMED:POS=0')
        # Mark UNKNOWN even if ZERO succeeds but the process exits before
        # accepting commands? No motion has yet occurred, so HOME remains valid.
        query(port, 'ZERO', 'READY:ZERO')
        print('AUTO MODE: assumed physical 0-degree home; NO homing sensor.', flush=True)
        base.serial.Serial = lambda *args, **kwargs: port
        base.send_command = sorted_command
        base.SEND_COMMANDS = True
        base.main()
        return 0
    except Exception as exc:
        print('FAULT: {}'.format(exc), flush=True)
        return 1
    finally:
        base.serial.Serial = real_constructor
        base.send_command = real_sender
        if port is not None and port.is_open:
            port.close()


if __name__ == '__main__':
    sys.exit(main())
