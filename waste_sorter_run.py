#!/usr/bin/env python3
"""Jetson Nano Python 3.6: supervised YOLO + metal-first + motor integration.

Run interactively only. Do not put this program into a boot service.
Before arming, physically check the machine is at its 0-degree home position.
Relies on detect_boot.py and Arduino firmware supporting STATUS, ZERO, CHECK,
P/C/G, ACK:<letter>, DONE:<letter>.
"""
import sys
import time
import serial
import detect_boot as base

BAUD = 9600

def get_response(port, valid, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = port.readline().decode('utf-8', errors='replace').strip()
        if line:
            print('ARDUINO:', line, flush=True)
            if line in valid:
                return line
            if line.startswith('ERR:'):
                raise RuntimeError('Arduino error: ' + line)
    raise RuntimeError('Arduino response timed out')

def query(port, command, expected, timeout=3.0):
    port.reset_input_buffer()
    port.write((command + '\n').encode('ascii'))
    port.flush()
    print('JETSON SEND:', command, flush=True)
    return get_response(port, expected, timeout)

def sorted_command(port, yolo_name):
    """Arduino metal measurement takes precedence over YOLO class result."""
    try:
        metal = query(port, 'CHECK', ('METAL:C', 'METAL:N'))
    except Exception as exc:
        print('FAULT: CHECK failed: {}. Motor command blocked.'.format(exc), flush=True)
        return False
    selected = 'can' if metal == 'METAL:C' else yolo_name
    print('YOLO: {} | METAL: {} | FINAL: {}'.format(yolo_name, metal, selected), flush=True)
    return original_send(port, selected)

# Save the real command sender before replacing it.
original_send = base.send_command

def main():
    if not sys.stdin.isatty():
        raise RuntimeError('Interactive terminal required; never auto-arm at boot')
    print('MOTOR SAFETY: clear obstacles and verify 0-degree HOME before ZERO.', flush=True)
    print('Arduino will reset when USB serial is opened.', flush=True)
    path = base.detect_serial_port()
    port = serial.Serial(path, BAUD, timeout=0.2)
    try:
        time.sleep(2.2)
        query(port, 'STATUS', ('STATUS:DISARMED:POS=0',))
        print('Look at the actual turntable. It MUST be at 0-degree HOME.', flush=True)
        print('Type ZERO and Enter ONLY if home is physically verified.', flush=True)
        approval = input('Confirm physical HOME (ZERO) or press Enter to cancel: ').strip()
        if approval != 'ZERO':
            print('CANCELLED: no motor commands sent.', flush=True)
            return
        query(port, 'ZERO', ('READY:ZERO',))
        print('ARMED for this single interactive run. Keep hands clear.', flush=True)
        # Pass the *same* open port to detect_boot.main(), so Arduino does not
        # reset from another USB connection. The base program owns its close().
        real_constructor = base.serial.Serial
        try:
            base.serial.Serial = lambda *args, **kwargs: port
            base.send_command = sorted_command
            base.SEND_COMMANDS = True
            base.main()
        finally:
            base.serial.Serial = real_constructor
            base.send_command = original_send
    finally:
        if port.is_open:
            port.close()
        print('STOPPED. Recheck home and re-arm before another run.', flush=True)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nStopped by operator.', flush=True)
    except Exception as exc:
        print('FAULT: {}'.format(exc), flush=True)
        sys.exit(1)
