#!/usr/bin/env python3
"""ONE-TIME manual operator confirmation of 0-degree HOME, no motor movement."""
import sys
import waste_sorter_auto as auto

if not sys.stdin.isatty():
    sys.exit('Interactive terminal required.')
print('Turn OFF motor power. Confirm the turntable is physically at 0-degree HOME.')
print('No sensor can check this. NEVER arm when the position is uncertain.')
reply = input('If physically verified, type HOME and Enter: ').strip()
if reply != 'HOME':
    print('CANCELLED: no changes.')
    sys.exit(1)
auto.write_state('HOME')
print('HOME confirmed. Safe startup assumption saved; do not move platter by hand.')
