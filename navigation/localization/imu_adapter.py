"""A6/v1 telemetry contract from repository 3ee72cf; transport independent.

Call once for EACH received radio packet. Do not poll the heading dashboard at
5 Hz and treat its latest snapshot as a complete 25 Hz acceleration stream.
"""
import math
import struct
from .contracts import ImuSample

# Wiring verified 2026-12-16. Packet identity is the UART, not a vehicle frame.
WIRE_ID = {'front': 2, 'rear': 1}  # USART2 PA3, USART1 PA10
SIDE_BY_ID = {wire: side for side, wire in WIRE_ID.items()}

WIRE = struct.Struct('<BBHII9hH')


def crc16(data):
    crc=0xffff
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):crc=((crc<<1) ^ (0x1021 if crc&0x8000 else 0))&0xffff
    return crc


def decode_radio(payload, host_received_monotonic_s):
    if len(payload)!=32:raise ValueError('Expected one 32-byte A6/v1 packet')
    if not math.isfinite(host_received_monotonic_s) or host_received_monotonic_s<0:
        raise ValueError('Invalid host receive time')
    f=WIRE.unpack(payload)
    if f[0]!=0xa6 or f[1]>>4!=1 or f[1]&15 not in (1,2):raise ValueError('Unknown IMU identity/version')
    if crc16(payload[:30])!=f[-1]:raise ValueError('CRC mismatch')
    return ImuSample(SIDE_BY_ID[f[1] & 15],f[2],f[4],f[3],float(host_received_monotonic_s),
        tuple(x*9.80665/1000 for x in f[8:11]),tuple(math.radians(x/100) for x in f[11:14]),
        tuple(math.radians(x/100) for x in f[5:8]))
