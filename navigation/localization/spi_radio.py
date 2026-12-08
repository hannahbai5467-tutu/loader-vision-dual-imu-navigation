import time
from pathlib import Path

def gpio_inventory(lgpio):
    result = []
    for path in sorted(Path('/dev').glob('gpiochip*')):
        if not path.name[8:].isdigit():
            continue
        number = int(path.name[8:])
        handle = None
        try:
            handle = lgpio.gpiochip_open(number)
            info = lgpio.gpio_get_chip_info(handle)
            result.append({'number': number, 'info': list(info),
                           'device_id': path.stat().st_rdev,
                           'resolved_path': str(path.resolve())})
        except Exception as exc:
            result.append({'number': number, 'error': str(exc)})
        finally:
            if handle is not None:
                lgpio.gpiochip_close(handle)
    return result


def select_gpiochip(inventory, explicit=None):
    if explicit is not None:
        return explicit
    candidates = [r for r in inventory if
                  any('pinctrl-rp1' in str(v) for v in r.get('info', []))]
    # Some Pi OS versions retain gpiochip4 as an alias of gpiochip0.
    # Compare kernel device identities, not labels: separate chips may share labels.
    devices = {}
    for row in candidates:
        key = ('device', row['device_id']) if row.get('device_id') is not None else ('number', row['number'])
        devices.setdefault(key, []).append(row)
    if len(devices) != 1:
        raise RuntimeError('Cannot uniquely identify Pi 5 pinctrl-rp1; use --list-hardware, '
                           'then specify --gpiochip NUMBER for the header controller')
    aliases = next(iter(devices.values()))
    canonical = [r['number'] for r in aliases if 'gpiochip%d' % r['number'] in r.get('info', [])]
    return min(canonical or [r['number'] for r in aliases])


class Radio:
    def __init__(self, spi, ce):
        self.spi, self.ce = spi, ce
        self.invalid_widths = 0
        self.payload_mode = 'fixed32'
        self._expected_registers = None
        self._expected_address = None
        self._next_health_check = 0.0

    def command(self, cmd, data=(), read=0):
        return self.spi.xfer2([cmd] + list(data) + [0xff]*read)[1:]

    def read_reg(self, reg, count=1):
        return self.command(reg, read=count)

    def write_reg(self, reg, data):
        self.command(0x20 | reg, [data] if isinstance(data, int) else data)

    def configure(self, channel, address, rate, payload_mode='fixed32'):
        self._expected_registers = None
        if payload_mode not in ('fixed32', 'legacy-dynamic'):
            raise ValueError('Unsupported payload mode')
        self.payload_mode = payload_mode
        self.ce(0)
        time.sleep(.005)
        self.write_reg(0x00, 0x08)  # power down, one-byte RF CRC
        self.write_reg(0x03, 3)     # five-byte address
        self.write_reg(0x0a, address)
        self.write_reg(0x10, address)
        if self.read_reg(0x0a, 5) != list(address) or self.read_reg(0x03) != [3]:
            raise RuntimeError('SPI register readback failed: check SPI enable, power and wiring')
        # radio-stream uses one fixed 32-byte payload, FEATURE=DYNPD=0.
        # The old USB-carrier firmware used dynamic 16-byte fragments.
        dynamic = payload_mode == 'legacy-dynamic'
        feature = 4 if dynamic else 0
        self.write_reg(0x1d, feature)
        if self.read_reg(0x1d) != [feature]:
            self.command(0x50, [0x73])
            self.write_reg(0x1d, feature)
        values = {0x01: 1, 0x02: 1, 0x03: 3, 0x05: channel,
                  0x06: {'250k': 0x26, '1m': 0x06, '2m': 0x0e}[rate],
                  0x11: 16 if dynamic else 32, 0x1c: 1 if dynamic else 0, 0x1d: feature}
        for reg, value in values.items():
            self.write_reg(reg, value)
            actual = self.read_reg(reg)
            if actual != [value]:
                raise RuntimeError('Register 0x%02x readback %r != %r' % (reg, actual, [value]))
        self.write_reg(0x07, 0x70)
        self.command(0xe2)  # discard old RX data before measurement
        self.command(0xe1)  # discard any old ACK/TX data
        self.write_reg(0x00, 0x0b)  # power up, RX, one-byte RF CRC
        time.sleep(.005)
        if self.read_reg(0x00) != [0x0b]:
            raise RuntimeError('Failed to enter RX mode')
        self._expected_registers = {0: 0x0b, **values}
        self._expected_address = list(address)
        self._next_health_check = 0.0
        return {'registers': {hex(reg): self.read_reg(reg)[0] for reg in [0, *values]},
                'address_spi_order': bytes(self.read_reg(0x0a, 5)).hex(' ')}

    def read_payload(self):
        now = time.monotonic()
        if self._expected_registers is not None and now >= self._next_health_check:
            for reg, expected in self._expected_registers.items():
                actual = self.read_reg(reg)
                if actual != [expected]:
                    raise RuntimeError('Radio configuration lost: register 0x%02x %r != %r; '
                                       'check module power/SPI and reinitialize' %
                                       (reg, actual, [expected]))
            if self.read_reg(0x0a, 5) != self._expected_address:
                raise RuntimeError('Radio RX address changed; check module power/SPI and reinitialize')
            self._next_health_check = now + 1.0
        fifo = self.read_reg(0x17)[0]
        # This RX-only driver flushes TX and does not queue ACK payloads:
        # TX_EMPTY must stay set. Reserved bits and RX_FULL+RX_EMPTY are invalid.
        # In particular, an all-zero SPI reply must never become a fake packet.
        if fifo & 0x8c or not fifo & 0x10 or fifo & 3 == 3:
            raise RuntimeError('Invalid RX FIFO_STATUS 0x%02x; check module power/SPI' % fifo)
        if fifo & 1:
            return None
        width = 32 if self.payload_mode == 'fixed32' else self.command(0x60, read=1)[0]
        if not 1 <= width <= 32:
            self.invalid_widths += 1
            self.command(0xe2)
            self.write_reg(0x07, 0x40)
            return None
        payload = bytes(self.command(0x61, read=width))
        self.write_reg(0x07, 0x40)
        return payload

    def stop(self):
        self.ce(0)
        self.write_reg(0x00, 0x08)


