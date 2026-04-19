class BitWriter:
    def __init__(self):
        self._bytes = bytearray()
        self._acc = 0
        self._nbits = 0

    def write_bits(self, value, length):
        if length == 0:
            return
        self._acc = (self._acc << length) | value
        self._nbits += length
        while self._nbits >= 8:
            shift = self._nbits - 8
            self._bytes.append((self._acc >> shift) & 0xFF)
            self._acc &= (1 << shift) - 1
            self._nbits = shift

    def flush(self):
        if self._nbits > 0:
            pad = 8 - self._nbits
            self._acc = (self._acc << pad) | ((1 << pad) - 1)
            self._bytes.append(self._acc & 0xFF)
            self._acc = 0
            self._nbits = 0
        return bytes(self._bytes)


class BitReader:
    def __init__(self, data):
        self._data = data
        self._pos = 0
        self._acc = 0
        self._nbits = 0

    def read_bits(self, length):
        while self._nbits < length:
            if self._pos >= len(self._data):
                self._acc = (self._acc << 8) | 0xFF
            else:
                self._acc = (self._acc << 8) | self._data[self._pos]
                self._pos += 1
            self._nbits += 8
        shift = self._nbits - length
        value = (self._acc >> shift) & ((1 << length) - 1)
        self._acc &= (1 << shift) - 1
        self._nbits = shift
        return value

    def read_bit(self):
        return self.read_bits(1)
