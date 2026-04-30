# VLC (Variable Length Coding): каждое число кодируется как категория + мантисса.
# Категория — сколько бит нужно для хранения |value|.
# Мантисса — само значение; отрицательные хранятся инвертированными.


def get_category(value):
    v = abs(int(value))
    return 0 if v == 0 else v.bit_length()


def encode_value(value, category):
    if category == 0:
        return 0
    if value >= 0:
        return int(value)
    # Отрицательные числа: храним value + 2^category - 1
    return int(value) + (1 << category) - 1


def decode_value(bits, category):
    if category == 0:
        return 0
    # Если старший бит = 1 — положительное, иначе — отрицательное
    if bits & (1 << (category - 1)):
        return int(bits)
    return int(bits) - (1 << category) + 1
