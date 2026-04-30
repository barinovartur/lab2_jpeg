import numpy as np

# Стандартные таблицы квантования JPEG (ITU-T T.81, Annex K) для quality=50
Q_LUMA_50 = np.array([
    [16, 11, 10, 16,  24,  40,  51,  61],
    [12, 12, 14, 19,  26,  58,  60,  55],
    [14, 13, 16, 24,  40,  57,  69,  56],
    [14, 17, 22, 29,  51,  87,  80,  62],
    [18, 22, 37, 56,  68, 109, 103,  77],
    [24, 35, 55, 64,  81, 104, 113,  92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103,  99],
], dtype=np.int32)

Q_CHROMA_50 = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.int32)


def scale_table(qtable, quality):
    # Масштабируем таблицу под заданное качество по формуле из стандарта
    q = int(quality)
    if q < 50:
        s = 5000.0 / q
    else:
        s = 200.0 - 2.0 * q
    scaled = np.ceil(qtable * s / 100.0).astype(np.int32)
    return np.clip(scaled, 1, 255)


def quantize(block, qtable):
    # Квантование одного блока: делим на таблицу и округляем
    return np.round(block / qtable).astype(np.int32)


def dequantize(qblock, qtable):
    # Обратное квантование одного блока: умножаем на таблицу
    return qblock.astype(np.float64) * qtable


def quantize_all(blocks, qtable):
    return np.round(blocks / qtable).astype(np.int32)


def dequantize_all(qblocks, qtable):
    return qblocks.astype(np.float64) * qtable
