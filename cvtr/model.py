"""Архитектура: U-Net-подобная сеть (энкодер–декодер со skip-связями)."""
from __future__ import annotations

import keras
from keras import layers

# Энкодер уменьшает изображение в 2**7 раз, поэтому размер должен делиться на 128.
_DEPTH = 7


def _downsample(filters: int, size: int = 4, batch_norm: bool = True) -> keras.Sequential:
    block = keras.Sequential()
    block.add(layers.Conv2D(filters, size, strides=2, padding="same", use_bias=False,
                            kernel_initializer=keras.initializers.GlorotNormal()))
    if batch_norm:
        block.add(layers.BatchNormalization())
    block.add(layers.LeakyReLU())
    return block


def _upsample(filters: int, size: int = 4, dropout: bool = False) -> keras.Sequential:
    block = keras.Sequential()
    block.add(layers.Conv2DTranspose(filters, size, strides=2, padding="same", use_bias=False,
                                     kernel_initializer=keras.initializers.GlorotNormal()))
    block.add(layers.BatchNormalization())
    if dropout:
        block.add(layers.Dropout(0.25))
    block.add(layers.ReLU())
    return block


def build_unet(num_classes: int, size=(256, 256)) -> keras.Model:
    """Собирает модель. Выход — softmax по ``num_classes`` каналам (фон = класс 0)."""
    if num_classes < 2:
        raise ValueError("num_classes должен быть >= 2 (фон + хотя бы один класс)")
    if any(s % (2 ** _DEPTH) for s in size):
        raise ValueError(f"Размер входа {size} должен делиться на {2 ** _DEPTH}")

    downs = [
        _downsample(64, batch_norm=False),
        _downsample(128),
        _downsample(256),
        _downsample(512),
        _downsample(512),
        _downsample(512),
        _downsample(512),
    ]
    ups = [
        _upsample(512, dropout=True),
        _upsample(512, dropout=True),
        _upsample(512, dropout=True),
        _upsample(256),
        _upsample(128),
        _upsample(64),
    ]

    inputs = layers.Input(shape=(*size, 3))
    x = inputs
    skips = []
    for down in downs:
        x = down(x)
        skips.append(x)

    # самый глубокий слой — «дно» U, в skip-связи он не участвует
    for up, skip in zip(ups, reversed(skips[:-1])):
        x = up(x)
        x = layers.Concatenate()([x, skip])

    outputs = layers.Conv2DTranspose(
        num_classes, 4, strides=2, padding="same", activation="softmax",
        kernel_initializer=keras.initializers.GlorotNormal(),
    )(x)
    return keras.Model(inputs, outputs, name="unet_like")
