"""Функция потерь и метрики для многоклассовой сегментации (выход — softmax, маска — one-hot)."""
from __future__ import annotations

import tensorflow as tf


def dice_coef(y_true, y_pred, smooth: float = 1.0):
    """Средний по классам коэффициент Dice (сумма по батчу и пикселям)."""
    y_true = tf.cast(y_true, y_pred.dtype)
    axes = (0, 1, 2)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    total = tf.reduce_sum(y_true, axis=axes) + tf.reduce_sum(y_pred, axis=axes)
    return tf.reduce_mean((2.0 * intersection + smooth) / (total + smooth))


def dice_ce_loss(y_true, y_pred, dice_weight: float = 0.5):
    """Кросс-энтропия + Dice loss."""
    y_true = tf.cast(y_true, y_pred.dtype)
    ce = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred))
    return ce + dice_weight * (1.0 - dice_coef(y_true, y_pred))
