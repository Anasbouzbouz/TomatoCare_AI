"""Grad-CAM à partir du logit prédit et de la couche out_relu."""
from functools import lru_cache

import cv2
import numpy as np
import tensorflow as tf


@lru_cache(maxsize=1)
def feature_extractor(model):
    backbone = model.layers[0]
    return tf.keras.Model(backbone.inputs, backbone.get_layer("out_relu").output)


def heatmap(model, batch, class_index):
    activations = feature_extractor(model)(batch, training=False)
    head = model.layers[1:]
    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(activations)
        features = activations
        for layer in head[:-1]:
            features = layer(features, training=False)
        output = head[-1]
        logits = tf.linalg.matmul(features, output.kernel) + output.bias
        if int(tf.argmax(logits[0])) != class_index:
            return None
        score = logits[0, class_index]
    gradients = tape.gradient(score, activations)
    if gradients is None or not np.isfinite(gradients.numpy()).all():
        return None
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))
    cam = tf.nn.relu(tf.reduce_sum(activations[0] * weights, axis=-1)).numpy()
    if not np.isfinite(cam).all() or np.ptp(cam) <= 1e-8:
        return None
    return cam / cam.max()


def generate_gradcam(model, batch, class_index):
    cam = heatmap(model, batch, class_index)
    if cam is None:
        return None
    image = ((batch[0].numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    resized = cv2.resize(cam, (width, height))
    color = cv2.applyColorMap(np.uint8(resized * 255), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image, 0.6, color, 0.4, 0)
