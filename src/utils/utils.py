import torch
import numpy as np


def clip_gradient(optimizer, grad_clip):
    """
    For calibrating misalignment gradient via cliping gradient technique
    :param optimizer:
    :param grad_clip:
    :return:
    """
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                # Clip gradients to the range [-grad_clip, grad_clip]
                param.grad.data.clamp_(-grad_clip, grad_clip)
