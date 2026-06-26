#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod


class BasePredictor(ABC):
    def __init__(self, device="cpu"):
        self.device = device

    @abstractmethod
    def predict(self, inputs):
        pass