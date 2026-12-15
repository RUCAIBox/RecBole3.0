# MIT License
#
# Copyright (c) 2025 YRY
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from recbole3.model.r2ec.config import R2ecConfig

__all__ = ["R2ecConfig", "R2ecModel", "R2ecPipeline", "RecPOTrainer"]


def __getattr__(name: str):
    if name == "R2ecModel":
        from .model import R2ecModel

        return R2ecModel
    if name == "R2ecPipeline":
        from .pipeline import R2ecPipeline

        return R2ecPipeline
    if name == "RecPOTrainer":
        from .trainer import RecPOTrainer

        return RecPOTrainer
    raise AttributeError(name)
