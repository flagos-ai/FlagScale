# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copied from https://github.com/alibaba/Pai-Megatron-Patch/blob/8949a6647cbf6b39837ad3dd911fa4aa0726895b/megatron_patch/data/energon/chatml.py.

import pickle
import re
from dataclasses import dataclass

from webdataset.autodecode import Decoder

from megatron.energon.epathlib.epath import EPath
from megatron.energon.flavors.base_dataset import Sample
from megatron.energon.flavors.webdataset import DefaultGenericWebdatasetFactory


@dataclass
class ChatMLSample(Sample):
    """multi-turn complex samples with images and videos"""

    imgs: list[str]
    videos: list[list[str]]
    conversation: str  # JSON string of GPT-format conversations


class NestedImagesPathHandler:
    def __init__(self, imagespec):
        """Create an image handler.

        :param imagespec: short string indicating the type of decoding
        """
        self.extensions = ["jpgs", "videos"]
        self.extensions_mapping = {"jpgs": "jpg", "videos": "jpg"}

    def __call__(self, key, data):
        """Perform nested image decoding.

        :param key: file name extension
        :param data: binary data
        """
        extension = re.sub(r".*[.]", "", key)
        if extension.lower() not in self.extensions:
            return None
        data = pickle.loads(data)
        return data


class ChatMLWebdataset(DefaultGenericWebdatasetFactory[ChatMLSample]):
    """Decode JSON and path lists before Energon maps fields to ChatMLSample."""

    __sample_type__ = ChatMLSample

    def __init__(
        self,
        path: EPath,
        *,
        auto_decode: bool = True,
        image_decode="torchrgb",
        ignore_decoder_errors: bool = False,
        av_decode="AVDecoder",
        video_decode_audio: bool = False,
        **kwargs,
    ):
        # Energon 6 passes decoder options, 7 passes a decoder object (None disables
        # decoding). ChatML stores paths, so neither version needs an AV decoder.
        decode_paths = kwargs.pop("decoder", True) is not None and auto_decode
        super().__init__(path, **kwargs)
        self._decoder = Decoder([NestedImagesPathHandler(image_decode)]) if decode_paths else None

    def load_sample(self, sample):
        if self._decoder is not None:
            sample = self._decoder(sample)
        return super().load_sample(sample)
