"""Transformers-compatible implementation of EasyOCR's CRNN recognizer."""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_crnn import CrnnConfig


@dataclass
class CrnnModelOutput(ModelOutput):
    """Output of :class:`CrnnModel`.

    Attributes
    ----------
    logits : torch.FloatTensor, optional
        Raw CTC logits with shape ``(batch_size, sequence_length, num_labels)``.
        Label index ``config.blank_token_id`` represents the blank label.
    resized_widths : torch.LongTensor, optional
        Content width of each preprocessed image before right padding. This is
        populated by :meth:`CrnnModel.forward_images`.
    """

    logits: Optional[torch.FloatTensor] = None
    resized_widths: Optional[torch.LongTensor] = None


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size, hidden_size, bidirectional=True, batch_first=True
        )
        self.linear = nn.Linear(hidden_size * 2, output_size)

    def forward(self, inputs):
        try:
            self.rnn.flatten_parameters()
        except (AttributeError, RuntimeError):
            # Dynamically quantized LSTMs do not support flatten_parameters.
            pass
        recurrent, _ = self.rnn(inputs)
        return self.linear(recurrent)


class VGGFeatureExtractor(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        channels = [
            output_channels // 8,
            output_channels // 4,
            output_channels // 2,
            output_channels,
        ]
        self.ConvNet = nn.Sequential(
            nn.Conv2d(input_channels, channels[0], 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(channels[0], channels[1], 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(channels[1], channels[2], 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(channels[2], channels[2], 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(channels[2], channels[3], 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(True),
            nn.Conv2d(channels[3], channels[3], 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels[3]),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(channels[3], channels[3], 2, 1, 0),
            nn.ReLU(True),
        )

    def forward(self, pixel_values):
        return self.ConvNet(pixel_values)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, inputs):
        residual = inputs
        outputs = self.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        if self.downsample is not None:
            residual = self.downsample(inputs)
        return self.relu(outputs + residual)


class ResNet(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        output_channel_block = [
            output_channels // 4,
            output_channels // 2,
            output_channels,
            output_channels,
        ]
        self.inplanes = output_channels // 8
        self.conv0_1 = nn.Conv2d(
            input_channels, output_channels // 16, 3, 1, 1, bias=False
        )
        self.bn0_1 = nn.BatchNorm2d(output_channels // 16)
        self.conv0_2 = nn.Conv2d(
            output_channels // 16, self.inplanes, 3, 1, 1, bias=False
        )
        self.bn0_2 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool1 = nn.MaxPool2d(2, 2, 0)
        self.layer1 = self._make_layer(output_channel_block[0], 1)
        self.conv1 = nn.Conv2d(
            output_channel_block[0], output_channel_block[0], 3, 1, 1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(output_channel_block[0])

        self.maxpool2 = nn.MaxPool2d(2, 2, 0)
        self.layer2 = self._make_layer(output_channel_block[1], 2)
        self.conv2 = nn.Conv2d(
            output_channel_block[1], output_channel_block[1], 3, 1, 1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(output_channel_block[1])

        self.maxpool3 = nn.MaxPool2d(2, (2, 1), (0, 1))
        self.layer3 = self._make_layer(output_channel_block[2], 5)
        self.conv3 = nn.Conv2d(
            output_channel_block[2], output_channel_block[2], 3, 1, 1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(output_channel_block[2])

        self.layer4 = self._make_layer(output_channel_block[3], 3)
        self.conv4_1 = nn.Conv2d(
            output_channel_block[3],
            output_channel_block[3],
            2,
            (2, 1),
            (0, 1),
            bias=False,
        )
        self.bn4_1 = nn.BatchNorm2d(output_channel_block[3])
        self.conv4_2 = nn.Conv2d(
            output_channel_block[3], output_channel_block[3], 2, 1, 0, bias=False
        )
        self.bn4_2 = nn.BatchNorm2d(output_channel_block[3])

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(BasicBlock(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, inputs):
        outputs = self.relu(self.bn0_1(self.conv0_1(inputs)))
        outputs = self.relu(self.bn0_2(self.conv0_2(outputs)))
        outputs = self.maxpool1(outputs)
        outputs = self.layer1(outputs)
        outputs = self.relu(self.bn1(self.conv1(outputs)))
        outputs = self.maxpool2(outputs)
        outputs = self.layer2(outputs)
        outputs = self.relu(self.bn2(self.conv2(outputs)))
        outputs = self.maxpool3(outputs)
        outputs = self.layer3(outputs)
        outputs = self.relu(self.bn3(self.conv3(outputs)))
        outputs = self.layer4(outputs)
        outputs = self.relu(self.bn4_1(self.conv4_1(outputs)))
        return self.relu(self.bn4_2(self.conv4_2(outputs)))


class ResNetFeatureExtractor(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.ConvNet = ResNet(input_channels, output_channels)

    def forward(self, pixel_values):
        return self.ConvNet(pixel_values)


class CrnnPreTrainedModel(PreTrainedModel):
    config_class = CrnnConfig
    base_model_prefix = "crnn"
    main_input_name = "pixel_values"


class CrnnModel(CrnnPreTrainedModel):
    """EasyOCR CRNN exposed through the Transformers model API.

    Parameters
    ----------
    config : CrnnConfig
        Model architecture and label-space configuration.
    """

    def __init__(self, config):
        super().__init__(config)
        extractor_class = (
            ResNetFeatureExtractor
            if config.feature_extractor == "resnet"
            else VGGFeatureExtractor
        )
        # Capitalized names deliberately match released EasyOCR state dictionaries.
        self.FeatureExtraction = extractor_class(
            config.input_channels, config.output_channels
        )
        self.AdaptiveAvgPool = nn.AdaptiveAvgPool2d((None, 1))
        self.SequenceModeling = nn.Sequential(
            BidirectionalLSTM(
                config.output_channels, config.hidden_size, config.hidden_size
            ),
            BidirectionalLSTM(
                config.hidden_size, config.hidden_size, config.hidden_size
            ),
        )
        self.Prediction = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def _preprocess_images(self, images, image_height=None, max_width=None):
        """Convert differently sized PIL images into one EasyOCR input batch.

        Parameters
        ----------
        images : list of PIL.Image.Image
            Non-empty list of images. Images may have different dimensions and
            modes.
        image_height : int, optional
            Target height. Defaults to ``config.image_height``.
        max_width : int, optional
            Maximum resized width. Wider images are compressed to this width.

        Returns
        -------
        pixel_values : torch.FloatTensor
            Normalized, right-padded batch with shape
            ``(batch, channels, image_height, padded_width)``.
        resized_widths : torch.LongTensor
            Width of each image before right padding.

        Raises
        ------
        TypeError
            If ``images`` is not a list of PIL images.
        ValueError
            If the list is empty, dimensions are invalid, or the configured
            channel count is unsupported.
        """
        if not isinstance(images, (list, tuple)) or not all(
            isinstance(image, Image.Image) for image in images
        ):
            raise TypeError("images must be a list or tuple of PIL images")
        if not images:
            raise ValueError("images must contain at least one PIL image")

        image_height = (
            self.config.image_height if image_height is None else image_height
        )
        if image_height <= 0:
            raise ValueError("image_height must be positive")
        if max_width is not None and max_width <= 0:
            raise ValueError("max_width must be positive when supplied")

        image_modes = {1: "L", 3: "RGB", 4: "RGBA"}
        image_mode = image_modes.get(self.config.input_channels)
        if image_mode is None:
            raise ValueError(
                "PIL preprocessing supports 1, 3, or 4 input channels, got "
                f"{self.config.input_channels}"
            )

        resampling = getattr(Image, "Resampling", Image).BICUBIC
        image_tensors = []
        resized_widths = []
        for image in images:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("PIL images must have positive dimensions")
            resized_width = max(1, math.ceil(image_height * width / height))
            if max_width is not None:
                resized_width = min(resized_width, max_width)

            resized = image.convert(image_mode).resize(
                (resized_width, image_height), resampling
            )
            image_array = np.array(resized, dtype=np.float32, copy=True)
            if image_array.ndim == 2:
                image_array = image_array[:, :, None]
            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
            image_tensor = image_tensor.div(255.0).sub(0.5).div(0.5)
            image_tensors.append(image_tensor)
            resized_widths.append(resized_width)

        padded_width = max(resized_widths)
        padded_tensors = []
        for image_tensor, resized_width in zip(image_tensors, resized_widths):
            padded = image_tensor.new_empty(
                (self.config.input_channels, image_height, padded_width)
            )
            padded[:, :, :resized_width] = image_tensor
            if resized_width < padded_width:
                padded[:, :, resized_width:] = image_tensor[:, :, -1:].expand(
                    -1, -1, padded_width - resized_width
                )
            padded_tensors.append(padded)

        parameter = next(self.parameters())
        pixel_values = torch.stack(padded_tensors).to(
            device=parameter.device, dtype=parameter.dtype
        )
        widths = torch.tensor(
            resized_widths, device=parameter.device, dtype=torch.long
        )
        return pixel_values, widths

    def forward_images(
        self,
        images,
        image_height=None,
        max_width=None,
        return_dict=None,
    ):
        """Preprocess a list of PIL images and run OCR recognition.

        Images are resized with bicubic interpolation while preserving their
        aspect ratios, normalized to ``[-1, 1]``, and right-padded by repeating
        the last pixel column, matching EasyOCR's ``NormalizePAD`` behavior.

        Parameters
        ----------
        images : list of PIL.Image.Image
            Images to process. Different source dimensions are supported.
        image_height : int, optional
            Target height. Defaults to ``config.image_height``.
        max_width : int, optional
            Maximum resized width. By default, no image is width-capped.
        return_dict : bool, optional
            Whether to return :class:`CrnnModelOutput` instead of a tuple.

        Returns
        -------
        CrnnModelOutput or tuple of torch.FloatTensor
            Raw CTC logits and resized image widths. When ``return_dict=False``,
            the tuple is ``(logits, resized_widths)``.
        """
        pixel_values, resized_widths = self._preprocess_images(
            images, image_height=image_height, max_width=max_width
        )
        return_dict = self.config.return_dict if return_dict is None else return_dict
        output = self.forward(pixel_values, return_dict=True)
        if not return_dict:
            return output.logits, resized_widths
        return CrnnModelOutput(
            logits=output.logits, resized_widths=resized_widths
        )

    def forward(self, pixel_values, return_dict=None):
        """Run OCR recognition.

        Parameters
        ----------
        pixel_values : torch.FloatTensor
            Normalized image tensor with shape ``(batch, channels, height, width)``.
        return_dict : bool, optional
            Whether to return :class:`CrnnModelOutput` instead of a tuple.

        Returns
        -------
        CrnnModelOutput or tuple of torch.FloatTensor
            Raw CTC logits in the requested Transformers output format.
        """
        return_dict = self.config.return_dict if return_dict is None else return_dict
        visual_features = self.FeatureExtraction(pixel_values)
        visual_features = self.AdaptiveAvgPool(
            visual_features.permute(0, 3, 1, 2)
        ).squeeze(3)
        contextual_features = self.SequenceModeling(visual_features)
        logits = self.Prediction(contextual_features.contiguous())
        if not return_dict:
            return (logits,)
        return CrnnModelOutput(logits=logits)


# Add the implementation and an AutoModel entry to standalone exported folders.
CrnnModel.register_for_auto_class("AutoModel")
