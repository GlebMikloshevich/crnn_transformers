"""Configuration for the Transformers-compatible EasyOCR CRNN model."""

from transformers import PretrainedConfig


class CrnnConfig(PretrainedConfig):
    """Configuration for :class:`~easyocr.model.modeling_crnn.CrnnModel`.

    Parameters
    ----------
    feature_extractor : {"resnet", "vgg"}, default="resnet"
        CNN backbone used by the EasyOCR checkpoint. ``"resnet"`` is generation
        1 and ``"vgg"`` is generation 2.
    input_channels : int, default=1
        Number of channels in input images.
    output_channels : int, default=512
        Number of channels emitted by the CNN backbone.
    hidden_size : int, default=512
        Hidden size of both bidirectional LSTM blocks.
    image_height : int, default=64
        Target image height used by :meth:`CrnnModel.forward_images`.
    num_labels : int, optional
        Number of CTC labels, including the blank label.
    blank_token_id : int, default=0
        Index of the CTC blank label.
    characters : list of str, optional
        Labels in model-output order. When supplied, the list must contain
        ``num_labels`` items, including the blank label.
    """

    model_type = "easyocr-crnn"

    def __init__(
        self,
        feature_extractor="resnet",
        input_channels=1,
        output_channels=512,
        hidden_size=512,
        image_height=64,
        num_labels=None,
        blank_token_id=0,
        characters=None,
        **kwargs,
    ):
        serialized_id2label = kwargs.get("id2label")
        if num_labels is None:
            num_labels = len(serialized_id2label) if serialized_id2label else 1

        if feature_extractor not in {"resnet", "vgg"}:
            raise ValueError(
                "feature_extractor must be either 'resnet' or 'vgg', got "
                f"{feature_extractor!r}"
            )
        if min(
            input_channels,
            output_channels,
            hidden_size,
            image_height,
            num_labels,
        ) <= 0:
            raise ValueError("CRNN dimensions and num_labels must be positive")
        if not 0 <= blank_token_id < num_labels:
            raise ValueError("blank_token_id must be a valid label index")
        if characters is not None and len(characters) != num_labels:
            raise ValueError(
                f"characters has {len(characters)} entries, expected {num_labels}"
            )

        self.feature_extractor = feature_extractor
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.hidden_size = hidden_size
        self.image_height = image_height
        self.blank_token_id = blank_token_id
        self.characters = characters
        super().__init__(num_labels=num_labels, **kwargs)


# Make save_pretrained() include this implementation for AutoConfig loading from
# a standalone exported directory (with trust_remote_code=True).
CrnnConfig.register_for_auto_class()
