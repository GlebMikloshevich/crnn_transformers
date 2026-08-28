#!/usr/bin/env python3
"""Convert an EasyOCR CRNN checkpoint to a Transformers model directory."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import torch

from easyocr.model.configuration_crnn import CrnnConfig
from easyocr.model.modeling_crnn import CrnnModel


def _load_checkpoint(checkpoint_path):
    """Load a tensor-only checkpoint.

    Parameters
    ----------
    checkpoint_path : str or pathlib.Path
        Path to an EasyOCR checkpoint.

    Returns
    -------
    dict
        Unwrapped string-to-tensor state dictionary.

    Raises
    ------
    ValueError
        If the checkpoint does not contain a valid state dictionary.

    Notes
    -----
    Modern PyTorch versions use ``weights_only=True`` to prevent arbitrary
    pickle execution.
    """
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except TypeError:  # torch < 2.0 does not have weights_only.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(checkpoint, Mapping):
        for wrapper_key in ("state_dict", "model_state_dict"):
            wrapped = checkpoint.get(wrapper_key)
            if isinstance(wrapped, Mapping):
                checkpoint = wrapped
                break
    if not isinstance(checkpoint, Mapping) or not checkpoint:
        raise ValueError(
            "Checkpoint must be a non-empty state dict, or contain one under "
            "'state_dict' or 'model_state_dict'"
        )
    if not all(
        isinstance(key, str) and torch.is_tensor(value)
        for key, value in checkpoint.items()
    ):
        raise ValueError(
            "Checkpoint state dict must contain only string-to-tensor entries"
        )
    return dict(checkpoint)


def _remove_data_parallel_prefix(state_dict):
    """Remove EasyOCR's optional DataParallel key prefix.

    Parameters
    ----------
    state_dict : dict
        Checkpoint state dictionary.

    Returns
    -------
    dict
        State dictionary whose keys do not start with ``module.``.

    Raises
    ------
    ValueError
        If only some checkpoint keys have the DataParallel prefix.
    """
    has_prefix = [key.startswith("module.") for key in state_dict]
    if any(has_prefix) and not all(has_prefix):
        raise ValueError("Checkpoint mixes keys with and without a 'module.' prefix")
    if all(has_prefix):
        return {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict


def _infer_model_parameters(state_dict):
    """Infer a CRNN configuration from parameter shapes and names.

    Parameters
    ----------
    state_dict : dict
        Unprefixed EasyOCR state dictionary.

    Returns
    -------
    dict
        Keyword arguments for :class:`CrnnConfig`.

    Raises
    ------
    ValueError
        If the state dictionary is not a supported EasyOCR CRNN architecture.
    """
    prediction_key = "Prediction.weight"
    lstm_key = "SequenceModeling.0.rnn.weight_ih_l0"
    if prediction_key not in state_dict or lstm_key not in state_dict:
        raise ValueError("Checkpoint does not look like an EasyOCR CRNN state dict")

    if "FeatureExtraction.ConvNet.conv0_1.weight" in state_dict:
        feature_extractor = "resnet"
        input_key = "FeatureExtraction.ConvNet.conv0_1.weight"
    elif "FeatureExtraction.ConvNet.0.weight" in state_dict:
        feature_extractor = "vgg"
        input_key = "FeatureExtraction.ConvNet.0.weight"
    else:
        raise ValueError(
            "Could not identify the EasyOCR ResNet or VGG feature extractor"
        )

    prediction_weight = state_dict[prediction_key]
    lstm_weight = state_dict[lstm_key]
    input_weight = state_dict[input_key]
    if (
        prediction_weight.ndim != 2
        or lstm_weight.ndim != 2
        or input_weight.ndim != 4
    ):
        raise ValueError("Checkpoint contains malformed CRNN parameter shapes")

    return {
        "feature_extractor": feature_extractor,
        "input_channels": input_weight.shape[1],
        "output_channels": lstm_weight.shape[1],
        "hidden_size": prediction_weight.shape[1],
        "num_labels": prediction_weight.shape[0],
    }


def _load_characters(character_file, num_labels, blank_token):
    """Load and validate optional CTC labels.

    Parameters
    ----------
    character_file : str or pathlib.Path or None
        Text or JSON file containing labels in model-output order.
    num_labels : int
        Label count inferred from the prediction layer.
    blank_token : str
        Label to prepend when the file omits the CTC blank.

    Returns
    -------
    list of str or None
        Complete label list, including the blank, or ``None`` when no file was
        supplied.

    Raises
    ------
    ValueError
        If JSON contents are malformed or the label count does not match.
    """
    if character_file is None:
        return None

    path = Path(character_file)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        characters = json.loads(text)
        if not isinstance(characters, list) or not all(
            isinstance(item, str) for item in characters
        ):
            raise ValueError("Character JSON must be an array of strings")
    else:
        lines = text.splitlines()
        if len(lines) in {num_labels, num_labels - 1}:
            characters = lines
        else:
            characters = list("".join(lines))

    if len(characters) == num_labels - 1:
        characters.insert(0, blank_token)
    if len(characters) != num_labels:
        raise ValueError(
            f"Character file produced {len(characters)} labels, but the checkpoint "
            f"expects {num_labels} (including the CTC blank)"
        )
    return characters


def convert_checkpoint(
    checkpoint_path,
    output_directory,
    character_file=None,
    blank_token="[blank]",
    image_height=64,
    safe_serialization=True,
):
    """Convert an EasyOCR CRNN checkpoint to a Transformers directory.

    Parameters
    ----------
    checkpoint_path : str or pathlib.Path
        Path to the EasyOCR ``.pth`` state-dict checkpoint.
    output_directory : str or pathlib.Path
        Directory in which to write the configuration, weights, and model code.
    character_file : str or pathlib.Path, optional
        UTF-8 text or JSON vocabulary in model-output order.
    blank_token : str, default="[blank]"
        Label prepended when ``character_file`` omits the CTC blank.
    image_height : int, default=64
        Target height stored for PIL-image preprocessing.
    safe_serialization : bool, default=True
        Write ``model.safetensors`` when true, otherwise ``pytorch_model.bin``.

    Returns
    -------
    CrnnConfig
        Configuration inferred from checkpoint parameter shapes.

    Raises
    ------
    ValueError
        If the checkpoint architecture or vocabulary cannot be inferred.
    RuntimeError
        If the checkpoint does not strictly match the inferred architecture.
    """
    state_dict = _remove_data_parallel_prefix(_load_checkpoint(checkpoint_path))
    parameters = _infer_model_parameters(state_dict)
    characters = _load_characters(
        character_file, parameters["num_labels"], blank_token
    )
    config = CrnnConfig(
        **parameters,
        characters=characters,
        blank_token_id=0,
        image_height=image_height,
    )
    model = CrnnModel(config)
    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint load failed: {incompatible}")
    model.eval()
    model.save_pretrained(
        output_directory, safe_serialization=safe_serialization
    )
    return config


def _parse_args():
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Validated command-line values.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="EasyOCR .pth checkpoint")
    parser.add_argument(
        "output_directory", type=Path, help="Destination for config and weights"
    )
    parser.add_argument(
        "--character-file",
        type=Path,
        help="Optional UTF-8 text or JSON vocabulary in EasyOCR label order",
    )
    parser.add_argument(
        "--blank-token",
        default="[blank]",
        help="Label prepended when the character file omits the CTC blank",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=64,
        help="Target image height stored in the exported model config",
    )
    parser.add_argument(
        "--use-pytorch-bin",
        action="store_true",
        help="Write pytorch_model.bin instead of the default model.safetensors",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Allow generated files in a non-empty output directory to be overwritten"
        ),
    )
    return parser.parse_args()


def main():
    """Run checkpoint conversion from the command line."""
    args = _parse_args()
    if args.output_directory.exists() and any(args.output_directory.iterdir()):
        if not args.force:
            raise SystemExit(
                f"Output directory is not empty: {args.output_directory}. "
                "Use --force to overwrite."
            )
    args.output_directory.mkdir(parents=True, exist_ok=True)
    config = convert_checkpoint(
        args.checkpoint,
        args.output_directory,
        character_file=args.character_file,
        blank_token=args.blank_token,
        image_height=args.image_height,
        safe_serialization=not args.use_pytorch_bin,
    )
    print(
        f"Saved {config.feature_extractor} CRNN ({config.num_labels} labels) "
        f"to {args.output_directory}"
    )


if __name__ == "__main__":
    main()
