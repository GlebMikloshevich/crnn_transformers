import pytest
from PIL import Image


torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from easyocr.model.configuration_crnn import CrnnConfig
from easyocr.model.modeling_crnn import CrnnModel
from easyocr.scripts.convert_easyocr_to_transformers import convert_checkpoint


@pytest.mark.parametrize(
    ("extractor", "output_channels", "hidden_size", "legacy_module"),
    [
        ("resnet", 64, 16, "easyocr.model.model"),
        ("vgg", 64, 16, "easyocr.model.vgg_model"),
    ],
)
def test_transformers_model_matches_legacy_model(
    extractor, output_channels, hidden_size, legacy_module
):
    module = __import__(legacy_module, fromlist=["Model"])
    legacy = module.Model(1, output_channels, hidden_size, 11).eval()
    config = CrnnConfig(
        feature_extractor=extractor,
        input_channels=1,
        output_channels=output_channels,
        hidden_size=hidden_size,
        num_labels=11,
    )
    model = CrnnModel(config).eval()

    incompatible = model.load_state_dict(legacy.state_dict(), strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    pixel_values = torch.randn(2, 1, 64, 96)
    with torch.no_grad():
        expected = legacy(pixel_values, None)
        actual = model(pixel_values).logits
    torch.testing.assert_close(actual, expected)


def test_save_pretrained_round_trip(tmp_path):
    config = CrnnConfig(
        feature_extractor="vgg",
        input_channels=1,
        output_channels=64,
        hidden_size=16,
        num_labels=5,
        characters=["[blank]", "a", "b", "c", "d"],
    )
    original = CrnnModel(config).eval()
    original.save_pretrained(tmp_path, safe_serialization=False)
    loaded = CrnnModel.from_pretrained(tmp_path).eval()

    pixel_values = torch.randn(1, 1, 64, 80)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(pixel_values).logits, original(pixel_values).logits
        )


def test_converter_infers_vgg_checkpoint_and_removes_module_prefix(tmp_path):
    module = __import__("easyocr.model.vgg_model", fromlist=["Model"])
    legacy = module.Model(1, 64, 16, 7).eval()
    checkpoint = {
        "state_dict": {
            f"module.{key}": value for key, value in legacy.state_dict().items()
        }
    }
    checkpoint_path = tmp_path / "legacy.pth"
    output_path = tmp_path / "exported"
    torch.save(checkpoint, checkpoint_path)

    config = convert_checkpoint(
        checkpoint_path, output_path, safe_serialization=False
    )
    converted = CrnnModel.from_pretrained(output_path).eval()
    assert config.feature_extractor == "vgg"
    assert config.output_channels == 64
    assert config.hidden_size == 16
    assert config.num_labels == 7
    assert (output_path / "configuration_crnn.py").is_file()
    assert (output_path / "modeling_crnn.py").is_file()

    pixel_values = torch.randn(1, 1, 64, 80)
    with torch.no_grad():
        torch.testing.assert_close(
            converted(pixel_values).logits, legacy(pixel_values, None)
        )


def test_forward_images_matches_easyocr_preprocessing():
    from easyocr.recognition import AlignCollate

    config = CrnnConfig(
        feature_extractor="vgg",
        input_channels=1,
        output_channels=64,
        hidden_size=16,
        num_labels=7,
        image_height=64,
    )
    model = CrnnModel(config).eval()
    images = [
        Image.new("RGB", (20, 10), color=(20, 40, 60)),
        Image.new("L", (10, 20), color=180),
    ]
    expected_batch = AlignCollate(imgH=64, imgW=128)(
        [image.convert("L") for image in images]
    )

    with torch.no_grad():
        expected_logits = model(expected_batch).logits
        output = model.forward_images(images)

    assert output.resized_widths.tolist() == [128, 32]
    assert output.logits.shape[0] == 2
    torch.testing.assert_close(output.logits, expected_logits)

    tuple_logits, tuple_widths = model.forward_images(images, return_dict=False)
    assert tuple_widths.tolist() == [128, 32]
    torch.testing.assert_close(tuple_logits, output.logits)
