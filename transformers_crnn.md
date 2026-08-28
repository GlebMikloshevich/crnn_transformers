# Transformers-compatible CRNN

EasyOCR's generation 1 (ResNet-BiLSTM-CTC) and generation 2
(VGG-BiLSTM-CTC) recognizers can be converted to a standard Transformers model
directory. Install the optional dependency first:

```bash
pip install -e ".[transformers]"
```

Convert an existing EasyOCR state-dict checkpoint:

```bash
python -m easyocr.scripts.convert_easyocr_to_transformers \
  ~/.EasyOCR/model/english_g2.pth ./english-g2-transformers
```

The converter infers the backbone, channel sizes, LSTM size, and label count.
It removes the `module.` prefix used by EasyOCR's DataParallel checkpoints and
then performs a strict state-dict load. By default it writes `config.json`,
`model.safetensors`, and the small Python source files needed by AutoModel.

Vocabulary is not stored in EasyOCR `.pth` files. To keep it with the exported
model, provide the complete vocabulary in output-label order, without the CTC
blank, as either a text file or a JSON string array:

```bash
python -m easyocr.scripts.convert_easyocr_to_transformers \
  model.pth ./transformers-model --character-file characters.txt
```

Load the model through EasyOCR's installed class:

```python
import torch
from easyocr.model.modeling_crnn import CrnnModel

model = CrnnModel.from_pretrained("./transformers-model").eval()
pixel_values = torch.randn(1, 1, 64, 100)  # normalized exactly as in EasyOCR
logits = model(pixel_values).logits
label_ids = logits.argmax(dim=-1)
```

Different-sized PIL images can be preprocessed and batched directly. The method
uses EasyOCR's aspect-ratio resize, `[-1, 1]` normalization, and replicated-edge
right padding:

```python
from PIL import Image

images = [Image.open("short.png"), Image.open("long.png")]
output = model.forward_images(images, max_width=512)
logits = output.logits
resized_widths = output.resized_widths
```

`resized_widths` records the content width of each image before batch padding.

The exported directory also supports the generic API. Because this is a custom
architecture, Transformers requires the explicit remote-code opt-in:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "./transformers-model", trust_remote_code=True
)
```

The model returns raw CTC logits. Decoding still requires collapsing repeated
labels, removing `config.blank_token_id`, and mapping IDs through
`config.characters` (or the same EasyOCR converter/vocabulary used originally).
