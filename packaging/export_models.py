"""Export the upstream ML team's models for bundled CPU inference."""
from pathlib import Path
import shutil

import torch
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ("wikineural_ner", "Babelscape/wikineural-multilingual-ner",
     "bed6ee7a45d2827b6c90a4fd7983f0241ae0a5c1", AutoModelForTokenClassification),
    ("rubert_tiny2_emotion", "seara/rubert-tiny2-russian-emotion-detection-cedr",
     "927ce911c4343c6113859325ab76c6c3c473ff0f", AutoModelForSequenceClassification),
)


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def main():
    torch.set_num_threads(2)
    for name, repo, revision, loader in SOURCES:
        source = ROOT / ".model-export" / (name + "_mit" if name == "rubert_tiny2_emotion" else name)
        if not (source / "source-revision.txt").exists():
            snapshot_download(repo, revision=revision, local_dir=source,
                              allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
            (source / "source-revision.txt").write_text(revision, encoding="utf-8")
        target = ROOT / "models" / name
        (target / "onnx").mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        tokenizer.save_pretrained(target)
        shutil.copyfile(source / "config.json", target / "config.json")
        model = loader.from_pretrained(source, local_files_only=True, attn_implementation="eager").eval()
        inputs = tokenizer("Анна Петрова приехала в Москву.", return_tensors="pt")
        names = ["input_ids", "attention_mask", "token_type_ids"]
        args = tuple(inputs[name] for name in names)
        dynamic = {name: {0: "batch", 1: "sequence"} for name in names}
        dynamic["logits"] = {0: "batch", 1: "sequence"} if name == "wikineural_ner" else {0: "batch"}
        full = source / "model.onnx"
        torch.onnx.export(Logits(model), args, full, input_names=names, output_names=["logits"],
                          dynamic_axes=dynamic, opset_version=17, dynamo=False)
        quantize_dynamic(str(full), str(target / "onnx" / "model_quantized.onnx"),
                         weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                         per_channel=True, reduce_range=True)
        (target / "source.txt").write_text(repo + "\n" + revision + "\n", encoding="utf-8")
        print(f"Exported {name}", flush=True)


if __name__ == "__main__":
    main()
