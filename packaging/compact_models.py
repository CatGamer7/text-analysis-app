"""Generate compact weight-only candidates and report agreement with the previous ONNX models."""
import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "wikineural_ner": ROOT / ".model-export/wikineural_ner/model.onnx",
    "rubert_tiny2_emotion": ROOT / ".model-export/rubert_tiny2_emotion_mit/model.onnx",
}
SAMPLES = [
    "Анна Петрова приехала в Москву и очень рада посетить МГУ.",
    "Иван Иванов сообщил, что проект в Санкт-Петербурге завершился успешно.",
    "Мария Соколова расстроилась из-за отмены конференции в Томске.",
    "Сергей Волков представил результаты исследования в Новосибирске.",
    "Сотрудники Microsoft очень довольны новой системой.",
    "Barack Obama visited London and met the Prime Minister of the United Kingdom.",
    "Президент Франции Эмманюэль Макрон встретился с канцлером Германии.",
    "Google opened an office in Berlin. Alice Smith will lead the team.",
    "Пётр Иванов работает в Яндексе, а Ольга переехала в Екатеринбург.",
    "Василий Путин выступил в Государственной Думе.",
    "Мария Кюри родилась в Варшаве.",
    "Вчера на улице было холодно, но сегодня солнечно.",
    "Я счастлив и рад, что успешно сдал экзамен.",
    "Мне грустно и страшно, я очень переживаю.",
    "Какой неожиданный сюрприз! Я не могу в это поверить.",
    "Меня сильно разозлила отмена рейса.",
    "Сегодня состоится встреча в офисе.",
    "I am extremely happy to meet you.",
    "United Nations Secretary-General António Guterres arrived in New York.",
    "Paris is the capital of France. Emmanuel Macron lives there.",
]


def build(model_path, destination, bits, operators, block_size=32):
    model = onnx.load(model_path)
    if "Gather" in operators:
        model = onnx.version_converter.convert_version(model, 21)
    quantizer = MatMulNBitsQuantizer(
        model, bits=bits, block_size=block_size, is_symmetric=True, accuracy_level=1,
        op_types_to_quantize=operators,
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(destination), use_external_data_format=False)


def evaluate(path, tokenizer, samples):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    outputs = []
    for text in samples:
        encoded = tokenizer.encode(text)
        values = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask,
                  "token_type_ids": encoded.type_ids}
        feeds = {item.name: np.array([values[item.name]], dtype=np.int64) for item in session.get_inputs()}
        outputs.append(session.run(None, feeds)[0][0])
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(SOURCES), required=True)
    parser.add_argument("--bits", type=int, choices=[4, 8], default=4)
    parser.add_argument("--block-size", type=int, choices=[16, 32, 64], default=32)
    parser.add_argument("--gather-only", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="Evaluate a previously generated candidate.")
    args = parser.parse_args()
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    name = args.model
    baseline = ROOT / "models" / name / "onnx/model_quantized.onnx"
    tokenizer = Tokenizer.from_file(str(baseline.parent.parent / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    sample_path = ROOT.parent.parent / "backend-defense/demo.csv"
    samples = list(SAMPLES)
    if sample_path.exists():
        with sample_path.open(encoding="utf-8-sig", newline="") as stream:
            samples.extend(row["text"] for row in csv.DictReader(stream))
    sample_path = ROOT.parent.parent / "text-analysis-test-10000.csv"
    if sample_path.exists():
        with sample_path.open(encoding="utf-8-sig", newline="") as stream:
            samples.extend(row["text"] for index, row in enumerate(csv.DictReader(stream)) if index % 125 == 0)
    suffix = f"-b{args.block_size}" if args.block_size != 32 else ""
    out = ROOT / ".model-export" / f"{name}-{args.bits}bit{suffix}{'-gather' if args.gather_only else ''}.onnx"
    if not args.reuse:
        build(baseline if args.gather_only else SOURCES[name], out, args.bits,
              ("Gather",) if args.gather_only else ("MatMul", "Gather"), args.block_size)
    previous = evaluate(baseline, tokenizer, samples)
    compact = evaluate(out, tokenizer, samples)
    original = evaluate(SOURCES[name], tokenizer, samples)
    matching = total = source_matching = previous_source_matching = 0
    true_positive = false_positive = false_negative = 0
    for text, old, new, source in zip(samples, previous, compact, original):
        labels_old, labels_new = old.argmax(axis=-1), new.argmax(axis=-1)
        labels_source = source.argmax(axis=-1)
        matching += np.count_nonzero(labels_old == labels_new)
        source_matching += np.count_nonzero(labels_source == labels_new)
        previous_source_matching += np.count_nonzero(labels_source == labels_old)
        total += np.size(labels_old)
        if name == "wikineural_ner":
            true_positive += np.count_nonzero((labels_new == labels_source) & (labels_source != 0))
            false_positive += np.count_nonzero((labels_new != labels_source) & (labels_new != 0))
            false_negative += np.count_nonzero((labels_new != labels_source) & (labels_source != 0))
        if not np.all(labels_old == labels_new):
            print("Changed:", ascii(text), labels_old.tolist(), labels_new.tolist())
    print(f"{name}: {baseline.stat().st_size:,} -> {out.stat().st_size:,} bytes")
    print(f"Argmax agreement: {matching}/{total} ({matching/total:.1%})")
    print(f"Source agreement: compact {source_matching/total:.1%}, previous {previous_source_matching/total:.1%}")
    if name == "wikineural_ner" and true_positive:
        print(f"Non-O token agreement F1 vs original: {2*true_positive/(2*true_positive+false_positive+false_negative):.1%}")
    print(out)


if __name__ == "__main__":
    main()
