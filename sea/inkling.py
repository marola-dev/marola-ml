"""The pinned 4-bit Inkling checkpoint used for training and inference."""

BASE = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit"
REVISION = "22035f8bf3fd71a588d78591f8b3ec45c0994524"


def load(max_seq_length: int):
    from unsloth import FastModel

    return FastModel.from_pretrained(
        model_name=BASE,
        revision=REVISION,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        full_finetuning=False,
    )
