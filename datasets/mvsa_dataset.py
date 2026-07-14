import csv
import html
import os
import re

import torch
from PIL import Image
from torch.utils.data import Dataset

LABEL_MAP = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
WHITESPACE_RE = re.compile(r"\s+")


def clean_caption(text):
    """
    Raw MVSA captions are unprocessed tweets: URLs and @mentions carry
    no sentiment signal and just eat into CLIP's 77-token budget, so
    they're dropped. Hashtags often do carry signal (#fracking,
    #climatechange), so only the "#" is stripped, keeping the word.
    """
    text = html.unescape(text)
    text = URL_RE.sub("", text)
    text = MENTION_RE.sub("", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


class MVSADataset(Dataset):
    """
    MVSA-Multiple: tweet image + original caption + sentiment label.

    Expects a CSV with header "image,caption,label" (label in
    {negative, neutral, positive}) and an image_dir containing the
    referenced files.
    """

    def __init__(
        self,
        samples,
        image_dir,
        processor,
        max_text_len=77,
    ):
        self.samples = samples
        self.image_dir = image_dir
        self.processor = processor
        self.max_text_len = max_text_len

    @classmethod
    def from_csv(cls, csv_file, image_dir, processor, max_text_len=77):
        samples = []

        with open(csv_file, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader)  # header

            for image_name, caption, label in reader:
                samples.append(
                    (image_name, clean_caption(caption), LABEL_MAP[label])
                )

        return cls(samples, image_dir, processor, max_text_len)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_name, caption, label = self.samples[idx]

        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            text=[caption],
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
        )

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }
