"""Two more trained detectors, used the same way as the BERT engine (pieces, reasons, unsure verdict).

desklib  desklib/ai-text-detector-v1.01 (MIT): DeBERTa-v3-large fine-tuned on the RAID benchmark data. About 1.7 GB.
e5       MayZhou/e5-small-lora-ai-generated-detector (MIT): a small e5 model fine-tuned on RAID. About 130 MB.

Both are other people's trained weights, loaded from fixed revisions. Only weight files are read; no code from the model
repositories is run.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Type

from .bert import BertEngine


class E5Engine(BertEngine):
    engine_id = "e5"
    default_model = "MayZhou/e5-small-lora-ai-generated-detector"
    revision = "483fc4969592dc20e00e5130e7187b5dd25dbcc7"
    trust_note = ("WARNING: do not use this model to judge anyone. In a local test it wrongly flagged 92 of 150 essays by learners of "
                  "English, and 41% of all human texts. It is kept for comparison only.")


class DesklibEngine(BertEngine):
    engine_id = "desklib"
    default_model = "desklib/ai-text-detector-v1.01"
    revision = "5fdea974cd4287c61674951ec78803aa274e2fb7"
    max_tokens = 768
    ai_line = 0.92          # measured locally: about 1% of 370 human texts scored higher
    trust_note = ("This classifier (DeBERTa-v3-large) was trained by Desklib on the RAID benchmark data. It is reported as leaning "
                  "AI-style only from 92%. That line still flagged some human writing in a local test, and it misses AI text too.")

    def _build(self, name: str, revision: Optional[str]):
        # The repository has plain weights for: a DeBERTa encoder, mean pooling, and one linear output.
        import os

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel

        class Net(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.model = AutoModel.from_config(config)
                self.classifier = torch.nn.Linear(config.hidden_size, 1)

            def forward(self, input_ids, attention_mask=None, **_):
                hidden = self.model(input_ids, attention_mask=attention_mask)[0]
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                return self.classifier(pooled)

        weights = os.path.join(name, "model.safetensors") if os.path.isdir(name) else hf_hub_download(name, "model.safetensors", revision=revision)
        net = Net(AutoConfig.from_pretrained(name, revision=revision))
        net.load_state_dict(load_file(weights))
        return net.float()

    def _probabilities(self, model, enc) -> List[float]:
        import torch
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return [float(p) for p in torch.sigmoid(logits).view(-1)]


MODEL_ENGINES: Dict[str, Type[BertEngine]] = {"bert": BertEngine, "desklib": DesklibEngine, "e5": E5Engine}
