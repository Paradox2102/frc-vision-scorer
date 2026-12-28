"""Optional local vision-language generation for the native bumper reader.

The caller supplies a packed BGR tensor, per-image shapes, prompts and model.
Return generated tokens and probabilities without interpreting the team's
identity, alliance or the contents of the generation.
"""
from __future__ import annotations


class VisionLanguageModel:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = name
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.float16, device_map="auto"
        )
        try:
            self.processor = AutoProcessor.from_pretrained(
                name, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"

    def generate(self, frame, options):
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        messages = []
        offset = 0
        for size, prompt in zip(options["shapes"], options["prompts"], strict=True):
            width, height = size
            pixels = frame[offset:offset + height, :width, ::-1]
            offset += height
            messages.append([{"role": "user", "content": [
                {"type": "image", "image": Image.fromarray(pixels)},
                {"type": "text", "text": prompt},
            ]}])
        text = [self.processor.apply_chat_template(
            item, tokenize=False, add_generation_prompt=True
        ) for item in messages]
        images, videos = process_vision_info(messages)
        inputs = self.processor(
            text=text, images=images, videos=videos, padding=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=options["max_new_tokens"],
                return_dict_in_generate=True, output_scores=options["scores"]
            )
        generated = output.sequences[:, inputs.input_ids.shape[1]:]
        texts = self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        results = [{"text": value.strip(), "tokens": [], "probs": []} for value in texts]
        if options["scores"] and output.scores:
            tokenizer = self.processor.tokenizer
            for i, row in enumerate(results):
                for token, logits in zip(generated[i].tolist(), output.scores):
                    if token in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                        break
                    row["tokens"].append(tokenizer.decode([token]))
                    row["probs"].append(torch.softmax(logits[i].float(), dim=-1)[token].item())
        return {"generations": results}
