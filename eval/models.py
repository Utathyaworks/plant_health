# tag: (HF id, image placeholder the model's vLLM processor expands, extra settings)
# eat_nl: the processor adds its own blank lines around the image (Gemma 3), so the prompt's newlines next to the placeholder are dropped
MODELS = {
 'qwen3vl-2b':  ('Qwen/Qwen3-VL-2B-Instruct',            '<|vision_start|><|image_pad|><|vision_end|>', dict(max_model_len=32768)),
 'qwen25vl-3b': ('Qwen/Qwen2.5-VL-3B-Instruct',          '<|vision_start|><|image_pad|><|vision_end|>', dict(max_model_len=32768)),
 'internvl3-1b':('OpenGVLab/InternVL3-1B',               '<image>', dict(max_model_len=12288, mm_processor_kwargs={'max_dynamic_patch': 6})),
 'medgemma-4b': ('google/medgemma-4b-it',                '<start_of_image>', dict(max_model_len=32768, eat_nl=True)),
 'smolvlm2-2b': ('HuggingFaceTB/SmolVLM2-2.2B-Instruct', '<image>', dict(max_model_len=8192)),
}

# trained checkpoints: TAG base@NAME -> ckpt/NAME/merged with the base model's placeholder and settings
import os as _os
class _Models(dict):
    def __missing__(self, k):
        if '@' in k:
            b, n = k.split('@', 1); hf, ph, cfg = dict.__getitem__(self, b)
            return (_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'ckpt', n, 'merged'), ph, cfg)
        raise KeyError(k)
MODELS = _Models(MODELS)
