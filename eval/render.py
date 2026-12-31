"""Model-specific wrapping of the fixed prompt: the model's own chat template around one user turn, MARK -> placeholder."""
from transformers import AutoTokenizer
from prompts import build_text, MARK
from models import MODELS
class Renderer:
    def __init__(self, tag):
        self.hf, self.ph, self.cfg = MODELS[tag]; self.cfg = dict(self.cfg); self.eat_nl = self.cfg.pop('eat_nl', False)
        self.tok = AutoTokenizer.from_pretrained(self.hf, trust_remote_code=True)
        try:
            from transformers import AutoProcessor; p = AutoProcessor.from_pretrained(self.hf, trust_remote_code=True)
            self.tpl = getattr(p, 'chat_template', None) or self.tok.chat_template
        except Exception: self.tpl = self.tok.chat_template
        b = self.tok.bos_token; self.strip_bos = bool(b) and self.tok('x').input_ids[:1] == [self.tok.bos_token_id]
    def __call__(self, item, cond='photo'):
        text, imgs = build_text(item, cond)
        # plain string content: every template keeps it verbatim (no per-part trimming or reordering)
        s = self.tok.apply_chat_template([{'role': 'user', 'content': text}], chat_template=self.tpl, tokenize=False, add_generation_prompt=True)
        if self.strip_bos and s.startswith(self.tok.bos_token): s = s[len(self.tok.bos_token):]   # tokenizer adds it again
        if self.eat_nl: s = s.replace('\n' + MARK + '\n', self.ph)
        return s.replace(MARK, self.ph), imgs
