"""Доизвлечение активаций историй/стимулов на слоях полосы {28,32} — для корректного профиля эксп.6.

Зачем: эмоц. векторы были построены только на слое 24 (L5). Чтобы профиль Δ по полосе {24,28,32}
был чистым (а не кросс-слойной проекцией), нужны свои векторы на 28/32 → нужны активации на 28/32.

Один forward на текст → mean-pool сразу на обоих слоях (та же логика, что extract_acts.vec, но мульти-слой).
Слой 24 НЕ трогаем (он в activations/{model}/...). Пишем activations/L{L}/{model}/{lang}/{cls}/{name}.npy.
Резюмируемо (готовые .npy пропускаются).

Запуск на сервере:  python extract_band.py
"""
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract_acts import MODELS, LANGS, CLASSES, LOADERS, probe, TOKEN_OFFSET

BAND = [28, 32]


@torch.no_grad()
def meanpool_multi(model, tok, c, text, layers):
    prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                     tokenize=False, add_generation_prompt=False, enable_thinking=False)
    inp = tok(prompt, return_tensors="pt").to(model.device)
    hs = model(**inp, output_hidden_states=True).hidden_states
    n = inp.input_ids.shape[1]
    start, end = c["prefix_len"] + TOKEN_OFFSET, n - c["suffix_len"]
    if end - start < 1:
        start, end = c["prefix_len"], max(c["prefix_len"] + 1, n - c["suffix_len"])
    return {L: hs[L][0, start:end, :].mean(0).float().cpu().numpy() for L in layers}


def run():
    for mkey, repo in MODELS.items():
        print(f"=== {mkey} ===")
        tok = AutoTokenizer.from_pretrained(repo)
        c = probe(tok, repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        for lang in LANGS:
            for cls in CLASSES:
                for name, texts in LOADERS[cls](lang).items():
                    dsts = {L: f"activations/L{L}/{mkey}/{lang}/{cls}/{name}.npy" for L in BAND}
                    if all(os.path.exists(d) for d in dsts.values()):
                        continue
                    acc = {L: [] for L in BAND}
                    for t in texts:
                        mp = meanpool_multi(model, tok, c, t, BAND)
                        for L in BAND:
                            acc[L].append(mp[L])
                    for L in BAND:
                        os.makedirs(os.path.dirname(dsts[L]), exist_ok=True)
                        np.save(dsts[L], np.stack(acc[L]).astype(np.float32))
                    print(f"  {lang}/{cls}/{name}")
        del model
        torch.cuda.empty_cache()
    print("\nполоса извлечена → activations/L28/, activations/L32/")


if __name__ == "__main__":
    run()
