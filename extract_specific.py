"""D1 — экстракция активаций культурно-специфичных концептов на слоях {24,28,32} (для H-spec).

Один forward на текст → mean-pool на трёх слоях (переиспользует extract_band.meanpool_multi).
Маппинг префикс→концепт — ПОЗИЦИОННЫЙ (порядок emotions_specific.json), как в anti_leak_specific.py.
Слой 24 → activations/{model}/{lang}/specific/; полоса → activations/L{28,32}/{model}/{lang}/specific/.
Резюмируемо. Запуск на сервере:  python extract_specific.py
"""
import json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract_acts import MODELS, LANGS, probe
from extract_band import meanpool_multi

LAYERS = [24, 28, 32]
SPEC_FILE = "generated_stories_specific_clean.json"
IDS = [c["id"] for c in json.load(open("data/emotions_specific.json", encoding="utf-8"))]


def specific_texts(lang):
    """{concept_id: [тексты]} — префикс→id по позиции (порядок emotions_specific.json)."""
    stories = json.load(open(SPEC_FILE, encoding="utf-8"))
    seen, order = set(), []
    for k in stories[lang]:
        p = k.split(" | ")[0]
        if p not in seen:
            seen.add(p); order.append(p)
    assert len(order) == len(IDS) == 9, f"{lang}: ждём 9 концептов, получили {len(order)}"
    pref2id = dict(zip(order, IDS))
    out = {i: [] for i in IDS}
    for k, texts in stories[lang].items():
        out[pref2id[k.split(" | ")[0]]].extend(texts)
    return out


def dst(L, mkey, lang, name):
    base = "activations" if L == 24 else f"activations/L{L}"
    return f"{base}/{mkey}/{lang}/specific/{name}.npy"


def run():
    for mkey, repo in MODELS.items():
        print(f"=== {mkey} ===")
        tok = AutoTokenizer.from_pretrained(repo)
        c = probe(tok, repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        for lang in LANGS:
            for name, texts in specific_texts(lang).items():
                dsts = {L: dst(L, mkey, lang, name) for L in LAYERS}
                if all(os.path.exists(d) for d in dsts.values()):
                    continue
                acc = {L: [] for L in LAYERS}
                for t in texts:
                    mp = meanpool_multi(model, tok, c, t, LAYERS)
                    for L in LAYERS:
                        acc[L].append(mp[L])
                for L in LAYERS:
                    os.makedirs(os.path.dirname(dsts[L]), exist_ok=True)
                    np.save(dsts[L], np.stack(acc[L]).astype(np.float32))
                print(f"  {lang}/specific/{name:<14} n={len(texts)}")
        del model
        torch.cuda.empty_cache()
    print("\nспец-активации → activations[/L28,/L32]/{model}/{lang}/specific/")


if __name__ == "__main__":
    run()
