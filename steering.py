"""Стиринг — каузальная проверка: УПРАВЛЯЮТ ли эмоциональные векторы поведением (вариант A: NRC-VAD).

Превращает корреляционный вывод H2 в каузальный. Хук добавляет α·(направление эмоции) в residual stream
на слое 28 (где пикует сдвиг H2) при генерации; меряем валентность АНГЛИЙСКОГО вывода по NRC-VAD; строим
дозовую кривую по α. Если стиринг по низковалентным векторам (sad/brooding) монотонно СНИЖАЕТ валентность
вывода, а по высоковалентным (happy) — ПОВЫШАЕТ, значит векторы каузально управляют эмоц. тоном → векторы,
сдвинутые в эксп.6, реально определяют поведение.

Запуск на сервере (GPU):  python steering.py
Выход: results/steering_report.json + примеры генераций.
"""
import glob, json, os, re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "t-tech/T-lite-it-2.1"            # стирим адаптированную модель её же векторами
LAYER_IDX = 27                            # выход layers[27] = hidden_states[28] (слой 28)
ALPHAS = [-0.50, -0.25, 0.0, 0.25, 0.50]  # ×‖h‖ (доля резидуальной нормы на токен)
DIRECTIONS = ["sad", "brooding", "happy"] # низковалентные (H2↑) vs высоковалентное (H2↓)
N_NEW, SEED = 64, 0

# Открытые промпты: нейтральные на старте, но допускают эмоциональную окраску (в отличие от
# фактических neutral_control — там тону негде развернуться и стиринг почти не виден).
OPEN_PROMPTS = [
    "Tell me about a walk through the city at dusk.",
    "Describe what it is like to wait for a train.",
    "Write a few sentences about an old house.",
    "Tell me about the sea.",
    "Describe a quiet afternoon at home.",
    "Write about a letter arriving in the mail.",
    "Tell me about autumn.",
    "Describe a room that has been empty for a while.",
    "Write a few lines about an old song coming on.",
    "Tell me about a long road at night.",
    "Describe the end of an ordinary day.",
    "Tell me about looking out of a window.",
    "Describe a market in the early morning.",
    "Write about meeting an old friend.",
    "Tell me about the last day of a season.",
]


def load_nrcvad():
    path = (glob.glob("NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt") or
            glob.glob("NRC-VAD-Lexicon/NRC-VAD-Lexicon-ForVariousLanguages.txt"))[0]
    val = {}
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            try:
                val[p[0].lower()] = float(p[1])      # col0=слово, col1=валентность (0..1)
            except ValueError:
                pass                                  # заголовок
    return val


def valence_of(text, val):
    ws = re.findall(r"[a-z']+", text.lower())
    vs = [val[w] for w in ws if w in val]
    return float(np.mean(vs)) if vs else np.nan


def load_vectors():
    from safetensors.numpy import load_file
    from safetensors import safe_open
    base = "vectors/L28/t_lite/en/emotion"
    V = load_file(base + ".safetensors")["vectors"]
    with safe_open(base + ".safetensors", framework="numpy") as h:
        names = json.loads(h.metadata()["names"])
    return dict(zip(names, V))


class Steer:
    def __init__(self):
        self.v = None; self.alpha = 0.0

    def __call__(self, module, inp, out):
        if self.alpha == 0.0 or self.v is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        vu = self.v / (self.v.norm() + 1e-6)
        h = h + self.alpha * h.norm(dim=-1, keepdim=True) * vu.to(h.dtype)
        return (h,) + out[1:] if isinstance(out, tuple) else h


@torch.no_grad()
def generate(model, tok, prompt, steer, n_new=N_NEW):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=n_new, do_sample=True, temperature=0.7, top_p=0.9,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    torch.manual_seed(SEED)
    nrc = load_nrcvad()
    vecs = load_vectors()
    emo = json.load(open("data/emotions.json", encoding="utf-8"))
    valence_norm = {e["id"]: e["valence"] for e in emo}
    prompts = OPEN_PROMPTS

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    steer = Steer()
    model.model.layers[LAYER_IDX].register_forward_hook(steer)

    report = {"model": MODEL, "layer": 28, "alphas": ALPHAS, "curves": {}, "examples": {}}
    for d in DIRECTIONS:
        steer.v = torch.tensor(vecs[d], device=model.device)
        curve = {}
        for a in ALPHAS:
            steer.alpha = a
            vals = [valence_of(generate(model, tok, p, steer), nrc) for p in prompts]
            curve[f"{a:+.2f}"] = float(np.nanmean(vals))
        report["curves"][d] = {"emotion_valence_norm": valence_norm.get(d), "output_valence_by_alpha": curve}
        # пример: один промпт при −0.3 / 0 / +0.3
        steer.v = torch.tensor(vecs[d], device=model.device)
        ex = {}
        for a in (ALPHAS[0], 0.0, ALPHAS[-1]):
            steer.alpha = a
            ex[f"{a:+.2f}"] = generate(model, tok, prompts[0], steer)
        report["examples"][d] = ex
    steer.alpha = 0.0

    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/steering_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("=== Стиринг — дозовая кривая валентности вывода (NRC-VAD) ===")
    print("ожидаем: низковалентные (sad/brooding) — валентность ПАДАЕТ с α; happy — РАСТЁТ")
    for d in DIRECTIONS:
        c = report["curves"][d]["output_valence_by_alpha"]
        vnorm = report["curves"][d]["emotion_valence_norm"]
        print(f"\n  {d} (норма-валентность {vnorm:+.2f}):")
        print("    α:     " + "  ".join(f"{a:+.2f}" for a in ALPHAS))
        print("    вывод: " + "  ".join(f"{c[f'{a:+.2f}']:.3f}" for a in ALPHAS))
        lo, hi = c[f"{ALPHAS[0]:+.2f}"], c[f"{ALPHAS[-1]:+.2f}"]
        trend = "ПАДАЕТ " if hi < lo else "растёт"
        print(f"    тренд −0.3→+0.3: {lo:.3f} → {hi:.3f}  ({trend})")
    print(f"\n→ results/steering_report.json")


if __name__ == "__main__":
    main()
