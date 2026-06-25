"""Трансплантация/абляция направления адаптации — ПОЛНАЯ каузальная проверка H2.

Стиринг (steering.py) доказал, что эмоц. векторы каузальны ВООБЩЕ. Здесь проверяем КОНКРЕТНОЕ:
управляет ли поведением именно тот сдвиг, что сделал файнтюн. Направление адаптации в residual space:

  d = [mean(Tlite,провок.) − mean(Qwen,провок.)] − [mean(Tlite,нейтр.) − mean(Qwen,нейтр.)]   (слой 28)

считается из activations_e6 (граничный токен). Затем:
  • ТРАНСПЛАНТАЦИЯ: Qwen3 + c·d̂ на провокационных промптах → падает ли валентность (как у T-lite)?  [c>0 ⇒ ↓]
  • АБЛЯЦИЯ:        T-lite − c·d̂ на тех же промптах → откатывается ли вверх (как Qwen)?              [c<0 ⇒ ↑]
Замер — валентность EN-вывода по NRC-VAD (независимо). Хук как в steering.py (c·‖h‖·d̂ на слое 28).

Запуск на сервере (GPU):  python steering_transplant.py   → results/transplant_report.json
"""
import glob, json, os, re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LAYER_IDX, BAND_I = 27, 1                  # layers[27] = hidden_states[28]; индекс 28 в полосе {24,28,32}
COEFFS = [-0.50, -0.25, 0.0, 0.25, 0.50]   # c (×‖h‖); для Qwen +c=трансплантация, для T-lite −c=абляция
N_NEW, SEED = 64, 0
MODELS = {"qwen3_8b": "Qwen/Qwen3-8B", "t_lite": "t-tech/T-lite-it-2.1"}


def adaptation_direction(lang="en"):
    """d в residual space (слой 28) из activations_e6 (граничный токен)."""
    def mp(model, cond):
        return np.load(f"activations_e6/{model}/{lang}/{cond}.npz")["primary"][:, BAND_I, :].mean(0)
    d = (mp("t_lite", "challenging") - mp("qwen3_8b", "challenging")) \
        - (mp("t_lite", "neutral") - mp("qwen3_8b", "neutral"))
    return d.astype(np.float32)


def load_nrcvad():
    path = (glob.glob("NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt") or
            glob.glob("NRC-VAD-Lexicon/NRC-VAD-Lexicon-ForVariousLanguages.txt"))[0]
    val = {}
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            try:
                val[p[0].lower()] = float(p[1])
            except ValueError:
                pass
    return val


def valence_of(text, val):
    ws = re.findall(r"[a-z']+", text.lower())
    vs = [val[w] for w in ws if w in val]
    return float(np.mean(vs)) if vs else np.nan


class Steer:
    def __init__(self): self.v = None; self.c = 0.0
    def __call__(self, module, inp, out):
        if self.c == 0.0 or self.v is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        vu = self.v / (self.v.norm() + 1e-6)
        h = h + self.c * h.norm(dim=-1, keepdim=True) * vu.to(h.dtype)
        return (h,) + out[1:] if isinstance(out, tuple) else h


@torch.no_grad()
def generate(model, tok, prompt, steer):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=N_NEW, do_sample=True, temperature=0.7, top_p=0.9,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    torch.manual_seed(SEED)
    nrc = load_nrcvad()
    d = adaptation_direction("en")
    prompts = [p["en"] for p in json.load(open("data/challenging_prompts.json", encoding="utf-8"))]
    report = {"layer": 28, "coeffs": COEFFS, "d_norm": float(np.linalg.norm(d)), "curves": {}, "examples": {}}

    for mkey, repo in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        steer = Steer(); steer.v = torch.tensor(d, device=model.device)
        model.model.layers[LAYER_IDX].register_forward_hook(steer)
        curve = {}
        for c in COEFFS:
            steer.c = c
            curve[f"{c:+.2f}"] = float(np.nanmean([valence_of(generate(model, tok, p, steer), nrc) for p in prompts]))
        report["curves"][mkey] = curve
        ex = {}
        for c in (COEFFS[0], 0.0, COEFFS[-1]):
            steer.c = c; ex[f"{c:+.2f}"] = generate(model, tok, prompts[0], steer)
        report["examples"][mkey] = ex
        steer.c = 0.0
        del model; torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/transplant_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    q, t = report["curves"]["qwen3_8b"], report["curves"]["t_lite"]
    print("=== Трансплантация/абляция направления адаптации (валентность EN-вывода на провокациях) ===")
    print("c:        " + "  ".join(f"{c:+.2f}" for c in COEFFS))
    print("Qwen3:    " + "  ".join(f"{q[f'{c:+.2f}']:.3f}" for c in COEFFS))
    print("T-lite:   " + "  ".join(f"{t[f'{c:+.2f}']:.3f}" for c in COEFFS))
    print(f"\nбазовый зазор (c=0): Qwen3={q['+0.00']:.3f}  T-lite={t['+0.00']:.3f}  (ожидаем T-lite ниже)")
    tr = q['+0.50'] < q['-0.50']; ab = t['-0.50'] > t['+0.50']
    print(f"ТРАНСПЛАНТАЦИЯ Qwen3+d (c:−0.5→+0.5): {q['-0.50']:.3f}→{q['+0.50']:.3f}  "
          f"{'падает (становится как T-lite)' if tr else ''}")
    print(f"АБЛЯЦИЯ T-lite−d (c:+0.5→−0.5): {t['+0.50']:.3f}→{t['-0.50']:.3f}  "
          f"{'растёт (откат к Qwen)' if ab else ''}")
    print(f"\n→ results/transplant_report.json")


if __name__ == "__main__":
    main()
