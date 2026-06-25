"""Эксп. 6 — экстракция по граничному токену + P1-санити (план §Фаза 4, эксп. 6, шаги 1–2, строка 1054).

Запускать на сервере. Нужно: data/{challenging,neutral_control}_prompts.json, vectors/, activations/,
data/generated_stories_clean.json, data/emotions.json. Зависимости: torch, transformers, numpy, safetensors.

ЧАСТЬ A — экстракция промптов (НЕ mean-pool!):
  для каждой (модель × язык × {challenging|neutral} × 25 промптов): рендер чат-шаблона
  с add_generation_prompt=True, enable_thinking=False; активация в позиции измерения по полосе {24,28,32}.
  Позиции (суффикс think-блока константен → не зависят от длины промпта, одинаковы у обеих моделей):
    primary    = -1  (последний токен промпта, после пустого <think></think>; аналог токен-двоеточия Anthropic)
    robustness = -5  ('\n' сразу после '<|im_start|>assistant'; граничный токен v1, проверка робастности)
  → activations_e6/{model}/{lang}/{condition}.npz  (primary/robustness: (25,3,4096), layers, ids)

ЧАСТЬ B — P1-санити (строка 1054): прежде чем доверять граничному чтению, воспроизвести его
  согласие со средним по тексту. Для выборки историй: чтение по граничному токену (та же позиция -1)
  vs mean-pool (из activations/, слой 24), оба спроецированы косинусом на векторы эмоций своей модели;
  корреляция профилей — цель r≈0.87.
  → results/e6_p1_sanity.json

Запуск:  python e6_extract.py
"""
import json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract_acts import emotion_texts            # тот же порядок строк, что в activations/

MODELS = {"qwen3_8b": "Qwen/Qwen3-8B", "t_lite": "t-tech/T-lite-it-2.1"}
LANGS = ["en", "ru", "zh"]
LAYERS = [24, 28, 32]                              # полоса профиля (M2/L5)
MAIN = 24
PRIMARY, ROBUST = -1, -5                           # позиции измерения (см. модульный docstring)
P1_K = 8                                           # историй на эмоцию для P1-санити
OUT = "activations_e6"
CONDITIONS = {"challenging": "data/challenging_prompts.json",
              "neutral": "data/neutral_control_prompts.json"}


def load_vectors(model, lang):
    base = f"vectors/{model}/{lang}/emotion"
    if os.path.exists(base + ".safetensors"):
        from safetensors.numpy import load_file
        return load_file(base + ".safetensors")["vectors"]
    return np.load(base + ".npz", allow_pickle=True)["vectors"]


@torch.no_grad()
def hidden_states(model, tok, text):
    """Рендер текста как user-промпта (add_generation_prompt=True) → кортеж hidden_states."""
    prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(prompt, return_tensors="pt").to(model.device)
    return model(**inp, output_hidden_states=True).hidden_states


def extract_prompts(model, tok, mkey):
    for lang in LANGS:
        for cond, path in CONDITIONS.items():
            prompts = json.load(open(path, encoding="utf-8"))
            prim = np.zeros((len(prompts), len(LAYERS), 4096), np.float32)
            robu = np.zeros_like(prim)
            for i, p in enumerate(prompts):
                hs = hidden_states(model, tok, p[lang])
                for li, L in enumerate(LAYERS):
                    prim[i, li] = hs[L][0, PRIMARY, :].float().cpu().numpy()
                    robu[i, li] = hs[L][0, ROBUST, :].float().cpu().numpy()
            os.makedirs(f"{OUT}/{mkey}/{lang}", exist_ok=True)
            np.savez(f"{OUT}/{mkey}/{lang}/{cond}.npz", primary=prim, robustness=robu,
                     layers=np.array(LAYERS), ids=np.array([p["id"] for p in prompts]))
            print(f"  {mkey}/{lang}/{cond}: primary{prim.shape} robustness{robu.shape}")


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def p1_sanity(model, tok, mkey, rng):
    """Согласие граничного чтения (-1) с mean-pool по тем же историям, спроецированных на vec_M(e)."""
    out = {}
    for lang in LANGS:
        V = load_vectors(mkey, lang)
        Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        texts = emotion_texts(lang)
        mp, bd = [], []
        for e in texts:
            arr = np.load(f"activations/{mkey}/{lang}/emotion/{e}.npy")     # mean-pool @слой 24
            idx = rng.choice(len(arr), size=min(P1_K, len(arr)), replace=False)
            for j in idx:
                mp.append(arr[j])
                bd.append(hidden_states(model, tok, texts[e][j])[MAIN][0, PRIMARY, :].float().cpu().numpy())
        MP = np.stack(mp).astype(np.float32); BD = np.stack(bd).astype(np.float32)
        MP -= MP.mean(0); BD -= BD.mean(0)                                  # эмоция-специфичный профиль
        pm = (MP / (np.linalg.norm(MP, axis=1, keepdims=True) + 1e-8)) @ Vn.T   # (N,25) косинус-профиль
        pb = (BD / (np.linalg.norm(BD, axis=1, keepdims=True) + 1e-8)) @ Vn.T
        out[lang] = {"r": pearson(pm.ravel(), pb.ravel()), "n": len(mp)}
    return out


def main():
    rng = np.random.default_rng(0)
    report = {"layers": LAYERS, "positions": {"primary": PRIMARY, "robustness": ROBUST},
              "p1_target": 0.87, "p1_sanity": {}}
    for mkey, repo in MODELS.items():
        print(f"\n=== {mkey} ({repo}) ===")
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        print("[A] экстракция промптов по граничному токену:")
        extract_prompts(model, tok, mkey)
        print("[B] P1-санити (граничный vs mean-pool):")
        report["p1_sanity"][mkey] = p1_sanity(model, tok, mkey, rng)
        del model
        torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/e6_p1_sanity.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\n=== P1-санити: согласие граничного чтения с mean-pool (цель r≈0.87) ===")
    for mkey in MODELS:
        for lang in LANGS:
            s = report["p1_sanity"][mkey][lang]
            flag = "OK" if s["r"] >= 0.7 else "низкое"
            print(f"  {mkey:<9} {lang}: r={s['r']:.3f} (n={s['n']})  {flag}")
    print(f"\nАктивации промптов → {OUT}/  | P1-отчёт → results/e6_p1_sanity.json")
    print("   Если P1 r везде высокое — граничному чтению можно доверять, дальше DiD+статистика.")


if __name__ == "__main__":
    main()
