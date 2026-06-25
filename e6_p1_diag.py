"""P1-диагностика: почему граничное чтение слабо согласуется с mean-pool? (эксп. 6, гейт строки 1054).

Для выборки историй извлекает чтение на ДВУХ позициях (-1 primary, -5 robustness, слой 24) и
сравнивает с mean-pool (из activations/) ТРЕМЯ метриками возрастающей агрегации:
  A r_perpair   — корреляция по всем парам (история × 25 проб)         — самая шумная (как в e6_extract)
  B r_selfproj  — корреляция 25 само-проекций mean(e-историй → vec(e)) — агрегировано по эмоции
  C r_matrix    — корреляция матрицы 25×25 mean(e-историй → vec(e'))    — полная структура, агрегировано

Цель — понять: низкий r это артефакт метрики/позиции или реальная проблема граничного чтения.
Запуск на сервере:  python e6_p1_diag.py   → results/e6_p1_diag.json
"""
import json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from extract_acts import emotion_texts

MODELS = {"qwen3_8b": "Qwen/Qwen3-8B", "t_lite": "t-tech/T-lite-it-2.1"}
LANGS = ["en", "ru", "zh"]
MAIN = 24
POS = {"primary": -1, "robust": -5}
K = 8
SEED = 0


def load_vectors(model, lang):
    base = f"vectors/{model}/{lang}/emotion"
    if os.path.exists(base + ".safetensors"):
        from safetensors.numpy import load_file
        return load_file(base + ".safetensors")["vectors"]
    return np.load(base + ".npz", allow_pickle=True)["vectors"]


@torch.no_grad()
def hs_of(model, tok, text):
    prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(prompt, return_tensors="pt").to(model.device)
    return model(**inp, output_hidden_states=True).hidden_states


def pear(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def metrics(MP, BD, lab, Vn, E):
    """MP,BD: (N,4096) уже выбранные чтения; lab: (N,) индекс эмоции. -> {r_perpair,r_selfproj,r_matrix}."""
    mp = MP - MP.mean(0); bd = BD - BD.mean(0)
    pm = (mp / (np.linalg.norm(mp, axis=1, keepdims=True) + 1e-8)) @ Vn.T      # (N,25) косинус-профиль
    pb = (bd / (np.linalg.norm(bd, axis=1, keepdims=True) + 1e-8)) @ Vn.T
    r_pair = pear(pm.ravel(), pb.ravel())
    # агрегаты по эмоции-источнику
    Mmp = np.stack([pm[lab == e].mean(0) for e in range(E)])                   # (25,25) e × проба
    Mbd = np.stack([pb[lab == e].mean(0) for e in range(E)])
    r_self = pear(np.diag(Mmp), np.diag(Mbd))                                  # 25 само-проекций
    r_mat = pear(Mmp.ravel(), Mbd.ravel())                                     # вся матрица
    return {"r_perpair": r_pair, "r_selfproj": r_self, "r_matrix": r_mat}


def main():
    rng = np.random.default_rng(SEED)
    report = {}
    for mkey, repo in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
        report[mkey] = {}
        for lang in LANGS:
            V = load_vectors(mkey, lang); Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            texts = emotion_texts(lang); E = len(texts)
            MP, B1, B5, lab = [], [], [], []
            for ei, e in enumerate(texts):
                arr = np.load(f"activations/{mkey}/{lang}/emotion/{e}.npy")
                for j in rng.choice(len(arr), size=min(K, len(arr)), replace=False):
                    h = hs_of(model, tok, texts[e][j])
                    MP.append(arr[j]); lab.append(ei)
                    B1.append(h[MAIN][0, POS["primary"], :].float().cpu().numpy())
                    B5.append(h[MAIN][0, POS["robust"], :].float().cpu().numpy())
            MP = np.stack(MP).astype(np.float32); lab = np.array(lab)
            report[mkey][lang] = {
                "primary": metrics(MP, np.stack(B1).astype(np.float32), lab, Vn, E),
                "robust":  metrics(MP, np.stack(B5).astype(np.float32), lab, Vn, E)}
        del model; torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/e6_p1_diag.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("=== P1-диагностика: r по позиции и метрике (цель ≈0.87) ===")
    print(f"{'модель':<9}{'язык':<5} | {'позиция':<8}{'perpair':>9}{'selfproj':>10}{'matrix':>9}")
    for mkey in MODELS:
        for lang in LANGS:
            for pos in POS:
                m = report[mkey][lang][pos]
                print(f"{mkey:<9}{lang:<5} | {pos:<8}{m['r_perpair']:>9.3f}{m['r_selfproj']:>10.3f}{m['r_matrix']:>9.3f}")
    print("\nЧитать так: если selfproj/matrix ≫ perpair — низкий perpair был артефактом шума по историям;")
    print("если robust ≫ primary — think-скаффолд размывал сигнал, мерить надо на -5.")


if __name__ == "__main__":
    main()
