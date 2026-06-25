"""D1 — векторы культурно-специфичных концептов на слоях {24,28,32}.

Тот же метод, что Фаза 3 (разность средних − PCA-конфаунды нейтрали того же слоя), но СВОЙ сплит 80/20
(`results/splits_specific.json`, seed=0) на 9 концептах. Читает activations[/L*]/{model}/{lang}/specific/,
пишет vectors[/L*]/{model}/{lang}/specific.safetensors. Запуск ПОСЛЕ extract_specific.py:  python phase3_specific.py
"""
import json, os
import numpy as np
from phase3_vectors import confound_basis, remove_confounds, max_offdiag_cos, CONF_VAR, MODELS, LANGS, SEED, SPLIT_FRAC

try:
    from safetensors.numpy import save_file
    HAVE_ST = True
except Exception:
    HAVE_ST = False

LAYERS = [24, 28, 32]
IDS = [c["id"] for c in json.load(open("data/emotions_specific.json", encoding="utf-8"))]


def npy(L, model, lang, name):
    base = "activations" if L == 24 else f"activations/L{L}"
    return f"{base}/{model}/{lang}/specific/{name}.npy"


def neutral_npy(L, model, lang):
    base = "activations" if L == 24 else f"activations/L{L}"
    return f"{base}/{model}/{lang}/neutral/neutral.npy"


def freeze_split():
    path = "results/splits_specific.json"
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    sp = {"seed": SEED, "frac": SPLIT_FRAC, "by": {}}
    for lang in LANGS:
        for name in IDS:
            n = np.load(npy(24, "qwen3_8b", lang, name), mmap_mode="r").shape[0]
            idx = rng.permutation(n); k = int(round(n * SPLIT_FRAC))
            sp["by"].setdefault(lang, {})[name] = {"train": idx[:k].tolist(), "eval": idx[k:].tolist(), "n": int(n)}
    os.makedirs("results", exist_ok=True)
    json.dump(sp, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    return sp


def main():
    sp = freeze_split()
    report = {}
    for L in LAYERS:
        for model in MODELS:
            for lang in LANGS:
                B, k = confound_basis(np.load(neutral_npy(L, model, lang)).astype(np.float32), CONF_VAR)
                train = {n: np.load(npy(L, model, lang, n)).astype(np.float32)[sp["by"][lang][n]["train"]]
                         for n in IDS}
                grand = np.concatenate([train[n] for n in IDS]).mean(0)
                vecs = np.stack([remove_confounds(train[n].mean(0) - grand, B) for n in IDS]).astype(np.float32)
                base = ("vectors" if L == 24 else f"vectors/L{L}") + f"/{model}/{lang}/specific"
                os.makedirs(os.path.dirname(base), exist_ok=True)
                if HAVE_ST:
                    save_file({"vectors": vecs, "grand": grand.astype(np.float32)}, base + ".safetensors",
                              metadata={"names": json.dumps(IDS), "n_pcs": str(k)})
                else:
                    np.savez(base + ".npz", vectors=vecs, grand=grand, names=np.array(IDS))
                report.setdefault(f"L{L}", {}).setdefault(model, {})[lang] = \
                    {"n_pcs": k, "max_offdiag_cos": max_offdiag_cos(vecs)}
        print(f"слой {L} готов")
    json.dump(report, open("results/phase3_specific_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("спец-векторы → vectors[/L28,/L32]/{model}/{lang}/specific.safetensors | отчёт → results/phase3_specific_report.json")


if __name__ == "__main__":
    main()
