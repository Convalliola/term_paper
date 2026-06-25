"""Векторы эмоций/нег-контроля на слоях полосы {28,32} — для корректного профиля эксп.6.

Тот же метод и ТОТ ЖЕ замороженный сплит, что Фаза 3 (results/splits.json): разность средних из
train − подпространство PCA-конфаундов нейтрали того же слоя. Читает activations/L{L}/, пишет vectors/L{L}/.
Только numpy + safetensors. Запуск ПОСЛЕ extract_band.py:  python phase3_band.py
"""
import json, os
import numpy as np
from phase3_vectors import order, confound_basis, remove_confounds, max_offdiag_cos, CONF_VAR, MODELS, LANGS

BAND = [28, 32]
try:
    from safetensors.numpy import save_file
    HAVE_ST = True
except Exception:
    HAVE_ST = False


def npy(L, model, lang, cls, name):
    return f"activations/L{L}/{model}/{lang}/{cls}/{name}.npy"


def main():
    splits = json.load(open("results/splits.json", encoding="utf-8"))
    report = {}
    for L in BAND:
        for model in MODELS:
            for lang in LANGS:
                neutral = np.load(npy(L, model, lang, "neutral", "neutral")).astype(np.float32)
                B, k = confound_basis(neutral, CONF_VAR)
                for cls in ["emotion", "neg_control"]:
                    names = order(cls)
                    train = {n: np.load(npy(L, model, lang, cls, n)).astype(np.float32)[
                        splits["by"][lang][cls][n]["train"]] for n in names}
                    grand = np.concatenate([train[n] for n in names]).mean(0)
                    vecs = np.stack([remove_confounds(train[n].mean(0) - grand, B) for n in names]).astype(np.float32)
                    base = f"vectors/L{L}/{model}/{lang}/{cls}"
                    os.makedirs(os.path.dirname(base), exist_ok=True)
                    if HAVE_ST:
                        save_file({"vectors": vecs, "grand": grand.astype(np.float32)}, base + ".safetensors",
                                  metadata={"names": json.dumps(names), "n_pcs": str(k)})
                    else:
                        np.savez(base + ".npz", vectors=vecs, grand=grand, names=np.array(names))
                    report.setdefault(f"L{L}", {}).setdefault(model, {})[f"{lang}/{cls}"] = \
                        {"n_pcs": k, "max_offdiag_cos": max_offdiag_cos(vecs)}
        print(f"слой {L} готов")
    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/phase3_band_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("векторы полосы → vectors/L28/, vectors/L32/  | отчёт → results/phase3_band_report.json")


if __name__ == "__main__":
    main()
