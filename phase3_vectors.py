"""Фаза 3 — эмоциональные векторы (+ векторы негативного контроля). Заменяет провизорный compute_vectors.py.

Метод (план §Фаза 3, строки 858–892; v1 §3): разность средних − подпространство PCA-конфаундов.

  T3 (строка 64/860): сидированный сплит 80/20 train/eval на (класс×имя×язык), ФИКСИРУЕТСЯ до
      вычисления векторов и замораживается в results/splits.json. Векторы строятся ТОЛЬКО из train.
      Отложенные 20% → проверка кластеризации Уровня 2 (эксп. 1) и весь AUC (эксп. 3). Сплит
      МОДЕЛЬ-НЕЗАВИСИМ (строка i — один и тот же стимул в обеих моделях), один на оба чекпоинта.

  Конфаунды (строка 883): главные компоненты активаций НЕЙТРАЛЬНЫХ диалогов (центрированных),
      объясняющие 50% дисперсии — «вообще текст/диалог/стиль», не эмоция. Своё подпространство B
      на каждую (модель, язык). Вычитается из ОБОИХ классов (эмоции и нег-контроль).

  vec(name) = remove_confounds( mean(train акты name) − grand_класса ),  grand — среднее класса по train.

Проверки: число PC (репортить), коллинеарность (внедиаг. косинус < 0.95 в классе).
Дескриптивно (prereg §3, в Δ не идёт): дрейф cos(vec_Qwen,vec_Tlite) и надёжность (split-half) — на ФИНАЛЬНЫХ векторах.

Выход: vectors/{model}/{lang}/{emotion|neg_control}.safetensors (fallback .npz),
        results/splits.json, results/phase3_report.json, results/repro.md.
Запуск:  python phase3_vectors.py
"""
import glob, json, os
import numpy as np

try:
    from safetensors.numpy import save_file
    HAVE_ST = True
except Exception:
    HAVE_ST = False

ACT, VEC = "activations", "vectors"
MODELS = ["qwen3_8b", "t_lite"]
LANGS = ["en", "ru", "zh"]
CLASSES = ["emotion", "neg_control"]
SEED = 0
SPLIT_FRAC = 0.80            # T3: доля train
CONF_VAR = 0.50              # доля дисперсии нейтрали для подпространства конфаундов
COLLIN_MAX = 0.95           # порог коллинеарности (внедиаг. косинус)


def order(cls):
    f = "data/emotions.json" if cls == "emotion" else "data/neg_control.json"
    return [x["id"] for x in json.load(open(f, encoding="utf-8"))]


def npy(model, lang, cls, name):
    return f"{ACT}/{model}/{lang}/{cls}/{name}.npy"


# ── T3: заморозка сплита 80/20 (модель-независимо) ───────────────────────────
def freeze_splits():
    path = "results/splits.json"
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    splits = {"seed": SEED, "frac": SPLIT_FRAC, "by": {}}
    for lang in LANGS:
        for cls in CLASSES:
            for name in order(cls):
                nq = np.load(npy("qwen3_8b", lang, cls, name), mmap_mode="r").shape[0]
                nt = np.load(npy("t_lite", lang, cls, name), mmap_mode="r").shape[0]
                assert nq == nt, f"{lang}/{cls}/{name}: n Qwen3≠T-lite — строки не парные"
                idx = rng.permutation(nq); k = int(round(nq * SPLIT_FRAC))
                splits["by"].setdefault(lang, {}).setdefault(cls, {})[name] = \
                    {"train": idx[:k].tolist(), "eval": idx[k:].tolist(), "n": nq}
    os.makedirs("results", exist_ok=True)
    json.dump(splits, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    return splits


# ── PCA-подпространство конфаундов (через numpy SVD = PCA(n_components=0.50)) ──
def confound_basis(neutral, var=CONF_VAR):
    X = neutral - neutral.mean(0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    cum = np.cumsum(S ** 2) / (S ** 2).sum()
    k = int(np.searchsorted(cum, var) + 1)          # минимальное k с cum≥var
    return Vt[:k].astype(np.float32), k             # B: (k, 4096), строки ортонормированы


def remove_confounds(v, B):
    return v - B.T @ (B @ v)                         # проекция на ортогональное дополнение


# ── векторы класса из train-сплита ───────────────────────────────────────────
def build_class(model, lang, cls, splits, B):
    names = order(cls)
    train = {}
    for n in names:
        tr = splits["by"][lang][cls][n]["train"]
        train[n] = np.load(npy(model, lang, cls, n)).astype(np.float32)[tr]
    grand = np.concatenate([train[n] for n in names]).mean(0)
    vecs = np.stack([remove_confounds(train[n].mean(0) - grand, B) for n in names]).astype(np.float32)
    counts = {n: len(train[n]) for n in names}
    return names, vecs, grand.astype(np.float32), train, counts


def max_offdiag_cos(V):
    U = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    M = U @ U.T
    np.fill_diagonal(M, -1.0)
    return float(M.max())


def vcos(a, b, eps=1e-8):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def reliability(train, grand, B, rng):
    vals = []
    for n, X in train.items():
        if len(X) < 4:
            continue
        idx = rng.permutation(len(X)); h = len(X) // 2
        v1 = remove_confounds(X[idx[:h]].mean(0) - grand, B)
        v2 = remove_confounds(X[idx[h:2 * h]].mean(0) - grand, B)
        vals.append(vcos(v1, v2))
    return float(np.mean(vals)) if vals else float("nan")


def save_vectors(model, lang, cls, names, vecs, grand, n_pcs):
    base = f"{VEC}/{model}/{lang}/{cls}"
    os.makedirs(f"{VEC}/{model}/{lang}", exist_ok=True)
    for stale in (f"{base}.npz", f"{base}.safetensors"):     # снести провизорный файл другого формата
        if os.path.exists(stale):
            os.remove(stale)
    meta = {"names": json.dumps(names), "n_pcs": str(n_pcs), "class": cls,
            "split_seed": str(SEED), "method": "mean_diff_minus_neutral_pca_confounds"}
    if HAVE_ST:
        save_file({"vectors": vecs, "grand": grand}, f"{base}.safetensors", metadata=meta)
    else:
        np.savez(f"{base}.npz", vectors=vecs, grand=grand, names=np.array(names), n_pcs=n_pcs)


def main():
    splits = freeze_splits()
    rng = np.random.default_rng(SEED + 1)
    rep = {"seed": SEED, "split_frac": SPLIT_FRAC, "conf_var": CONF_VAR,
           "n_pcs": {}, "collinearity": {}, "reliability": {}, "drift": {}, "drift_neg": {}}
    store = {}                                       # (model,lang,cls) -> (names, vecs)

    for model in MODELS:
        for lang in LANGS:
            neutral = np.load(npy(model, lang, "neutral", "neutral")).astype(np.float32)
            B, k = confound_basis(neutral)
            rep["n_pcs"].setdefault(model, {})[lang] = k
            grands = {}
            for cls in CLASSES:
                names, vecs, grand, train, counts = build_class(model, lang, cls, splits, B)
                save_vectors(model, lang, cls, names, vecs, grand, k)
                store[(model, lang, cls)] = (names, vecs)
                grands[cls] = (grand, train)
                mx = max_offdiag_cos(vecs)
                rep["collinearity"].setdefault(model, {}).setdefault(lang, {})[cls] = \
                    {"max_offdiag_cos": mx, "pass": mx < COLLIN_MAX}
            ge, tre = grands["emotion"]
            gn, trn = grands["neg_control"]
            rep["reliability"].setdefault(model, {})[lang] = {
                "emotion": reliability(tre, ge, B, rng),
                "neg_control": reliability(trn, gn, B, rng)}

    # дескриптивный дрейф на финальных векторах (prereg §3)
    for lang in LANGS:
        for cls, key in [("emotion", "drift"), ("neg_control", "drift_neg")]:
            nq, vq = store[("qwen3_8b", lang, cls)]
            _,  vt = store[("t_lite",   lang, cls)]
            rep[key][lang] = {n: vcos(vq[i], vt[i]) for i, n in enumerate(nq)}

    os.makedirs("results", exist_ok=True)
    json.dump(rep, open("results/phase3_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    write_repro(rep)

    # ── сводка ──
    fmt = "safetensors" if HAVE_ST else "npz (safetensors не найден)"
    print(f"=== Фаза 3 — векторы ({fmt}) ===")
    print("Число PC конфаундов (50% дисперсии нейтрали):")
    for m in MODELS:
        print("  " + m + ": " + "  ".join(f"{l}={rep['n_pcs'][m][l]}" for l in LANGS))
    print("\nКоллинеарность (max внедиаг. косинус, порог <0.95):")
    for m in MODELS:
        for l in LANGS:
            c = rep["collinearity"][m][l]
            flag = "OK" if c["emotion"]["pass"] and c["neg_control"]["pass"] else "ПРЕВЫШЕН"
            print(f"  {m:<9} {l}: emotion={c['emotion']['max_offdiag_cos']:.3f} "
                  f"neg={c['neg_control']['max_offdiag_cos']:.3f}  {flag}")
    print("\nНадёжность (split-half, на финальных векторах):")
    for m in MODELS:
        for l in LANGS:
            r = rep["reliability"][m][l]
            print(f"  {m:<9} {l}: emotion={r['emotion']:.3f}  neg_control={r['neg_control']:.3f}")
    print("\nДрейф cos(vec_Qwen,vec_Tlite) — среднее по классу:")
    for l in LANGS:
        de = np.mean(list(rep["drift"][l].values()))
        dn = np.mean(list(rep["drift_neg"][l].values()))
        print(f"  {l}: эмоции={de:.3f}  нег-контроль={dn:.3f}")
    print(f"\nВекторы → {VEC}/  | сплит → results/splits.json | отчёт → results/phase3_report.json + repro.md")


def write_repro(rep):
    tr = int(round(SPLIT_FRAC * 100))
    L = ["# Воспроизводимость — Фаза 3 (векторы)", "",
         f"- **Сплит T3**: сидированный {tr}/{100 - tr} train/eval "
         f"на (класс×имя×язык), seed={SEED}, заморожен в `results/splits.json`. "
         "Модель-независим (один сплит на обе модели). Векторы — только из train; "
         "отложенные 20% → эксп. 1 (кластеризация Уровня 2) и эксп. 3 (весь AUC).",
         f"- **Конфаунды**: подпространство PCA активаций нейтральных диалогов (центрированных), "
         f"{int(CONF_VAR*100)}% дисперсии, своё на (модель, язык); вычтено из обоих классов.",
         "- **Число PC** (50% дисперсии):"]
    for m in MODELS:
        L.append(f"  - {m}: " + ", ".join(f"{l}={rep['n_pcs'][m][l]}" for l in LANGS))
    L += ["- **Метод вектора**: `remove_confounds(mean(train) − grand_класса)`; "
          "grand — среднее класса по train.",
          f"- **Коллинеарность**: внедиаг. косинус < {COLLIN_MAX} в каждом классе (см. `phase3_report.json`).",
          "- **Выход**: `vectors/{model}/{lang}/{emotion|neg_control}." +
          ("safetensors`" if HAVE_ST else "npz`") + ".", ""]
    open("results/repro.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
