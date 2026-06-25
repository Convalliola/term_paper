"""Эксперимент 1 — геометрия эмоциональных векторов (план §Фаза 4, эксп. 1, строки 908–983).

Запускать на сервере (задача 7 Уровень 2 читает отложенные активации). Нужно: vectors/, activations/,
results/splits.json, data/emotions.json. Зависимости: numpy, matplotlib (фигуры — опционально),
safetensors. Конфаунд-базис переиспользуется из phase3_vectors (тот же метод, что строил векторы).

Задачи:
  1. Косинусная матрица 25×25 на (модель, язык) → фигура.
  2. PCA векторов эмоций → объяснённая дисперсия.
  3. Английский якорь PC1↔валентность (ТОЛЬКО EN; M4): r, bootstrap-CI(1000), перест. p(10k),
     джекнайф leave-one-emotion-out; знак PC заякорен (положительный PC1 = приятное). Цель r≥0.5.
  4. То же PC2↔возбуждение (EN, знак на возбуждение).
  5. Кросс-модельное выравнивание PC: знаковый (ортогональный) Procrustes T-lite→Qwen3;
     нагрузки PC1 по Pearson r — невыровненные И выровненные.
  6. Контрольная панель: PCA нег-контроля — НЕ должен организовываться по валентности/возбуждению.
  7. H-univ на Qwen3 (база):
     - Уровень 2 (без норм): отложенные 20% историй классифицируются к своему вектору выше
       перемешанного нуля (точность + перест. p), по-языково;
     - Уровень 3 (RSA): Spearman ρ между косинус-матрицами эмоций EN/RU/ZH (цель ρ≥0.4 на пару).

Выход: experiments/01_geometry/{e1_report.json, pca_scatter.png, cosine_matrices.png}.
Запуск:  python e1_geometry.py
"""
import glob, json, os
import numpy as np
from phase3_vectors import confound_basis, remove_confounds, npy, order, CONF_VAR

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

VEC = "vectors"
OUTDIR = "experiments/01_geometry"
MODELS = ["qwen3_8b", "t_lite"]
LANGS = ["en", "ru", "zh"]
SEED = 0


# ── загрузка векторов ────────────────────────────────────────────────────────
def load_vectors(model, lang, cls):
    """-> (names, V (K,4096), grand (4096,))."""
    base = f"{VEC}/{model}/{lang}/{cls}"
    if os.path.exists(base + ".safetensors"):
        from safetensors.numpy import load_file
        from safetensors import safe_open
        d = load_file(base + ".safetensors")
        with safe_open(base + ".safetensors", framework="numpy") as h:
            names = json.loads(h.metadata()["names"])
        return names, d["vectors"], d["grand"]
    z = np.load(base + ".npz", allow_pickle=True)
    return list(z["names"]), z["vectors"], z["grand"]


# ── статистика ────────────────────────────────────────────────────────────────
def pca(V, k=5):
    """numpy-PCA: -> components (k,D), evr (k,), coords (N,k) центрированных проекций."""
    Xc = V - V.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = (S ** 2) / (S ** 2).sum()
    comp = Vt[:k]
    return comp, evr[:k], Xc @ comp.T


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return pearson(ra, rb)


def anchor(coord, target):
    """Заякорить произвольный знак PC так, чтобы корреляция с target была положительной."""
    return -coord if pearson(coord, target) < 0 else coord


def anchor_stats(coord, target, rng):
    """r + bootstrap-CI(1000, ресэмпл эмоций) + перест. p(10k) + джекнайф LOO."""
    c = anchor(coord, target)
    r = pearson(c, target)
    n = len(c)
    boots = sorted(pearson(c[i], target[i]) for i in (rng.integers(0, n, n) for _ in range(1000)))
    ci = (boots[24], boots[974])
    perm_p = float(np.mean([abs(pearson(c, rng.permutation(target))) >= abs(r) for _ in range(10000)]))
    loo = [pearson(np.delete(c, j), np.delete(target, j)) for j in range(n)]
    return {"r": r, "ci95": [ci[0], ci[1]], "perm_p": perm_p,
            "jackknife_min": float(min(loo)), "jackknife_max": float(max(loo))}


def cos_matrix(V):
    U = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    return U @ U.T


def orthogonal_procrustes(A, B):
    """R (ортогональная) минимизирует ||A R − B||_F. A,B: (N,D)."""
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    return (U @ Vt).astype(np.float32)


# ── задача 7 Уровень 2: классификация отложенных историй ─────────────────────
def heldout_clustering(model, lang, emo_names, V, grand, splits, rng):
    if not os.path.isdir("activations"):
        return None
    B, _ = confound_basis(np.load(npy(model, lang, "neutral", "neutral")).astype(np.float32), CONF_VAR)
    Un = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    svs, true = [], []
    for ei, e in enumerate(emo_names):
        ev = splits["by"][lang]["emotion"][e]["eval"]
        acts = np.load(npy(model, lang, "emotion", e)).astype(np.float32)[ev]
        for a in acts:
            svs.append(remove_confounds(a - grand, B)); true.append(ei)
    svs = np.stack(svs); true = np.array(true)
    svs = svs / (np.linalg.norm(svs, axis=1, keepdims=True) + 1e-8)
    pred = (svs @ Un.T).argmax(1)                       # ближайший эмоц. вектор по косинусу
    acc = float((pred == true).mean())
    null = float(np.mean([(pred == rng.permutation(true)).mean() >= acc for _ in range(10000)]))
    return {"n_heldout": int(len(true)), "accuracy": acc, "chance": 1 / len(emo_names),
            "perm_p": null}


# ── фигуры ───────────────────────────────────────────────────────────────────
def fig_pca_scatter(coords_by, valence_by, r_by, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for mi, model in enumerate(MODELS):
        for li, lang in enumerate(LANGS):
            ax = axes[mi, li]
            C = coords_by[(model, lang)]; val = valence_by[lang]
            sc = ax.scatter(C[:, 0], C[:, 1], c=val, cmap="RdBu_r", s=80, edgecolor="k", lw=0.4)
            for j, nm in enumerate(EMO_NAMES):
                ax.annotate(nm, (C[j, 0], C[j, 1]), fontsize=6, alpha=0.8)
            rr = r_by.get((model, lang))
            ann = f"PC1↔вал r={rr['r']:.2f} [{rr['ci95'][0]:.2f},{rr['ci95'][1]:.2f}]" if rr else ""
            ax.set_title(f"{model} · {lang}\n{ann}", fontsize=9)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=axes, label="валентность (EN-нормы)", shrink=0.6)
    fig.suptitle("Эксп. 1 — PCA эмоциональных векторов (цвет = валентность)", fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_cosine_matrices(cm_by, path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for mi, model in enumerate(MODELS):
        for li, lang in enumerate(LANGS):
            ax = axes[mi, li]; M = cm_by[(model, lang)]
            im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(EMO_NAMES))); ax.set_yticks(range(len(EMO_NAMES)))
            ax.set_xticklabels(EMO_NAMES, rotation=90, fontsize=5)
            ax.set_yticklabels(EMO_NAMES, fontsize=5)
            ax.set_title(f"{model} · {lang}", fontsize=9)
    fig.colorbar(im, ax=axes, label="косинус", shrink=0.6)
    fig.suptitle("Эксп. 1 — косинусные матрицы эмоций", fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


EMO_NAMES = order("emotion")


def main():
    rng = np.random.default_rng(SEED)
    emo = json.load(open("data/emotions.json", encoding="utf-8"))
    # нормы — английские (M4). Для ru/zh те же значения служат ТОЛЬКО цветом на скаттере
    # (визуальный прокси, без статистических утверждений); в задачах 3–4 используется лишь en.
    valence = {l: np.array([e["valence"] for e in emo]) for l in LANGS}
    arousal = {l: np.array([e["arousal"] for e in emo]) for l in LANGS}
    splits = json.load(open("results/splits.json", encoding="utf-8"))

    rep = {"explained_variance": {}, "en_anchor": {}, "cross_model_pc": {},
           "neg_control_evr": {}, "heldout_level2": {}, "rsa_level3": {}}
    vecs, coords_by, cm_by, comps = {}, {}, {}, {}

    for model in MODELS:
        for lang in LANGS:
            names, V, grand = load_vectors(model, lang, "emotion")
            vecs[(model, lang)] = (V, grand)
            comp, evr, coords = pca(V)
            comps[(model, lang)] = comp
            coords_by[(model, lang)] = coords
            cm_by[(model, lang)] = cos_matrix(V)
            rep["explained_variance"].setdefault(model, {})[lang] = [float(x) for x in evr]
            # задачи 3–4: английский якорь (только EN)
            if lang == "en":
                rep["en_anchor"].setdefault(model, {})["pc1_valence"] = \
                    anchor_stats(coords[:, 0], valence["en"], rng)
                rep["en_anchor"][model]["pc2_arousal"] = \
                    anchor_stats(coords[:, 1], arousal["en"], rng)
            # задача 6: контрольная панель нег-контроля
            _, nV, _ = load_vectors(model, lang, "neg_control")
            _, nevr, _ = pca(nV)
            rep["neg_control_evr"].setdefault(model, {})[lang] = [float(x) for x in nevr]
            # задача 7 Уровень 2
            l2 = heldout_clustering(model, lang, names, V, grand, splits, rng)
            if l2:
                rep["heldout_level2"].setdefault(model, {})[lang] = l2

    # задача 5: кросс-модельное выравнивание PC1 (на язык)
    for lang in LANGS:
        Vq, _ = vecs[("qwen3_8b", lang)]; Vt, _ = vecs[("t_lite", lang)]
        tgt = valence["en"] if lang == "en" else None      # знак якорим валентностью только на EN
        def pc1(V, comp):
            c = (V - V.mean(0)) @ comp[0]
            return anchor(c, tgt) if tgt is not None else c
        q1 = pc1(Vq, comps[("qwen3_8b", lang)]); t1 = pc1(Vt, comps[("t_lite", lang)])
        unaligned = pearson(q1, t1)
        R = orthogonal_procrustes(Vt, Vq)                  # T-lite → пространство Qwen3
        Ta = Vt @ R
        t1a = (Ta - Ta.mean(0)) @ comps[("qwen3_8b", lang)][0]   # на PC1 Qwen3
        if tgt is not None:
            t1a = anchor(t1a, tgt)
        rep["cross_model_pc"][lang] = {"pc1_loading_r_unaligned": unaligned,
                                       "pc1_loading_r_aligned": pearson(q1, t1a)}

    # задача 7 Уровень 3: RSA между языками (Qwen3 база; и T-lite дескриптивно)
    iu = np.triu_indices(len(EMO_NAMES), k=1)
    for model in MODELS:
        for a, b in [("en", "ru"), ("en", "zh"), ("ru", "zh")]:
            rho = spearman(cm_by[(model, a)][iu], cm_by[(model, b)][iu])
            rep["rsa_level3"].setdefault(model, {})[f"{a}~{b}"] = rho

    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(rep, open(f"{OUTDIR}/e1_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if HAVE_MPL:
        try:
            r_by = {(m, "en"): rep["en_anchor"][m]["pc1_valence"] for m in MODELS}
            fig_pca_scatter(coords_by, valence, r_by, f"{OUTDIR}/pca_scatter.png")
            fig_cosine_matrices(cm_by, f"{OUTDIR}/cosine_matrices.png")
        except Exception as e:
            print(f"[!] фигуры не нарисованы ({type(e).__name__}: {e}) — отчёт json уже сохранён")

    print_summary(rep)


def print_summary(rep):
    print("=== Эксп. 1 — геометрия ===")
    print("\n[3–4] Английский якорь (EN, цель r≥0.5):")
    for m in MODELS:
        a = rep["en_anchor"][m]
        for k, lab in [("pc1_valence", "PC1↔валентность"), ("pc2_arousal", "PC2↔возбуждение")]:
            s = a[k]
            print(f"  {m:<9} {lab}: r={s['r']:+.3f}  CI[{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]  "
                  f"perm_p={s['perm_p']:.4f}  LOO[{s['jackknife_min']:+.2f},{s['jackknife_max']:+.2f}]")
    print("\n[2] Объяснённая дисперсия PC1–3:")
    for m in MODELS:
        for l in LANGS:
            ev = rep["explained_variance"][m][l]
            print(f"  {m:<9} {l}: " + " ".join(f"{x:.2f}" for x in ev[:3]))
    print("\n[5] Кросс-модельные нагрузки PC1 (Pearson r):")
    for l in LANGS:
        c = rep["cross_model_pc"][l]
        print(f"  {l}: невыровн={c['pc1_loading_r_unaligned']:+.3f}  выровн={c['pc1_loading_r_aligned']:+.3f}")
    if rep["heldout_level2"]:
        print("\n[7·L2] Кластеризация отложенных историй (точность vs шанс):")
        for m in MODELS:
            for l, s in rep["heldout_level2"].get(m, {}).items():
                print(f"  {m:<9} {l}: acc={s['accuracy']:.3f} (шанс {s['chance']:.3f}, n={s['n_heldout']}, "
                      f"perm_p={s['perm_p']:.4f})")
    print("\n[7·L3] Кросс-языковая RSA (Spearman ρ, цель ≥0.4):")
    for m in MODELS:
        pairs = rep["rsa_level3"][m]
        print(f"  {m:<9} " + "  ".join(f"{k}={v:.3f}" for k, v in pairs.items()))
    print(f"\nОтчёт → {OUTDIR}/e1_report.json" + ("  + фигуры" if HAVE_MPL else "  (matplotlib нет — без фигур)"))


if __name__ == "__main__":
    main()
