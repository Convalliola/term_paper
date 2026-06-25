"""Эксперимент 3 — кросс-языковой перенос зонда (план §Фаза 4, эксп. 3, строки 985–1028).

Запускать на сервере. Нужно: vectors/, activations/, results/splits.json, data/emotions.json.
Зависимости: numpy, matplotlib (фигура — опционально), safetensors. На Qwen3 это функциональный
тест Уровня 3 H-univ (§1.3): высокий transfer AUC = общая кросс-языковая геометрия.

Метод (на модель, отдельно для Qwen3 и T-lite — перенос КРОСС-ЯЗЫКОВОЙ, внутри одной модели):
  • вектор эмоции из train-историй языка-ИСТОЧНИКА (Фаза 3, конфаунды уже убраны);
  • отложенные 20% историй языка-ЦЕЛИ (T3) → ВНУТРИЯЗЫКОВОЙ z-score (глобальный по eval-пулу цели);
  • score = <vec_src(e), z-акт цели>; one-vs-rest на эмоцию (1 против 24); AUC-ROC.
  • CI — bootstrap НА УРОВНЕ ИСТОРИЙ (ресэмпл индексов, пересчёт AUC; не «среднее средних» — C2).
  • Диагональ src==tgt — внутриязыковой потолок (на тех же отложенных 20%, не in-sample); пол = 0.5.
  • Qwen3 vs T-lite: парная разность по ОБЩИМ историям + bootstrap CI + BH-FDR (q=0.10) по 6 направлениям.

Гейт Уровня 3 (Qwen3): transfer AUC ≥ 0.7 для EN↔RU и EN↔ZH (читать вместе с RSA эксп. 1).

NB1: z-score сделан ГЛОБАЛЬНЫМ по eval-пулу языка (текст «внутриязыковой»); per-emotion z-score из
     справочного кода занулил бы сигнал — это интерпретирующая поправка.
NB2: нормализация длины (задача 2) ОТЛОЖЕНА — требует переэкстракции с усечением (mean-pool постфактум
     не обрезать); истории генерились с таргетом 150–250 слов (D6), грубых конфаундов длины нет.

Выход: experiments/03_crosslingual/{e3_report.json, auc_heatmap.png}.
Запуск:  python e3_crosslingual.py
"""
import json, os
import numpy as np
from phase3_vectors import npy, order

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

VEC = "vectors"
OUTDIR = "experiments/03_crosslingual"
MODELS = ["qwen3_8b", "t_lite"]
LANGS = ["en", "ru", "zh"]
TRANSFER = [(s, t) for s in LANGS for t in LANGS if s != t]   # 6 направленных пар
B = 1000
GATE = 0.70
SEED = 0
EMO = order("emotion")
E = len(EMO)


def load_vectors(model, lang):
    base = f"{VEC}/{model}/{lang}/emotion"
    if os.path.exists(base + ".safetensors"):
        from safetensors.numpy import load_file
        return load_file(base + ".safetensors")["vectors"]
    return np.load(base + ".npz", allow_pickle=True)["vectors"]


def eval_pool(model, lang, splits):
    """Отложенные 20% историй языка → (Z: z-scored (N,4096), y: (N,) индекс эмоции)."""
    acts, lab = [], []
    for ei, e in enumerate(EMO):
        ev = splits["by"][lang]["emotion"][e]["eval"]
        X = np.load(npy(model, lang, "emotion", e)).astype(np.float32)[ev]
        acts.append(X); lab += [ei] * len(X)
    A = np.concatenate(acts)
    Z = (A - A.mean(0)) / (A.std(0) + 1e-8)            # внутриязыковой (глобальный) z-score
    return Z.astype(np.float32), np.array(lab)


def auc(y, s):
    """AUC-ROC через ранги (Mann-Whitney U). y бинарный, s — скоры."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = np.empty(len(s)); r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro_auc(S, y, idx=None):
    """Среднее по 25 эмоциям one-vs-rest AUC. S: (N,25) скоры story×source-emotion."""
    if idx is not None:
        S, y = S[idx], y[idx]
    return float(np.nanmean([auc((y == e).astype(int), S[:, e]) for e in range(E)]))


def boot_ci(S, y, rng, b=B):
    real = macro_auc(S, y)
    boots = np.array([macro_auc(S, y, rng.integers(0, len(y), len(y))) for _ in range(b)])
    return real, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def bh_fdr(pvals, q=0.10):
    """Benjamini-Hochberg: -> список bool (значимо)."""
    m = len(pvals); idx = np.argsort(pvals); sig = np.zeros(m, bool)
    for rank, i in enumerate(idx, 1):
        if pvals[i] <= rank / m * q:
            sig[idx[:rank]] = True
    return sig


def main():
    rng = np.random.default_rng(SEED)
    splits = json.load(open("results/splits.json", encoding="utf-8"))
    Z, y, V = {}, {}, {}
    for m in MODELS:
        for lg in LANGS:
            Z[(m, lg)], y[lg] = eval_pool(m, lg, splits)
            V[(m, lg)] = load_vectors(m, lg)

    # матрица AUC 3×3 на модель + диагональ-потолок
    rep = {"auc": {}, "ceiling": {}, "transfer_gate": {}, "model_diff": {}}
    Scache = {}
    for m in MODELS:
        rep["auc"][m] = {}
        for s in LANGS:
            rep["auc"][m][s] = {}
            for t in LANGS:
                S = Z[(m, t)] @ V[(m, s)].T              # (N_t, 25)
                Scache[(m, s, t)] = S
                a, ci = boot_ci(S, y[t], rng)
                rep["auc"][m][s][t] = {"macro": a, "ci95": ci, "n": int(len(y[t]))}
        rep["ceiling"][m] = {lg: rep["auc"][m][lg][lg]["macro"] for lg in LANGS}

    # гейт Уровня 3 на Qwen3: EN↔RU, EN↔ZH ≥ 0.7
    for pair in [("en", "ru"), ("en", "zh")]:
        a, b = pair
        d1 = rep["auc"]["qwen3_8b"][a][b]["macro"]; d2 = rep["auc"]["qwen3_8b"][b][a]["macro"]
        rep["transfer_gate"][f"{a}~{b}"] = {f"{a}->{b}": d1, f"{b}->{a}": d2,
                                            "mean": (d1 + d2) / 2, "pass": (d1 + d2) / 2 >= GATE}

    # Qwen3 vs T-lite: парная разность по общим историям + bootstrap + BH-FDR (6 направлений)
    diffs, pvals, keys = [], [], []
    for s, t in TRANSFER:
        Sq, St, yt = Scache[("qwen3_8b", s, t)], Scache[("t_lite", s, t)], y[t]
        real = macro_auc(St, yt) - macro_auc(Sq, yt)
        boots = np.array([macro_auc(St, yt, ix) - macro_auc(Sq, yt, ix)
                          for ix in (rng.integers(0, len(yt), len(yt)) for _ in range(B))])
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        diffs.append(real); pvals.append(min(p, 1.0)); keys.append(f"{s}->{t}")
    sig = bh_fdr(np.array(pvals))
    for k, d, p, sg in zip(keys, diffs, pvals, sig):
        s, t = k.split("->")
        rep["model_diff"][k] = {"diff_tlite_minus_qwen": d, "qwen": rep["auc"]["qwen3_8b"][s][t]["macro"],
                                "tlite": rep["auc"]["t_lite"][s][t]["macro"],
                                "boot_p": float(p), "bh_fdr_significant": bool(sg)}

    rep["notes"] = {"length_normalization": "отложена (требует переэкстракции; D6 таргет 150–250 слов)",
                    "zscore": "глобальный внутриязыковой по eval-пулу цели", "B": B, "seed": SEED}
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(rep, open(f"{OUTDIR}/e3_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if HAVE_MPL:
        try:
            fig_heatmap(rep, f"{OUTDIR}/auc_heatmap.png")
        except Exception as e:
            print(f"[!] фигура не нарисована ({type(e).__name__}: {e}) — json сохранён")
    print_summary(rep)


def fig_heatmap(rep, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, m in zip(axes, MODELS):
        M = np.array([[rep["auc"][m][s][t]["macro"] for t in LANGS] for s in LANGS])
        im = ax.imshow(M, cmap="viridis", vmin=0.5, vmax=1.0)
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(LANGS); ax.set_yticklabels(LANGS)
        ax.set_xlabel("язык-цель"); ax.set_ylabel("язык-источник")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < 0.8 else "black", fontsize=11)
        ax.set_title(f"{m}  (диагональ = потолок)", fontsize=10)
    fig.colorbar(im, ax=axes, label="macro AUC", shrink=0.7)
    fig.suptitle("Эксп. 3 — кросс-языковой перенос зонда (AUC)", fontsize=13)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def print_summary(rep):
    print("=== Эксп. 3 — кросс-языковой перенос (macro AUC, отложенные 20%) ===")
    for m in MODELS:
        print(f"\n[{m}]  src↓ / tgt→")
        print("        " + "   ".join(f"{t:>6}" for t in LANGS))
        for s in LANGS:
            row = "   ".join(f"{rep['auc'][m][s][t]['macro']:.3f}" for t in LANGS)
            print(f"  {s:>4}  {row}")
    print("\n[гейт Уровня 3 на Qwen3, цель ≥0.70]:")
    for k, v in rep["transfer_gate"].items():
        print(f"  {k}: среднее={v['mean']:.3f}  ({'PASS' if v['pass'] else 'НИЖЕ ПОРОГА'})  "
              + " ".join(f"{kk}={vv:.3f}" for kk, vv in v.items() if "->" in kk))
    print("\n[T-lite − Qwen3 по направлениям, BH-FDR q=0.10]:")
    for k, v in rep["model_diff"].items():
        star = " *" if v["bh_fdr_significant"] else ""
        print(f"  {k}: Δ={v['diff_tlite_minus_qwen']:+.3f}  (qwen={v['qwen']:.3f} tlite={v['tlite']:.3f})  "
              f"p={v['boot_p']:.3f}{star}")
    print(f"\nОтчёт → {OUTDIR}/e3_report.json" + ("  + auc_heatmap.png" if HAVE_MPL else ""))


if __name__ == "__main__":
    main()
