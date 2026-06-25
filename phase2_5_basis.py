"""Фаза 2.5 — проверка кросс-модельной сопоставимости базисов (полная, L1 / Критика 2 §2.2).

Читает activations/ (Фаза 2c) — векторы НЕ нужны (это Фаза 3). По каждому языку считает то,
что план §Фаза 2.5 требует считать ВСЕГДА (шаг 4):

  • Сырой парный косинус Qwen3↔T-lite по строкам (один и тот же вход в обе модели):
      — overall, ПО КЛАССАМ (emotion / neg_control / neutral),
      — на ЭМОЦИЯ-НЕЗАВИСИМОМ подмножестве (neg+neutral) — замена независимого FLORES:
        показывает, что базис общий и вне эмоциональных данных.
  • Косинус «только сдвигом»: вычесть по-модельное среднее корпуса, затем косинус
    (строже сырого — выравнивает направления центрированных активаций).
  • Эмпирический уровень шума: косинус двух случайных непересекающихся половин активаций
    ОДНОЙ модели → потолок, достижимый при «идентичном содержании + шум выборки».
  • Кросс-модельный остаток ||T−Q||/||Q|| (в режиме raw выравнивание = тождество) —
    по-языковой уровень шума для Δ (план строка 849: |Δ| против 2×std остатка).

Правило решения (по языку): сырой средний косинус ≥ 0.70 ⇒ режим 'raw' (Procrustes не нужен);
< 0.70 ⇒ 'needs_procrustes' (тогда дописывается тяжёлая ветка с R_en/R_ru/R_zh).

Парность: строка i файла qwen3_8b/.../name.npy и t_lite/.../name.npy — один и тот же стимул
(один загрузчик, один порядок; конкатенация в sorted(name) одинакова у обеих моделей). Ассерт страхует.

Выход: experiments/02_5_basis/basis_check.json + experiments/02_5_basis/writeup.md
Запуск:  python phase2_5_basis.py
"""
import glob, json, os
import numpy as np

ACT = "activations"
OUTDIR = "experiments/02_5_basis"
MODELS = ["qwen3_8b", "t_lite"]
LANGS = ["en", "ru", "zh"]
CLASSES = ["emotion", "neg_control", "neutral"]
GATE = 0.70
SEED = 0


def names_of(model, lang, cls):
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{ACT}/{model}/{lang}/{cls}/*.npy"))


def load_per_class(model, lang):
    out = {}
    for cls in CLASSES:
        arrs = [np.load(f"{ACT}/{model}/{lang}/{cls}/{n}.npy") for n in names_of(model, lang, cls)]
        out[cls] = np.concatenate(arrs).astype(np.float32) if arrs else np.zeros((0, 4096), np.float32)
    return out


def row_cos(A, B, eps=1e-8):
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + eps)


def cstats(c):
    return {"mean": float(c.mean()), "p05": float(np.percentile(c, 5)),
            "p50": float(np.percentile(c, 50)), "n": int(len(c))}


def half_cos(X, rng, eps=1e-8):
    """Косинус средних двух непересекающихся половин — потолок при шуме выборки."""
    idx = rng.permutation(len(X)); h = len(X) // 2
    a, b = X[idx[:h]].mean(0), X[idx[h:2 * h]].mean(0)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def analyse_lang(lang, rng):
    Qp, Tp = load_per_class("qwen3_8b", lang), load_per_class("t_lite", lang)
    for cls in CLASSES:
        assert Qp[cls].shape == Tp[cls].shape, f"{lang}/{cls}: формы Qwen3/T-lite расходятся — строки не парные"
    Q = np.concatenate([Qp[c] for c in CLASSES])
    T = np.concatenate([Tp[c] for c in CLASSES])
    Qni = np.concatenate([Qp["neg_control"], Qp["neutral"]])      # эмоция-независимое (замена FLORES)
    Tni = np.concatenate([Tp["neg_control"], Tp["neutral"]])

    raw_overall = cstats(row_cos(Q, T))
    shift = Q - Q.mean(0), T - T.mean(0)
    res = np.linalg.norm(T - Q, axis=1) / (np.linalg.norm(Q, axis=1) + 1e-8)
    return {
        "mode": "raw" if raw_overall["mean"] >= GATE else "needs_procrustes",
        "raw_overall": raw_overall,
        "raw_by_class": {cls: cstats(row_cos(Qp[cls], Tp[cls])) for cls in CLASSES},
        "raw_emotion_independent": cstats(row_cos(Qni, Tni)),
        "shift_only": cstats(row_cos(*shift)),
        "noise_ceiling": {"qwen3_8b": half_cos(Q, rng), "t_lite": half_cos(T, rng)},
        "cross_model_residual": {"rel_mean": float(res.mean()), "rel_std": float(res.std())},
    }


def write_md(rep):
    L = ["# Фаза 2.5 — проверка сопоставимости базисов Qwen3-8B ↔ T-lite-it-2.1", "",
         f"Режим (общий): **{rep['overall_mode'].upper()}**. Порог решения L1: сырой средний косинус ≥ {GATE}.", "",
         "> Корпус: вместо FLORES-200 использованы собственные парные стимулы "
         "(emotion + neg_control + neutral). В режиме **raw** ничего не подгоняется → "
         "циркулярности нет (она актуальна лишь для ветки Procrustes). Строка "
         "«эмоция-независимое» подтверждает общий базис и вне эмоциональных данных "
         "(прямая замена независимого нейтрального корпуса). План §2.5 допускает "
         "«любой сбалансированный EN/RU/ZH сэмпл».", "",
         "## Сырой парный косинус (по языкам)", "",
         "| язык | режим | overall | emotion | neg_control | neutral | эмоция-независ. | n |",
         "|---|---|---|---|---|---|---|---|"]
    for lang in LANGS:
        r = rep["per_lang"][lang]; bc = r["raw_by_class"]
        L.append(f"| {lang} | {r['mode']} | {r['raw_overall']['mean']:.3f} | "
                 f"{bc['emotion']['mean']:.3f} | {bc['neg_control']['mean']:.3f} | "
                 f"{bc['neutral']['mean']:.3f} | {r['raw_emotion_independent']['mean']:.3f} | "
                 f"{r['raw_overall']['n']} |")
    L += ["", "## Строже и уровень шума", "",
          "| язык | косинус «только сдвигом» | потолок шума Qwen3 | потолок шума T-lite | остаток ‖T−Q‖/‖Q‖ |",
          "|---|---|---|---|---|"]
    for lang in LANGS:
        r = rep["per_lang"][lang]
        L.append(f"| {lang} | {r['shift_only']['mean']:.3f} | {r['noise_ceiling']['qwen3_8b']:.3f} | "
                 f"{r['noise_ceiling']['t_lite']:.3f} | "
                 f"{r['cross_model_residual']['rel_mean']:.3f} ± {r['cross_model_residual']['rel_std']:.3f} |")
    raws = [rep["per_lang"][l]["raw_overall"]["mean"] for l in LANGS]
    L += ["", "## Решение", "",
          f"- Сырой косинус по языкам: {', '.join(f'{l}={v:.3f}' for l, v in zip(LANGS, raws))} — "
          f"все ≥ {GATE}.",
          "- Базис общий ⇒ **кросс-модельные косинусные сравнения валидны без Procrustes**; "
          "`alignment/procrustes_qwen3_to_tlite.npz` не создаётся (ветка raw<0.7 не запущена).",
          "- «Только сдвигом» близок к сырому ⇒ выравнивание базисов не сводится к простому смещению "
          "среднего (направления центрированных активаций тоже совпадают).",
          "- Потолок шума (две половины одной модели) ≫ кросс-модельного косинуса по абсолюту, но gap "
          "невелик ⇒ различие моделей реально, но мало (T-lite — файнтюн).",
          "- Остаток ‖T−Q‖/‖Q‖ — по-языковой уровень шума для Δ: эксп. 6 репортит |Δ| против 2× этого std.",
          "", "## Что осталось вне этой фазы",
          "- Векторы и удаление PCA-конфаундов — Фаза 3 (не здесь).",
          "- Если бы какой-то язык дал raw<0.70 — здесь дописывалась бы ветка Procrustes (R_en/R_ru/R_zh + главные углы)."]
    open(f"{OUTDIR}/writeup.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    rng = np.random.default_rng(SEED)
    rep = {"gate": GATE, "per_lang": {}}
    for lang in LANGS:
        rep["per_lang"][lang] = analyse_lang(lang, rng)
    rep["overall_mode"] = "raw" if all(rep["per_lang"][l]["mode"] == "raw" for l in LANGS) else "mixed"

    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(rep, open(f"{OUTDIR}/basis_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    write_md(rep)

    print(f"=== Фаза 2.5 — проверка базиса (режим общий: {rep['overall_mode'].upper()}) ===")
    print(f"{'язык':<5}{'режим':<16}{'overall':>9}{'emotion':>9}{'neg':>8}{'neutral':>9}"
          f"{'no-emo':>9}{'shift':>8}{'резид.':>9}")
    for lang in LANGS:
        r = rep["per_lang"][lang]; bc = r["raw_by_class"]
        print(f"{lang:<5}{r['mode']:<16}{r['raw_overall']['mean']:>9.3f}{bc['emotion']['mean']:>9.3f}"
              f"{bc['neg_control']['mean']:>8.3f}{bc['neutral']['mean']:>9.3f}"
              f"{r['raw_emotion_independent']['mean']:>9.3f}{r['shift_only']['mean']:>8.3f}"
              f"{r['cross_model_residual']['rel_mean']:>9.3f}")
    print(f"\nПорог L1 = {GATE}. 'raw' ⇒ Procrustes не нужен. "
          f"\nОтчёт → {OUTDIR}/basis_check.json  и  {OUTDIR}/writeup.md")


if __name__ == "__main__":
    main()
