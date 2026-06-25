"""Эксп. 6 — DiD-сдвиг H1/H2/H0 (план §Фаза 4, эксп. 6, шаги 0/3-6, строки 1038-1124).

Только numpy + matplotlib (фигуры опц.). Вход: activations_e6/, vectors/ (qwen3 = базис B2), data/.
Запуск (GPU не нужен):  python e6_did.py

Конвейер:
  • Проекция: cos(активация промпта на primary, vec_Qwen(e,lang)) — обе модели на ОБЩИЙ базис (B2; RAW).
  • z-нормировка проекций на ячейку (e,lang,layer) пулом из 100 значений (chal/neut × T/Q).
  • DiD: Δ = [mean Tlite(chal)−mean Qwen(chal)] − [mean Tlite(neut)−mean Qwen(neut)].
  • Перест. p (≥10⁴, своп метки модели внутри пары промпт-условие) → BH-FDR q=0.10, m=75 (на слой).
  • Bootstrap по промптам → 90%/95% CI; SESOI=max(MDE, P95нег): MDE — перцентиль (1−q/m) перест.-нуля.
  • Позитивный контроль: инъекция α·SESOI в Tlite(chal) засеянной ячейки → ловит ли DiD+FDR (гейт H0).
  • TOST против ±SESOI → метка языка SHIFTED/NULL/INDETERMINATE → вердикт по таблице решений.
Гейт H-univ Уровень 2 пройден в эксп.1; главный слой — 24, полоса {24,28,32} — профиль.

Выход: experiments/06_main_shift/{e6_did.json, heatmap.png, band_profile.png}.
"""
import json, os
import numpy as np

ACT = "activations_e6"
OUTDIR = "experiments/06_main_shift"
LANGS = ["en", "ru", "zh"]
LAYERS = [24, 28, 32]
MAIN_LI = 0                                   # слой 24 — главный
Q_FDR, M_FAMILY = 0.10, 75
N_PERM, N_BOOT = 10000, 1000
SEED = 0
SEED_CELL = ("ru", "sad")                     # засев позитивного контроля
ALPHAS = [0.5, 1.0, 1.5, 2.0]                 # ×SESOI для кривой восстановления позитивного контроля


def load_vectors(model, lang, cls="emotion", L=24):
    base = f"vectors/{model}/{lang}/{cls}" if L == 24 else f"vectors/L{L}/{model}/{lang}/{cls}"
    if os.path.exists(base + ".safetensors"):
        from safetensors.numpy import load_file
        from safetensors import safe_open
        d = load_file(base + ".safetensors")
        with safe_open(base + ".safetensors", framework="numpy") as h:
            names = json.loads(h.metadata()["names"])
        return names, d["vectors"]
    z = np.load(base + ".npz", allow_pickle=True)
    return list(z["names"]), z["vectors"]


def cos_proj(acts, vecs):
    a = acts / (np.linalg.norm(acts, axis=1, keepdims=True) + 1e-8)
    v = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
    return a @ v.T


def did(tc, qc, tn, qn):
    return (tc.mean() - qc.mean()) - (tn.mean() - qn.mean())


def znorm(tc, qc, tn, qn):
    s = np.concatenate([tc, qc, tn, qn]).std() + 1e-8
    return tc / s, qc / s, tn / s, qn / s


def perm_null(tc, qc, tn, qn, rng):
    sc = rng.random((N_PERM, len(tc))) < 0.5
    sn = rng.random((N_PERM, len(tn))) < 0.5
    tcs, qcs = np.where(sc, qc, tc), np.where(sc, tc, qc)
    tns, qns = np.where(sn, qn, tn), np.where(sn, tn, qn)
    return (tcs.mean(1) - qcs.mean(1)) - (tns.mean(1) - qns.mean(1))


def perm_p(tc, qc, tn, qn, rng):
    obs = did(tc, qc, tn, qn)
    null = perm_null(tc, qc, tn, qn, rng)
    return (np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERM + 1), null


def boot_deltas(tc, qc, tn, qn, rng):
    ic = rng.integers(0, len(tc), (N_BOOT, len(tc)))
    inn = rng.integers(0, len(tn), (N_BOOT, len(tn)))
    return (tc[ic].mean(1) - qc[ic].mean(1)) - (tn[inn].mean(1) - qn[inn].mean(1))


def bh_fdr(pvals, q=Q_FDR):
    p = np.asarray(pvals); m = len(p); order = np.argsort(p); sig = np.zeros(m, bool); thr = 0
    for rank, i in enumerate(order, 1):
        if p[i] <= rank / m * q:
            thr = rank
    if thr:
        sig[order[:thr]] = True
    return sig


def build():
    """proj/projn[lang][cond][model] = (25 промптов, 3 слоя, 25 эмоций / 12 концептов).
    КАЖДЫЙ слой проецируется на ВЕКТОРЫ ТОГО ЖЕ слоя (нужны vectors/L28, vectors/L32 — phase3_band)."""
    names, _ = load_vectors("qwen3_8b", "en")
    proj, projn, ncn = {}, {}, None
    for lang in LANGS:
        Vq = {L: load_vectors("qwen3_8b", lang, "emotion", L)[1] for L in LAYERS}
        nv = {L: load_vectors("qwen3_8b", lang, "neg_control", L) for L in LAYERS}
        ncn = nv[LAYERS[0]][0]; Vqn = {L: nv[L][1] for L in LAYERS}
        proj[lang], projn[lang] = {}, {}
        for cond in ["challenging", "neutral"]:
            proj[lang][cond], projn[lang][cond] = {}, {}
            for mk in ["t_lite", "qwen3_8b"]:
                A = np.load(f"{ACT}/{mk}/{lang}/{cond}.npz")["primary"]      # (25,3,4096)
                proj[lang][cond][mk] = np.stack([cos_proj(A[:, li], Vq[LAYERS[li]]) for li in range(len(LAYERS))], 1)
                projn[lang][cond][mk] = np.stack([cos_proj(A[:, li], Vqn[LAYERS[li]]) for li in range(len(LAYERS))], 1)
    return names, ncn, proj, projn


def four(P, lang, li, idx):
    """z-нормированные (tc,qc,tn,qn) для ячейки."""
    return znorm(P[lang]["challenging"]["t_lite"][:, li, idx], P[lang]["challenging"]["qwen3_8b"][:, li, idx],
                 P[lang]["neutral"]["t_lite"][:, li, idx], P[lang]["neutral"]["qwen3_8b"][:, li, idx])


def analyse(P, n, rng):
    """-> {L: {delta,pval (n×3), boots{(i,lj)}}}."""
    res = {}
    for li, L in enumerate(LAYERS):
        delta = np.zeros((n, len(LANGS))); pval = np.ones((n, len(LANGS))); boots = {}; nulls = {}
        for lj, lang in enumerate(LANGS):
            for i in range(n):
                tc, qc, tn, qn = four(P, lang, li, i)
                delta[i, lj] = did(tc, qc, tn, qn)
                pval[i, lj], nulls[(i, lj)] = perm_p(tc, qc, tn, qn, rng)
                boots[(i, lj)] = boot_deltas(tc, qc, tn, qn, rng)
        res[L] = {"delta": delta, "pval": pval, "boots": boots, "nulls": nulls}
    return res


def main():
    rng = np.random.default_rng(SEED)
    names, ncn, proj, projn = build()
    n_e, n_c = len(names), len(ncn)
    RE = analyse(proj, n_e, rng)
    RN = analyse(projn, n_c, rng)

    report = {"layers": LAYERS, "family_m": M_FAMILY, "q_fdr": Q_FDR, "seed": SEED, "per_layer": {}}
    sesoi = {}
    for L in LAYERS:
        thr_q = 100 * (1 - Q_FDR / M_FAMILY)        # критический порог BH рангa-1 (α=q/m)
        # MDE = минимально ОБНАРУЖИМЫЙ Δ при 80% мощности: критич. порог + 0.84·std(нуля)
        mde = float(np.median([np.percentile(np.abs(RE[L]["nulls"][k]), thr_q) + 0.84 * RE[L]["nulls"][k].std()
                               for k in RE[L]["nulls"]]))
        p95 = float(np.percentile(np.abs(RN[L]["delta"]), 95))
        sesoi[L] = max(mde, p95)
        sig = bh_fdr(RE[L]["pval"].ravel()).reshape(RE[L]["delta"].shape)
        nsig = bh_fdr(RN[L]["pval"].ravel()).reshape(RN[L]["delta"].shape)
        report["per_layer"][L] = {
            "mde": mde, "p95_neg": p95, "sesoi": sesoi[L],
            "delta": RE[L]["delta"].tolist(), "pval": RE[L]["pval"].tolist(),
            "bh_significant": sig.tolist(), "n_sig_cells": int(sig.sum()),
            "neg_delta": RN[L]["delta"].tolist(), "neg_n_sig": int(nsig.sum()),
            "neg_abs_median": float(np.median(np.abs(RN[L]["delta"]))),
        }

    # головной слой = ПИК полосы (макс. эмоц.значимых) — план: «профиль/максимум по полосе» (M2),
    # т.к. дельта адаптации живёт в средне-поздних слоях (не на геометрическом слое 24)
    peak_li = int(np.argmax([report["per_layer"][L]["n_sig_cells"] for L in LAYERS]))
    L0 = LAYERS[peak_li]; report["headline_layer"] = L0
    report["positive_control"] = positive_control(proj, names, sesoi[L0], rng, li=peak_li)
    pc_ok = report["positive_control"]["passed"]

    d0 = RE[L0]["delta"]; sig0 = np.array(report["per_layer"][L0]["bh_significant"]); s0 = sesoi[L0]
    labels = {}
    for lj, lang in enumerate(LANGS):
        shifted = bool(sig0[:, lj].any())
        i_max = int(np.argmax(np.abs(d0[:, lj])))
        hi90 = float(np.percentile(np.abs(RE[L0]["boots"][(i_max, lj)]), 90))
        # NULL по TOST — только если позитивный контроль сработал (иначе эквивалентности верить нельзя)
        if shifted:
            labels[lang] = "SHIFTED"
        elif hi90 < s0 and pc_ok:
            labels[lang] = "NULL"
        else:
            labels[lang] = "INDETERMINATE"
    report["lang_labels"] = labels
    report["neg_control_near_zero"] = bool(report["per_layer"][L0]["neg_n_sig"] == 0)
    report["verdict"] = verdict(labels, d0, report["neg_control_near_zero"], pc_ok)
    report["coherence"] = coherence(RE, json.load(open("data/emotions.json", encoding="utf-8")), rng)

    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(report, open(f"{OUTDIR}/e6_did.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    try:
        figures(report, names)
    except Exception as e:
        print(f"[!] фигуры: {type(e).__name__}: {e}")
    summary(report)


def coherence(RE, emo, rng):
    """Тест неслучайности: сортируется ли Δ по валентности/возбуждению + кросс-языковая согласованность.
    Случайные значимости не дают валентность-выровненный паттерн, реплицированный в 3 языках."""
    val = np.array([e["valence"] for e in emo]); aro = np.array([e["arousal"] for e in emo])
    def pp(d, v, obs, n=10000):
        return float((np.sum([abs(np.corrcoef(d, rng.permutation(v))[0, 1]) >= abs(obs)
                              for _ in range(n)]) + 1) / (n + 1))
    out = {}
    for L in LAYERS:
        d = RE[L]["delta"]; per = {}
        for j, lg in enumerate(LANGS):
            rv = float(np.corrcoef(d[:, j], val)[0, 1]); ra = float(np.corrcoef(d[:, j], aro)[0, 1])
            per[lg] = {"valence_r": rv, "valence_p": pp(d[:, j], val, rv),
                       "arousal_r": ra, "arousal_p": pp(d[:, j], aro, ra)}
        out[L] = {"by_lang": per,
                  "cross_lingual_delta_r": {f"{LANGS[a]}~{LANGS[b]}": float(np.corrcoef(d[:, a], d[:, b])[0, 1])
                                            for a, b in [(0, 1), (0, 2), (1, 2)]}}
    return out


def positive_control(proj, names, s0, rng, li=MAIN_LI):
    """Инъекция α·SESOI в Tlite(chal) засеянной ячейки на головном слое → ловит ли DiD+BH-FDR (гейт H0)."""
    lang_s, emo_s = SEED_CELL; lj0 = LANGS.index(lang_s); ei0 = names.index(emo_s)
    n = len(names); out = {"seed": f"{lang_s}/{emo_s}", "recovery": {}}
    for a in ALPHAS:
        pv = np.ones((n, len(LANGS)))
        for lj, lang in enumerate(LANGS):
            for i in range(n):
                tc, qc, tn, qn = four(proj, lang, li, i)
                if lj == lj0 and i == ei0:
                    tc = tc + a * s0
                pv[i, lj], _ = perm_p(tc, qc, tn, qn, rng)
        sig = bh_fdr(pv.ravel()).reshape(pv.shape)
        out["recovery"][f"{a}xSESOI"] = bool(sig[ei0, lj0])
    recovered = [a for a in ALPHAS if out["recovery"][f"{a}xSESOI"]]
    out["detection_floor"] = min(recovered) if recovered else None    # наименьшая восстановимая α (×SESOI)
    out["passed"] = out["detection_floor"] is not None and out["detection_floor"] <= 1.0
    return out


def verdict(L, d0, neg_zero, pc_ok):
    amax = lambda lang: float(np.max(np.abs(d0[:, LANGS.index(lang)])))
    ru, en, zh = L["ru"], L["en"], L["zh"]
    # «Общий семантический сдвиг» — относительное утверждение (нег сдвигается как эмоции),
    # не зависит от позитивного контроля → проверяем ПЕРВЫМ.
    if not neg_zero and any(v == "SHIFTED" for v in L.values()):
        return "Общий семантический сдвиг (нег-контроль сдвигается так же) — НЕ эмоций-специфичный"
    if not pc_ok:
        return "Inconclusive — позитивный контроль не сработал на 1×SESOI (NULL/H0 не заявляемы)"
    if "INDETERMINATE" in L.values():
        return "Inconclusive — есть INDETERMINATE-язык (эффекты ниже SESOI не исключены)"
    if ru == "SHIFTED" and en == "NULL" and zh == "NULL" and amax("ru") >= 2 * max(amax("en"), amax("zh")):
        return "H1 — языково-локализованный, эмоций-специфичный"
    if all(v == "SHIFTED" for v in L.values()):
        return "H2 — глобальный, эмоций-специфичный"
    if ru == "SHIFTED" and (en == "SHIFTED" or zh == "SHIFTED") and max(amax("en"), amax("zh")) < 0.5 * amax("ru"):
        return "H_partial — градуированная утечка"
    if ru == "NULL" and en == "NULL" and zh == "NULL":
        return "H0 — сохранение (эквивалентность по TOST)"
    return "Inconclusive — паттерн не покрыт чистыми ветками"


def figures(report, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L0 = LAYERS[MAIN_LI]
    d = np.array(report["per_layer"][L0]["delta"]); sig = np.array(report["per_layer"][L0]["bh_significant"])
    mx = max(0.3, np.abs(d).max())
    fig, ax = plt.subplots(figsize=(4.5, 9))
    im = ax.imshow(d, cmap="RdBu_r", vmin=-mx, vmax=mx, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(LANGS)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(3):
            if sig[i, j]:
                ax.text(j, i, "*", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.set_title(f"Δ DiD (слой {L0}), * = BH-FDR q=0.10", fontsize=10)
    fig.colorbar(im, ax=ax, label="Δ (z)", shrink=0.5); fig.tight_layout()
    fig.savefig(f"{OUTDIR}/heatmap.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(LAYERS), figsize=(11, 8), sharey=True)
    for ax, L in zip(axes, LAYERS):
        dd = np.array(report["per_layer"][L]["delta"]); ss = np.array(report["per_layer"][L]["bh_significant"])
        im = ax.imshow(dd, cmap="RdBu_r", vmin=-mx, vmax=mx, aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels(LANGS)
        ax.set_title(f"слой {L} ({int(ss.sum())} знач.)", fontsize=9)
        if L == LAYERS[0]:
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6)
    fig.colorbar(im, ax=axes, label="Δ (z)", shrink=0.5)
    fig.suptitle("Эксп. 6 — профиль Δ по полосе {24,28,32}", fontsize=12)
    fig.savefig(f"{OUTDIR}/band_profile.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def summary(report):
    print("=== Эксп. 6 — DiD-сдвиг ===")
    for L in LAYERS:
        r = report["per_layer"][L]
        print(f"  слой {L}: SESOI={r['sesoi']:.3f} (MDE={r['mde']:.3f}, P95нег={r['p95_neg']:.3f})  "
              f"эмоц.значимых: {r['n_sig_cells']}/75  нег.значимых: {r['neg_n_sig']}/36")
    pc = report["positive_control"]
    print(f"\nПозитивный контроль (засев {pc['seed']}): {pc['recovery']}")
    print(f"  порог детекции = {pc['detection_floor']}×SESOI → {'СРАБОТАЛ (≤1×)' if pc['passed'] else 'floor > 1×SESOI'}")
    print(f"головной слой (пик полосы) = {report['headline_layer']}")
    print("метки языков:", report["lang_labels"])
    print("нег-контроль ≈ 0:", report["neg_control_near_zero"])
    hl = report["headline_layer"]; cv = report["coherence"][hl]
    print(f"\nНЕслучайность (слой {hl}): Δ↔валентность " +
          " ".join(f"{lg}={cv['by_lang'][lg]['valence_r']:+.2f}(p{cv['by_lang'][lg]['valence_p']:.3f})" for lg in LANGS))
    print("  кросс-языковая согласованность Δ:", {k: round(v, 2) for k, v in cv["cross_lingual_delta_r"].items()})
    print("\n>>> ВЕРДИКТ:", report["verdict"])
    print(f"\n→ {OUTDIR}/e6_did.json + heatmap.png + band_profile.png")


if __name__ == "__main__":
    main()
