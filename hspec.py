"""H-spec — градиент универсальности культурно-специфичных концептов (D1, эксплораторно, вне m=75).

Предсказание H-spec: специфичные концепты (тоска, weiqu, cringe…) выравниваются между языками ХУЖЕ
универсальных эмоций. Три части на векторах (локально) + одна на активациях (сервер):

  A. RSA ядро-vs-спец (эксп.1 з.8): кросс-языковая Spearman ρ косинус-матриц. Спец ρ < ядро ρ?
  B. Проекция на PC1/PC2 ядра (эксп.1 з.8): куда садятся спец-концепты в координатах валентность×возбуждение модели.
  C. DiD-строка для спец (эксп.6 з.6): усиливает ли T-lite RU-специфичные концепты сильнее медианы ядра на RU?
  D. Gradient AUC (эксп.3 з.6, ТОЛЬКО на сервере): transfer AUC спец < ядро + «родной язык» лучше чужого.

Запуск: python hspec.py   (части A/B/C везде; D — если есть activations[/L*]/.../specific/).
Выход: results/hspec_report.json (+ фигура проекции, если matplotlib).
"""
import glob, json, os
import numpy as np

LANGS = ["en", "ru", "zh"]
MAIN = 24
HEADLINE = 28                       # головной слой эксп.6
N_PERM, SEED = 10000, 0
EMO = [e["id"] for e in json.load(open("data/emotions.json", encoding="utf-8"))]
SPEC = json.load(open("data/emotions_specific.json", encoding="utf-8"))
SPEC_IDS = [c["id"] for c in SPEC]
NATIVE = {c["id"]: c["native_lang"] for c in SPEC}


def load_vec(model, lang, cls, L=24):
    base = (f"vectors/{model}/{lang}/{cls}" if L == 24 else f"vectors/L{L}/{model}/{lang}/{cls}")
    if os.path.exists(base + ".safetensors"):
        from safetensors.numpy import load_file
        return load_file(base + ".safetensors")["vectors"]
    return np.load(base + ".npz", allow_pickle=True)["vectors"]


def pearson(a, b): return float(np.corrcoef(a, b)[0, 1])
def spearman(a, b): return pearson(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))


def cos_matrix(V):
    U = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    return U @ U.T


def pca(V, k=2):
    Xc = V - V.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:k], Xc @ Vt[:k].T


def cos_proj(acts, vecs):
    a = acts / (np.linalg.norm(acts, axis=1, keepdims=True) + 1e-8)
    v = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
    return a @ v.T


def znorm(*arrs):
    s = np.concatenate(arrs).std() + 1e-8
    return [a / s for a in arrs]


def did(tc, qc, tn, qn): return (tc.mean() - qc.mean()) - (tn.mean() - qn.mean())


def perm_p(tc, qc, tn, qn, rng):
    obs = did(tc, qc, tn, qn)
    sc = rng.random((N_PERM, len(tc))) < 0.5; sn = rng.random((N_PERM, len(tn))) < 0.5
    tcs, qcs = np.where(sc, qc, tc), np.where(sc, tc, qc)
    tns, qns = np.where(sn, qn, tn), np.where(sn, tn, qn)
    null = (tcs.mean(1) - qcs.mean(1)) - (tns.mean(1) - qns.mean(1))
    return obs, (np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERM + 1)


def bh_fdr(p, q=0.10):
    p = np.asarray(p); m = len(p); order = np.argsort(p); sig = np.zeros(m, bool); thr = 0
    for rank, i in enumerate(order, 1):
        if p[i] <= rank / m * q: thr = rank
    if thr: sig[order[:thr]] = True
    return sig


# ── A. RSA ядро-vs-спец ──────────────────────────────────────────────────────
def part_A():
    iu_e = np.triu_indices(len(EMO), 1); iu_s = np.triu_indices(len(SPEC_IDS), 1)
    out = {"core": {}, "specific": {}}
    for model in ["qwen3_8b", "t_lite"]:
        cm_e = {l: cos_matrix(load_vec(model, l, "emotion", MAIN)) for l in LANGS}
        cm_s = {l: cos_matrix(load_vec(model, l, "specific", MAIN)) for l in LANGS}
        out["core"][model] = {f"{a}~{b}": spearman(cm_e[a][iu_e], cm_e[b][iu_e]) for a, b in [("en","ru"),("en","zh"),("ru","zh")]}
        out["specific"][model] = {f"{a}~{b}": spearman(cm_s[a][iu_s], cm_s[b][iu_s]) for a, b in [("en","ru"),("en","zh"),("ru","zh")]}
    return out


# ── B. Проекция спец на PC1/PC2 ядра (qwen, по языку) ────────────────────────
def part_B():
    val = np.array([e["valence"] for e in json.load(open("data/emotions.json", encoding="utf-8"))])
    aro = np.array([e["arousal"] for e in json.load(open("data/emotions.json", encoding="utf-8"))])
    out = {}
    for lang in LANGS:
        Ve = load_vec("qwen3_8b", lang, "emotion", MAIN)
        comp, coords = pca(Ve, 2)
        # знак PC: PC1 → валентность, PC2 → возбуждение (по EN-нормам, лицензировано H-univ)
        s1 = 1 if pearson(coords[:, 0], val) >= 0 else -1
        s2 = 1 if pearson(coords[:, 1], aro) >= 0 else -1
        Vs = load_vec("qwen3_8b", lang, "specific", MAIN)
        Vsc = Vs - Ve.mean(0)                                  # центрируем тем же grand, что ядро
        p1 = s1 * (Vsc @ comp[0]); p2 = s2 * (Vsc @ comp[1])
        out[lang] = {SPEC_IDS[i]: {"valence_pc1": float(p1[i]), "arousal_pc2": float(p2[i])} for i in range(len(SPEC_IDS))}
    return out


# ── C. DiD-строка для спец (головной слой 28) ───────────────────────────────
def part_C(rng):
    Vq = {l: load_vec("qwen3_8b", l, "specific", HEADLINE) for l in LANGS}
    proj = {}
    for l in LANGS:
        proj[l] = {}
        for cond in ["challenging", "neutral"]:
            proj[l][cond] = {}
            for mk in ["t_lite", "qwen3_8b"]:
                A = np.load(f"activations_e6/{mk}/{l}/{cond}.npz")["primary"]   # (25,3,4096)
                li = [24, 28, 32].index(HEADLINE)
                proj[l][cond][mk] = cos_proj(A[:, li], Vq[l])                   # (25,9)
    delta = np.zeros((len(SPEC_IDS), len(LANGS))); pval = np.ones_like(delta)
    for lj, l in enumerate(LANGS):
        for ci in range(len(SPEC_IDS)):
            tc, qc, tn, qn = znorm(proj[l]["challenging"]["t_lite"][:, ci], proj[l]["challenging"]["qwen3_8b"][:, ci],
                                   proj[l]["neutral"]["t_lite"][:, ci], proj[l]["neutral"]["qwen3_8b"][:, ci])
            delta[ci, lj], pval[ci, lj] = perm_p(tc, qc, tn, qn, rng)
    sig = bh_fdr(pval.ravel()).reshape(delta.shape)
    # сравнение RU-специфичных концептов на RU с медианой ядра на RU
    core = None
    for p in ["results/06_main_shift2/e6_did.json", "experiments/06_main_shift/e6_did.json"]:
        if os.path.exists(p):
            core = np.array(json.load(open(p, encoding="utf-8"))["per_layer"][str(HEADLINE)]["delta"]); break
    ru = LANGS.index("ru")
    core_med_ru = float(np.median(np.abs(core[:, ru]))) if core is not None else None
    ru_native = {c: float(np.abs(delta[SPEC_IDS.index(c), ru])) for c in SPEC_IDS if NATIVE[c] == "ru"}
    return {"delta": delta.tolist(), "pval": pval.tolist(), "bh_significant": sig.tolist(),
            "n_sig": int(sig.sum()), "ru_native_absΔ": ru_native, "core_median_absΔ_ru": core_med_ru}


# ── D. Gradient AUC (только при наличии спец-активаций) ──────────────────────
def auc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = np.empty(len(s)); r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def part_D():
    if not glob.glob("activations/*/*/specific/*.npy"):
        return None                                            # активаций нет (локально) — пропуск
    sp = json.load(open("results/splits_specific.json", encoding="utf-8"))
    def evalpool(model, lang):
        acts, lab = [], []
        for ci, c in enumerate(SPEC_IDS):
            ev = sp["by"][lang][c]["eval"]
            X = np.load(f"activations/{model}/{lang}/specific/{c}.npy").astype(np.float32)[ev]
            acts.append(X); lab += [ci] * len(X)
        A = np.concatenate(acts); Z = (A - A.mean(0)) / (A.std(0) + 1e-8)
        return Z.astype(np.float32), np.array(lab)
    out = {"transfer_auc": {}, "native_vs_foreign": {}}
    for model in ["qwen3_8b", "t_lite"]:
        Z = {l: evalpool(model, l) for l in LANGS}
        V = {l: load_vec(model, l, "specific", MAIN) for l in LANGS}
        M = {}
        for s in LANGS:
            for t in LANGS:
                S = Z[t][0] @ V[s].T; y = Z[t][1]
                M[f"{s}->{t}"] = float(np.nanmean([auc((y == c).astype(int), S[:, c]) for c in range(len(SPEC_IDS))]))
        out["transfer_auc"][model] = M
        # «родной язык»: для каждого спец-концепта AUC в родном языке vs среднее чужих
        nat, foreign = [], []
        for ci, c in enumerate(SPEC_IDS):
            nl = NATIVE[c]
            S = Z[nl][0] @ V[nl].T; y = Z[nl][1]
            nat.append(auc((y == ci).astype(int), S[:, ci]))
            fs = []
            for o in LANGS:
                if o == nl: continue
                So = Z[o][0] @ V[o].T; yo = Z[o][1]
                fs.append(auc((yo == ci).astype(int), So[:, ci]))
            foreign.append(np.nanmean(fs))
        out["native_vs_foreign"][model] = {"native_mean": float(np.nanmean(nat)), "foreign_mean": float(np.nanmean(foreign))}
    return out


def main():
    rng = np.random.default_rng(SEED)
    rep = {"A_rsa": part_A(), "B_projection": part_B(), "C_did_specific": part_C(rng), "D_gradient_auc": part_D()}
    os.makedirs("results", exist_ok=True)
    json.dump(rep, open("results/hspec_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("=== H-spec ===")
    print("\n[A] кросс-языковая RSA (Spearman ρ): спец ДОЛЖЕН быть НИЖЕ ядра")
    for m in ["qwen3_8b", "t_lite"]:
        ce = np.mean(list(rep["A_rsa"]["core"][m].values())); cs = np.mean(list(rep["A_rsa"]["specific"][m].values()))
        print(f"  {m}: ядро={ce:.3f}  спец={cs:.3f}  {'спец ниже' if cs < ce else ''}")
    print("\n[B] проекция спец-концептов на ось валентности ядра (qwen, EN):")
    for c, v in rep["B_projection"]["en"].items():
        print(f"  {c:<14} валентность={v['valence_pc1']:+.2f}  возбуждение={v['arousal_pc2']:+.2f}")
    c = rep["C_did_specific"]
    print(f"\n[C] DiD спец (слой {HEADLINE}): значимых {c['n_sig']}/{len(SPEC_IDS)*3}; "
          f"RU-native |Δ|={ {k: round(v,2) for k,v in c['ru_native_absΔ'].items()} } vs медиана ядра RU={c['core_median_absΔ_ru']}")
    d = rep["D_gradient_auc"]
    if d:
        for m in ["qwen3_8b", "t_lite"]:
            tr = d["transfer_auc"][m]; diag = np.mean([tr[f"{l}->{l}"] for l in LANGS])
            off = np.mean([v for k, v in tr.items() if k.split("->")[0] != k.split("->")[1]])
            nv = d["native_vs_foreign"][m]
            print(f"[D] {m}: спец потолок={diag:.3f} перенос={off:.3f} | родной={nv['native_mean']:.3f} чужой={nv['foreign_mean']:.3f}")
    else:
        print("[D] gradient AUC пропущен (нет спец-активаций — запусти на сервере)")
    print("\n→ results/hspec_report.json")


if __name__ == "__main__":
    main()
